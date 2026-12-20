// SPDX-FileCopyrightText: 2026 Johan H.G. Natter
// SPDX-License-Identifier: Apache-2.0

#include "DockingCommon.h"

/// Full-DOF local optimization: optimizes translation, rotation, AND torsions.
/// Uses steepest descent with numerical gradients across all degrees of freedom.
/// One thread per pose. Step count comes from GAParams.localSearchSteps.
kernel void localSearch(
    device DockPose            *poses        [[buffer(0)]],
    constant DockLigandAtom    *ligandAtoms  [[buffer(1)]],
    device const half          *affinityMaps [[buffer(2)]],
    device const int32_t       *typeIndexLookup [[buffer(3)]],
    constant GridParams        &gridParams   [[buffer(4)]],
    constant GAParams          &gaParams     [[buffer(5)]],
    constant TorsionEdge       *torsionEdges [[buffer(6)]],
    constant int32_t           *movingIndices [[buffer(7)]],
    constant uint32_t          *intraPairs   [[buffer(8)]],
    constant PharmacophoreConstraint *pharmaConstraints [[buffer(15)]],
    constant PharmacophoreParams &pharmaParams [[buffer(16)]],
    uint                        tid          [[thread_position_in_grid]])
{
    if (tid >= gaParams.populationSize) return;

    device DockPose &pose = poses[tid];
    uint nAtoms = min(gaParams.numLigandAtoms, 128u);
    uint nTor = min(gaParams.numTorsions, 32u);
    uint nPairs = gaParams.numIntraPairs;
    float3 gMin = gridParams.searchCenter - gridParams.searchHalfExtent;
    float3 gMax = gridParams.searchCenter + gridParams.searchHalfExtent;

    float stepSize = 0.08f;
    float h = 0.03f;  // finite difference step

    int maxSteps = max(int(gaParams.localSearchSteps), 1);
    for (int step = 0; step < maxSteps; step++) {
        float baseE = evaluatePoseConstrained(pose, ligandAtoms, nAtoms, nTor,
                                    torsionEdges, movingIndices,
                                    affinityMaps, typeIndexLookup, gridParams,
                                    gaParams.referenceIntraEnergy, intraPairs, nPairs,
                                    pharmaConstraints, pharmaParams);

        // ---- Translation gradient (3 DOF) ----
        float gradT[3];
        for (int dim = 0; dim < 3; dim++) {
            float3 origT = pose.translation;
            pose.translation[dim] = origT[dim] + h;
            float ePlus = evaluatePoseConstrained(pose, ligandAtoms, nAtoms, nTor,
                                        torsionEdges, movingIndices,
                                        affinityMaps, typeIndexLookup, gridParams,
                                        gaParams.referenceIntraEnergy, intraPairs, nPairs,
                                        pharmaConstraints, pharmaParams);
            pose.translation[dim] = origT[dim] - h;
            float eMinus = evaluatePoseConstrained(pose, ligandAtoms, nAtoms, nTor,
                                         torsionEdges, movingIndices,
                                         affinityMaps, typeIndexLookup, gridParams,
                                         gaParams.referenceIntraEnergy, intraPairs, nPairs,
                                         pharmaConstraints, pharmaParams);
            pose.translation = origT;
            gradT[dim] = (ePlus - eMinus) / (2.0f * h);
        }

        // ---- Rotation gradient (3 DOF via axis-angle) ----
        float gradR[3];
        float hRot = 0.02f;
        float4 origRot = pose.rotation;
        for (int dim = 0; dim < 3; dim++) {
            float3 rotAxis = float3(0); rotAxis[dim] = 1.0f;
            float halfA = hRot * 0.5f;
            float4 dqPlus  = float4(rotAxis * sin(halfA), cos(halfA));
            float4 dqMinus = float4(rotAxis * -sin(halfA), cos(halfA));

            // Apply positive rotation
            pose.rotation = normalize(float4(
                dqPlus.w*origRot.x + dqPlus.x*origRot.w + dqPlus.y*origRot.z - dqPlus.z*origRot.y,
                dqPlus.w*origRot.y - dqPlus.x*origRot.z + dqPlus.y*origRot.w + dqPlus.z*origRot.x,
                dqPlus.w*origRot.z + dqPlus.x*origRot.y - dqPlus.y*origRot.x + dqPlus.z*origRot.w,
                dqPlus.w*origRot.w - dqPlus.x*origRot.x - dqPlus.y*origRot.y - dqPlus.z*origRot.z
            ));
            float ePlus = evaluatePoseConstrained(pose, ligandAtoms, nAtoms, nTor,
                                        torsionEdges, movingIndices,
                                        affinityMaps, typeIndexLookup, gridParams,
                                        gaParams.referenceIntraEnergy, intraPairs, nPairs,
                                        pharmaConstraints, pharmaParams);

            // Apply negative rotation
            pose.rotation = normalize(float4(
                dqMinus.w*origRot.x + dqMinus.x*origRot.w + dqMinus.y*origRot.z - dqMinus.z*origRot.y,
                dqMinus.w*origRot.y - dqMinus.x*origRot.z + dqMinus.y*origRot.w + dqMinus.z*origRot.x,
                dqMinus.w*origRot.z + dqMinus.x*origRot.y - dqMinus.y*origRot.x + dqMinus.z*origRot.w,
                dqMinus.w*origRot.w - dqMinus.x*origRot.x - dqMinus.y*origRot.y - dqMinus.z*origRot.z
            ));
            float eMinus = evaluatePoseConstrained(pose, ligandAtoms, nAtoms, nTor,
                                         torsionEdges, movingIndices,
                                         affinityMaps, typeIndexLookup, gridParams,
                                         gaParams.referenceIntraEnergy, intraPairs, nPairs,
                                         pharmaConstraints, pharmaParams);

            pose.rotation = origRot;
            gradR[dim] = (ePlus - eMinus) / (2.0f * hRot);
        }

        // ---- Torsion gradients ----
        float gradTor[32];
        float hTor = 0.02f;
        for (uint t = 0; t < nTor; t++) {
            float origTor = pose.torsions[t];
            pose.torsions[t] = origTor + hTor;
            float ePlus = evaluatePoseConstrained(pose, ligandAtoms, nAtoms, nTor,
                                        torsionEdges, movingIndices,
                                        affinityMaps, typeIndexLookup, gridParams,
                                        gaParams.referenceIntraEnergy, intraPairs, nPairs,
                                        pharmaConstraints, pharmaParams);
            pose.torsions[t] = origTor - hTor;
            float eMinus = evaluatePoseConstrained(pose, ligandAtoms, nAtoms, nTor,
                                         torsionEdges, movingIndices,
                                         affinityMaps, typeIndexLookup, gridParams,
                                         gaParams.referenceIntraEnergy, intraPairs, nPairs,
                                         pharmaConstraints, pharmaParams);
            pose.torsions[t] = origTor;
            gradTor[t] = (ePlus - eMinus) / (2.0f * hTor);
        }

        // ---- Compute total gradient magnitude ----
        float gradMag = 0;
        for (int i = 0; i < 3; i++) gradMag += gradT[i] * gradT[i];
        for (int i = 0; i < 3; i++) gradMag += gradR[i] * gradR[i];
        for (uint t = 0; t < nTor; t++) gradMag += gradTor[t] * gradTor[t];
        gradMag = sqrt(gradMag);
        if (gradMag < 1e-6f) break;  // converged

        // Normalize and clamp
        float scale = min(stepSize / gradMag, stepSize);

        // ---- Apply gradient step ----
        float3 newT = pose.translation;
        for (int i = 0; i < 3; i++) newT[i] -= scale * gradT[i];
        newT = clamp(newT, gMin, gMax);

        // Apply rotation step
        float3 rotStep = float3(-scale * gradR[0], -scale * gradR[1], -scale * gradR[2]);
        float rotAngle = length(rotStep);
        float4 newRot = pose.rotation;
        if (rotAngle > 1e-6f) {
            float3 rotAx = rotStep / rotAngle;
            float halfRot = rotAngle * 0.5f;
            float4 dq = float4(rotAx * sin(halfRot), cos(halfRot));
            newRot = normalize(float4(
                dq.w*pose.rotation.x + dq.x*pose.rotation.w + dq.y*pose.rotation.z - dq.z*pose.rotation.y,
                dq.w*pose.rotation.y - dq.x*pose.rotation.z + dq.y*pose.rotation.w + dq.z*pose.rotation.x,
                dq.w*pose.rotation.z + dq.x*pose.rotation.y - dq.y*pose.rotation.x + dq.z*pose.rotation.w,
                dq.w*pose.rotation.w - dq.x*pose.rotation.x - dq.y*pose.rotation.y - dq.z*pose.rotation.z
            ));
        }

        // Save current state for rollback
        float3 oldT = pose.translation;
        float4 oldRot = pose.rotation;
        float oldTorsions[32];
        for (uint t = 0; t < nTor; t++) oldTorsions[t] = pose.torsions[t];

        // Apply
        pose.translation = newT;
        pose.rotation = newRot;
        for (uint t = 0; t < nTor; t++) {
            pose.torsions[t] -= scale * gradTor[t];
            if (pose.torsions[t] > M_PI_F) pose.torsions[t] -= 2.0f * M_PI_F;
            if (pose.torsions[t] < -M_PI_F) pose.torsions[t] += 2.0f * M_PI_F;
        }

        float newE = evaluatePoseConstrained(pose, ligandAtoms, nAtoms, nTor,
                                   torsionEdges, movingIndices,
                                   affinityMaps, typeIndexLookup, gridParams,
                                   gaParams.referenceIntraEnergy, intraPairs, nPairs,
                                   pharmaConstraints, pharmaParams);

        if (newE < baseE) {
            pose.energy = newE;
            stepSize = min(stepSize * 1.2f, 0.5f);
        } else {
            // Rollback
            pose.translation = oldT;
            pose.rotation = oldRot;
            for (uint t = 0; t < nTor; t++) pose.torsions[t] = oldTorsions[t];
            pose.energy = baseE;
            stepSize *= 0.5f;
        }
        if (stepSize < 0.001f) break;
    }
}

// ============================================================================
// MARK: - SIMD-Cooperative L-BFGS Local Search
// ============================================================================
// One SIMD group (32 lanes, dispatched as a 32-wide threadgroup) refines one pose over the
// full pose vector: 3 translation + 3 rotation + N torsion degrees of freedom.
//
// The optimizer is limited-memory BFGS with an Armijo backtracking line search. Steepest
// descent is unusable here because the degrees of freedom carry different units and very
// different gradient magnitudes: a torsion gradient is a torque summed over every moving
// atom with its lever arm, so it exceeds a translation force by one to two orders of
// magnitude. Normalising one combined gradient therefore spends the entire step budget
// rotating bonds while a ligand placed beside the pocket never translates into it. L-BFGS
// recovers the per-DOF scaling from the (s, y) history; the per-block trust region keeps the
// first iterations, taken before any history exists, physically sized.

constant uint  kLSHistory    = 8u;     // L-BFGS correction pairs
constant float kLSArmijoC1   = 1e-4f;  // sufficient-decrease coefficient
constant uint  kLSMaxLineTry = 8u;     // backtracking trials per iteration
constant float kLSTrustTrans = 1.0f;   // Å, largest translation of one accepted step
constant float kLSTrustAngle = 0.35f;  // rad, largest rotation and per-torsion change

// Intramolecular forces scatter to both atoms of a pair, so the pair loop cannot simply be
// strided over lanes and written per atom. Metal has no threadgroup float atomic, so the
// scatter accumulates in fixed point. Pair derivatives are bounded by the Vina terms (|dE/dr|
// stays below ~10 kcal/mol/Å) and an atom has fewer than 128 partners, so a component stays
// under ~1280 against the ±262144 this scale represents, while the quantum of 1.2e-4 enters
// only the search direction — every energy that is compared or reported stays in float.
// Once scattered pair forces are read per atom, the same atomic_int[N*3] buffer stores the
// assembled float3 forces via bit-cast (as_type<int>/<float>), saving 16N bytes of threadgroup
// memory per pose and raising SIMDgroup occupancy on Apple Silicon.
constant float kLSForceScale = 8192.0f;

static inline float3 lsLoadForce(threadgroup atomic_int *forceBuf, uint atomIdx) {
    return float3(
        as_type<float>(atomic_load_explicit(&forceBuf[atomIdx * 3u + 0u], memory_order_relaxed)),
        as_type<float>(atomic_load_explicit(&forceBuf[atomIdx * 3u + 1u], memory_order_relaxed)),
        as_type<float>(atomic_load_explicit(&forceBuf[atomIdx * 3u + 2u], memory_order_relaxed)));
}

static inline void lsStoreForce(threadgroup atomic_int *forceBuf, uint atomIdx, float3 f) {
    atomic_store_explicit(&forceBuf[atomIdx * 3u + 0u], as_type<int>(f.x), memory_order_relaxed);
    atomic_store_explicit(&forceBuf[atomIdx * 3u + 1u], as_type<int>(f.y), memory_order_relaxed);
    atomic_store_explicit(&forceBuf[atomIdx * 3u + 2u], as_type<int>(f.z), memory_order_relaxed);
}

/// Project translation components of a search direction to 0 on active clamped box faces
/// so L-BFGS / Armijo slope reflects the actual feasible movement rather than pushing into a wall.
static inline float2 lsProjectBoxDir(
    float2 dir, float3 translation, float3 searchMin, float3 searchMax, uint lane)
{
    if (lane < 3u) {
        if ((translation[lane] <= searchMin[lane] + 1e-6f && dir.x < 0.0f) ||
            (translation[lane] >= searchMax[lane] - 1e-6f && dir.x > 0.0f)) {
            dir.x = 0.0f;
        }
    }
    return dir;
}

static inline void lsAccumConstraintForce(threadgroup atomic_int *forceBuf, uint ai, float3 delta) {
    lsStoreForce(forceBuf, ai, lsLoadForce(forceBuf, ai) + delta);
}

static inline void lsAccumConstraintForce(threadgroup float3 *forceBuf, uint ai, float3 delta) {
    forceBuf[ai] += delta;
}

/// Single-lane pharmacophore constraint evaluation with force update directly into forceBuf.
template <typename ForcePtr>
static inline float lsEvalConstraintsIntoForceBuf(
    threadgroup float3               *pos,
    ForcePtr                          forceBuf,
    constant DockLigandAtom          *ligandAtoms,
    uint                              nAtoms,
    constant PharmacophoreConstraint *constraints,
    constant PharmacophoreParams     &params)
{
    if (params.numConstraints == 0 || params.globalScale < 1e-6f) return 0.0f;

    uint nC = min(params.numConstraints, MAX_PHARMACOPHORE_CONSTRAINTS);
    uint nG = min(params.numGroups, MAX_PHARMACOPHORE_CONSTRAINTS);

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
            float d = distance(pos[ai], con.position);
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
                float d = distance(pos[a], con.position);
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
            totalPenalty += groupStrength[g] * v * v * params.globalScale;
            uint ai = groupBestAtom[g];
            uint ci = groupBestConstraint[g];
            float3 diff = pos[ai] - constraints[ci].position;
            float dist = length(diff);
            if (dist > 1e-6f) {
                float3 grad = 2.0f * groupStrength[g] * v * params.globalScale * (diff / dist);
                lsAccumConstraintForce(forceBuf, ai, -grad);
            }
        }
    }
    return totalPenalty;
}

// Threadgroup memory is the scarce resource of this kernel: its cost per pose grows almost
// in proportion to the bytes a threadgroup reserves, because that reservation bounds how
// many SIMD groups the GPU keeps resident. Only per-atom state lives there, in arrays sized
// by the kernel variant that fits the ligand. Pose-space vectors (gradient, direction,
// L-BFGS history, torsions) are spread over the lanes' registers instead: of the at most 38
// degrees of freedom (3 translation, 3 rotation, 32 torsions), lane L carries number L in
// `x` and number L + 32 in `y`. Components past the pose's own count stay zero.

/// Inner product of two pose-space vectors, returned on every lane.
static inline float lsDot(float2 a, float2 b) {
    return simd_sum(a.x * b.x + a.y * b.y);
}

/// Component `index` of a pose-space vector, returned on every lane.
static inline float lsComponent(float2 v, uint index) {
    return simd_broadcast(index < 32u ? v.x : v.y, ushort(index & 31u));
}

/// Wrap an angle into [-π, π).
static inline float lsWrapAngle(float angle) {
    return angle - 2.0f * M_PI_F * floor((angle + M_PI_F) / (2.0f * M_PI_F));
}

/// Advance a unit quaternion by an axis-angle increment.
static inline float4 lsQuatIncrement(float4 q, float3 axisAngle) {
    float angle2 = dot(axisAngle, axisAngle);
    if (angle2 < 1e-18f) return q;
    float invAngle = rsqrt(angle2);
    float halfAngle = 0.5f * angle2 * invAngle;
    float cosH;
    float sinH = sincos(halfAngle, cosH);
    float4 dq = float4(axisAngle * (invAngle * sinH), cosH);
    return normalize(float4(
        dq.w * q.x + dq.x * q.w + dq.y * q.z - dq.z * q.y,
        dq.w * q.y - dq.x * q.z + dq.y * q.w + dq.z * q.x,
        dq.w * q.z + dq.x * q.y - dq.y * q.x + dq.z * q.w,
        dq.w * q.w - dq.x * q.x - dq.y * q.y - dq.z * q.z));
}

/// Rebuild `pos` from a pose state. The rigid transform spreads over lanes; torsions are
/// applied in order because a nested torsion's pivot moves with its parent, but each
/// torsion's moving atoms spread over lanes. Torsion angles are read directly from the
/// lane-distributed register vector via SIMD broadcast (avoiding threadgroup scratch).
static inline void lsBuildPositions(
    threadgroup float3        *pos,
    float3                     translation,
    float4                     rotation,
    float2                     torsions,
    constant DockLigandAtom   *atoms,
    uint                       nA,
    uint                       nTor,
    constant TorsionEdge      *edges,
    constant int32_t          *movingIndices,
    uint                       lane)
{
    float3x3 rotMat = quatToMat3(rotation);
    for (uint a = lane; a < nA; a += 32)
        pos[a] = rotMat * atoms[a].position + translation;
    simdgroup_barrier(mem_flags::mem_threadgroup);

    for (uint t = 0; t < nTor; t++) {
        // Every lane receives the same angle and edge, so a skipped torsion skips its barrier
        // on all lanes together.
        float angle = lsComponent(torsions, 6u + t);
        TorsionEdge edge = edges[t];
        if (abs(angle) < 1e-6f || edge.movingCount <= 0) continue;
        if (edge.atom1 < 0 || uint(edge.atom1) >= nA || edge.atom2 < 0 || uint(edge.atom2) >= nA) continue;
        float3 pivot = pos[edge.atom1];
        float3 axisVec = pos[edge.atom2] - pivot;
        float axisLen2 = dot(axisVec, axisVec);
        if (axisLen2 < 1e-12f) continue;
        float3 axis = axisVec * rsqrt(axisLen2);
        float cosA;
        float sinA = sincos(angle, cosA);
        float oneMinusCos = 1.0f - cosA;
        // A torsion never moves its own pivot atoms, so these reads cannot tear.
        for (int i = int(lane); i < edge.movingCount; i += 32) {
            int ai = movingIndices[edge.movingStart + i];
            if (ai < 0 || uint(ai) >= nA) continue;
            float3 v = pos[ai] - pivot;
            pos[ai] = pivot + v * cosA + cross(axis, v) * sinA + axis * (dot(axis, v) * oneMinusCos);
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
    }
}

/// Energy of one configuration, split the way `scorePoses` reports it so the kernel can
/// publish the same pose fields without a separate scoring pass.
struct LSEnergy {
    float total;       // (inter + intraDelta) * norm + boundary + constraint
    float inter;       // affinity-map or explicit sum, before normalisation
    float intraDelta;  // intramolecular energy minus the input conformer's
    float boundary;    // wPenalty * out-of-box penalty
    float constraint;  // pharmacophore penalty
};

/// Explicit-atom energy (and optional analytical forces) against pocket-culled protein atoms.
/// Eliminates the 0.375 Å grid trilinear discretization error for final pose refinement.
static inline LSEnergy lsEnergyExplicit(
    threadgroup float3        *pos,
    threadgroup atomic_int    *forceBuf,
    threadgroup float3        *tg_pPos,
    threadgroup int           *tg_pType,
    constant DockLigandAtom   *atoms,
    uint                       nA,
    constant GridProteinAtom  *proteinAtoms,
    uint                       nProt,
    constant uint32_t         *intraPairs,
    uint                       nPairs,
    constant GridParams       &gp,
    float                      referenceIntra,
    float                      normFactor,
    constant PharmacophoreConstraint *pharmaConstraints,
    constant PharmacophoreParams     &pharmaParams,
    bool                       wantForces,
    uint                       lane)
{
    const bool trackPairForces = wantForces && (nPairs > 0u);
    if (trackPairForces) {
        for (uint i = lane; i < nA * 3u; i += 32)
            atomic_store_explicit(&forceBuf[i], 0, memory_order_relaxed);
        simdgroup_barrier(mem_flags::mem_threadgroup);
    }

    // Intramolecular pairs spread over lanes.
    float laneIntra = 0.0f;
    if (nPairs > 0u) {
        if (wantForces) {
            for (uint p = lane; p < nPairs; p += 32) {
                uint packed = intraPairs[p];
                uint i = packed & 0xFFFFu;
                uint j = packed >> 16u;
                if (i >= nA || j >= nA) continue;
                float3 diff = pos[i] - pos[j];
                float r2 = dot(diff, diff);
                if (r2 >= 64.0f || r2 < 1e-12f) continue;
                float invR = rsqrt(r2);
                float r = r2 * invR;
                float dEdr;
                laneIntra += vinaPairEnergyWithDeriv(atoms[i].vinaType, atoms[j].vinaType, r, dEdr);
                if (dEdr != 0.0f) {
                    float3 gc = (normFactor * dEdr * invR) * diff;
                    for (uint d = 0; d < 3; d++) {
                        int quantum = int(rint(gc[d] * kLSForceScale));
                        if (quantum != 0) {
                            atomic_fetch_add_explicit(&forceBuf[i * 3u + d], -quantum, memory_order_relaxed);
                            atomic_fetch_add_explicit(&forceBuf[j * 3u + d],  quantum, memory_order_relaxed);
                        }
                    }
                }
            }
        } else {
            for (uint p = lane; p < nPairs; p += 32) {
                uint packed = intraPairs[p];
                uint i = packed & 0xFFFFu;
                uint j = packed >> 16u;
                if (i >= nA || j >= nA) continue;
                float r2 = distance_squared(pos[i], pos[j]);
                if (r2 >= 64.0f || r2 < 1e-12f) continue;
                laneIntra += vinaPairEnergy(atoms[i].vinaType, atoms[j].vinaType, sqrt(r2));
            }
        }
    }
    float intra = (nPairs > 0u) ? simd_sum(laneIntra) : 0.0f;
    if (trackPairForces) simdgroup_barrier(mem_flags::mem_threadgroup);

    // Explicit protein-ligand pairwise evaluation: single pass over protein atoms with
    // ligand bounding-sphere culling and SIMD-compacted tiles; each lane owns its strided
    // ligand atoms (at most 4 per lane for nA <= 128) in registers, eliminating per-atom
    // simd_sum and redundant global reads of proteinAtoms.
    float3 laneCentroid = float3(0.0f);
    for (uint a = lane; a < nA; a += 32u) laneCentroid += pos[a];
    float3 ligCentroid = simd_sum(laneCentroid) / float(max(nA, 1u));
    float laneMaxR2 = 0.0f;
    for (uint a = lane; a < nA; a += 32u) {
        laneMaxR2 = max(laneMaxR2, distance_squared(pos[a], ligCentroid));
    }
    float cullR = sqrt(simd_max(laneMaxR2)) + 8.0f + 1e-4f;
    float cullR2 = cullR * cullR;

    float3 myPos[4];
    int    myType[4];
    float  myE[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float3 myF[4] = {float3(0.0f), float3(0.0f), float3(0.0f), float3(0.0f)};
    uint myCount = 0u;
    for (uint a = lane; a < nA; a += 32u) {
        myPos[myCount] = pos[a];
        myType[myCount] = atoms[a].vinaType;
        myCount++;
    }

    for (uint base = 0u; base < nProt; base += 32u) {
        uint pIdx = base + lane;
        float3 pPos = float3(0.0f);
        int pType = -1;
        bool keep = false;
        if (pIdx < nProt) {
            pPos = proteinAtoms[pIdx].position;
            if (distance_squared(pPos, ligCentroid) < cullR2) {
                pType = proteinAtoms[pIdx].vinaType;
                keep = true;
            }
        }
        uint kVal = keep ? 1u : 0u;
        uint prefix = simd_prefix_exclusive_sum(kVal);
        uint kept = simd_sum(kVal);
        if (kept == 0u) continue;
        if (keep) {
            tg_pPos[prefix] = pPos;
            tg_pType[prefix] = pType;
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);

        if (wantForces) {
            for (uint k = 0u; k < kept; k++) {
                float3 pp = tg_pPos[k];
                int pt = tg_pType[k];
                for (uint m = 0u; m < myCount; m++) {
                    float3 diff = myPos[m] - pp;
                    float dist2 = dot(diff, diff);
                    if (dist2 >= 64.0f) continue;
                    float invDist = rsqrt(max(dist2, 1e-12f));
                    float dist = max(dist2, 1e-12f) * invDist;
                    float dEdr;
                    myE[m] += vinaPairEnergyWithDeriv(myType[m], pt, dist, dEdr);
                    if (dEdr != 0.0f && dist2 > 1e-12f) {
                        myF[m] -= (normFactor * dEdr * invDist) * diff;
                    }
                }
            }
        } else {
            for (uint k = 0u; k < kept; k++) {
                float3 pp = tg_pPos[k];
                int pt = tg_pType[k];
                for (uint m = 0u; m < myCount; m++) {
                    float dist2 = distance_squared(myPos[m], pp);
                    if (dist2 >= 64.0f) continue;
                    myE[m] += vinaPairEnergy(myType[m], pt, sqrt(max(dist2, 1e-12f)));
                }
            }
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
    }

    float3 boxMin = searchBoxMin(gp);
    float3 boxMax = searchBoxMax(gp);
    float laneInter = 0.0f;
    float lanePenalty = 0.0f;
    if (wantForces) {
        for (uint m = 0u; m < myCount; m++) {
            uint a = lane + m * 32u;
            float3 boxGrad;
            lanePenalty += outOfBoxPenaltyWithGrad(myPos[m], boxMin, boxMax, boxGrad);
            laneInter += myE[m];
            float3 f = myF[m] - wPenalty * boxGrad;
            if (trackPairForces) {
                float3 scattered = float3(
                    float(atomic_load_explicit(&forceBuf[a * 3u + 0u], memory_order_relaxed)),
                    float(atomic_load_explicit(&forceBuf[a * 3u + 1u], memory_order_relaxed)),
                    float(atomic_load_explicit(&forceBuf[a * 3u + 2u], memory_order_relaxed)));
                f += scattered / kLSForceScale;
            }
            lsStoreForce(forceBuf, a, f);
        }
    } else {
        for (uint m = 0u; m < myCount; m++) {
            lanePenalty += outOfBoxPenalty(myPos[m], boxMin, boxMax);
            laneInter += myE[m];
        }
    }

    LSEnergy e;
    e.inter = simd_sum(laneInter);
    e.intraDelta = intra - referenceIntra;
    e.boundary = wPenalty * simd_sum(lanePenalty);
    e.constraint = 0.0f;
    if (wantForces) simdgroup_barrier(mem_flags::mem_threadgroup);

    if (pharmaParams.numConstraints > 0) {
        float pen = 0.0f;
        if (lane == 0) {
            pen = wantForces
                ? lsEvalConstraintsIntoForceBuf(pos, forceBuf, atoms, nA, pharmaConstraints, pharmaParams)
                : evaluateConstraintPenalty(pos, atoms, nA, pharmaConstraints, pharmaParams);
        }
        e.constraint = simd_broadcast_first(pen);
        if (wantForces) simdgroup_barrier(mem_flags::mem_threadgroup);
    }
    e.total = (e.inter + e.intraDelta) * normFactor + e.boundary + e.constraint;
    return e;
}

/// Project per-atom forces onto the pose degrees of freedom and return dE/dq as a pose-space
/// vector (translation, rotation about the global axes, then one component per torsion).
static inline float2 lsProjectGradient(
    threadgroup float3      *pos,
    threadgroup atomic_int  *forceBuf,
    float3                   translation,
    uint                     nA,
    uint                     nTor,
    constant TorsionEdge    *edges,
    constant int32_t        *movingIndices,
    uint                     lane)
{
    float3 laneForce = float3(0.0f);
    float3 laneTorque = float3(0.0f);
    for (uint a = lane; a < nA; a += 32) {
        float3 f = lsLoadForce(forceBuf, a);
        laneForce += f;
        laneTorque += cross(pos[a] - translation, f);
    }
    float3 totalForce = simd_sum(laneForce);
    float3 totalTorque = simd_sum(laneTorque);

    float2 grad = float2(0.0f);
    if (lane < 3u) grad.x = -totalForce[lane];
    else if (lane < 6u) grad.x = -totalTorque[lane - 3u];

    for (uint t = 0; t < nTor; t++) {
        TorsionEdge edge = edges[t];
        float value = 0.0f;
        if (edge.movingCount > 0 && edge.atom1 >= 0 && uint(edge.atom1) < nA
            && edge.atom2 >= 0 && uint(edge.atom2) < nA) {
            float3 pivot = pos[edge.atom1];
            float3 axisVec = pos[edge.atom2] - pivot;
            float axisLen2 = dot(axisVec, axisVec);
            if (axisLen2 > 1e-12f) {
                float3 axis = axisVec * rsqrt(axisLen2);
                float laneTwist = 0.0f;
                for (int i = int(lane); i < edge.movingCount; i += 32) {
                    int ai = movingIndices[edge.movingStart + i];
                    if (ai >= 0 && uint(ai) < nA)
                        laneTwist += dot(cross(pos[ai] - pivot, lsLoadForce(forceBuf, uint(ai))), axis);
                }
                value = -simd_sum(laneTwist);
            }
        }
        uint component = 6u + t;
        if ((component & 31u) == lane) {
            if (component < 32u) grad.x = value;
            else grad.y = value;
        }
    }
    return grad;
}

/// Rodrigues rotation matrix about unit axis `u` by `angle` radians (column-major).
static inline float3x3 lsAxisAngleMat3(float3 u, float angle) {
    float c;
    float s = sincos(angle, c);
    float t = 1.0f - c;
    float xy = u.x * u.y * t, xz = u.x * u.z * t, yz = u.y * u.z * t;
    float xs = u.x * s, ys = u.y * s, zs = u.z * s;
    return float3x3(
        float3(c + u.x * u.x * t, xy + zs,           xz - ys),
        float3(xy - zs,           c + u.y * u.y * t, yz + xs),
        float3(xz + ys,           yz - xs,           c + u.z * u.z * t)
    );
}

// Segment s lives in lane s % 32. With 32 torsions, the last segment uses lane 0.
// The root transform is still available to all lanes before depth 1. Later levels
// have non-root parents, and segment 32 is a leaf (parents precede children).
static inline uint lsSegment(uint lane, uint nTor) {
    return lane == 0u && nTor == 32u ? 32u : lane;
}

/// Parallel rigid-segment forward kinematics.
/// Computes all local torsion matrices in parallel, propagates world transforms down `maxDepth`
/// tree levels via 1-cycle SIMD shuffles (zero torsion barriers), and transforms all atoms in
/// one pass. Also caches world-space torsion pivots/axes for bottom-up gradient projection.
static inline void lsBuildPositionsFK(
    threadgroup float3         *tg_pos,
    threadgroup float3         *tg_worldPivot,
    threadgroup float3         *tg_worldAxis,
    float3                      translation,
    float4                      rotation,
    float2                      torsions,
    constant DockLigandAtom    *atoms,
    constant RigidSegment      *segs,
    constant uint8_t           *atomSeg,
    uint                        nA,
    uint                        nTor,
    uint                        maxDepth,
    uint                        lane)
{
    uint nSeg = nTor + 1u;
    float3x3 locR = float3x3(float3(1.0f, 0.0f, 0.0f),
                             float3(0.0f, 1.0f, 0.0f),
                             float3(0.0f, 0.0f, 1.0f));
    float3 locT = float3(0.0f);
    int parent = -1;
    uint myDepth = 0u;
    float3 myPivot = float3(0.0f);
    float3 myAxis = float3(0.0f, 0.0f, 1.0f);

    float3x3 wR = quatToMat3(rotation);
    float3 wT = translation;

    // Fetch lane `s`'s torsion angle (component 6 + s - 1 = s + 5) uniformly via simd_shuffle.
    float angleX = simd_shuffle(torsions.x, ushort((lane + 5u) & 31u));
    float angleY = simd_shuffle(torsions.y, ushort((lane + 5u) & 31u));
    uint segment = lsSegment(lane, nTor);
    if (segment > 0u && segment < nSeg) {
        RigidSegment seg = segs[segment];
        parent = seg.parentSeg;
        myDepth = seg.depth;
        myPivot = seg.localPivot.xyz;
        myAxis = seg.localAxis.xyz;
        float angle = (segment < 27u) ? angleX : angleY;
        if (seg.valid != 0u && abs(angle) >= 1e-6f) {
            locR = lsAxisAngleMat3(myAxis, angle);
            locT = myPivot - locR * myPivot;
        }
    }

    for (uint d = 1u; d <= maxDepth; d++) {
        ushort pLane = ushort(max(parent, 0));
        float3 pC0 = simd_shuffle(wR[0], pLane);
        float3 pC1 = simd_shuffle(wR[1], pLane);
        float3 pC2 = simd_shuffle(wR[2], pLane);
        float3 pT  = simd_shuffle(wT, pLane);
        if (myDepth == d) {
            float3x3 pR = float3x3(pC0, pC1, pC2);
            wR = pR * locR;
            wT = pR * locT + pT;
        }
    }

    if (segment > 0u && segment < nSeg) {
        tg_worldPivot[lane] = wR * myPivot + wT;
        tg_worldAxis[lane] = wR * myAxis;
    }

    for (uint base = 0u; base < nA; base += 32u) {
        uint a = base + lane;
        uint atomSegment = a < nA ? uint(atomSeg[a]) : 0u;
        ushort s = ushort(atomSegment & 31u);
        float3 r0 = simd_shuffle(wR[0], s);
        float3 r1 = simd_shuffle(wR[1], s);
        float3 r2 = simd_shuffle(wR[2], s);
        float3 rt = simd_shuffle(wT, s);
        if (a < nA) {
            float3 lp = atoms[a].position;
            tg_pos[a] = nTor == 32u && atomSegment == 0u
                ? quatToMat3(rotation) * lp + translation
                : r0 * lp.x + r1 * lp.y + r2 * lp.z + rt;
        }
    }
    simdgroup_barrier(mem_flags::mem_threadgroup);
}

/// Fast Vina pair energy for pre-packed intramolecular pairs (precomputed radSum + flags).
static inline float lsVinaPairPacked(float r, float radSum, bool isHydro, bool isHBond) {
    float d = r - radSum;
    float d2 = d * 2.0f;
    float dm3h = (d - 3.0f) * 0.5f;
    float e = wGauss1 * exp(-(d2 * d2)) + wGauss2 * exp(-(dm3h * dm3h));
    if (d < 0.0f) e += wRepulsion * d * d;
    if (isHydro)  e += wHydrophobic * clamp(1.5f - d, 0.0f, 1.0f);
    if (isHBond)  e += wHBond * clamp((-d) * (1.0f / 0.7f), 0.0f, 1.0f);
    return e;
}

/// Fast Vina pair energy + analytical dE/dr for pre-packed intramolecular pairs.
static inline float lsVinaPairPackedWithDeriv(
    float r, float radSum, bool isHydro, bool isHBond, thread float &dEdr)
{
    float d = r - radSum;
    float d2 = d * 2.0f;
    float g1 = exp(-(d2 * d2));
    float dm3h = (d - 3.0f) * 0.5f;
    float g2 = exp(-(dm3h * dm3h));
    float e = wGauss1 * g1 + wGauss2 * g2;
    dEdr = wGauss1 * g1 * (-8.0f * d) + wGauss2 * g2 * (-dm3h);
    if (d < 0.0f) {
        e += wRepulsion * d * d;
        dEdr += 2.0f * wRepulsion * d;
    }
    if (isHydro) {
        e += wHydrophobic * clamp(1.5f - d, 0.0f, 1.0f);
        if (d > 0.5f && d < 1.5f) dEdr -= wHydrophobic;
    }
    if (isHBond) {
        e += wHBond * clamp((-d) * (1.0f / 0.7f), 0.0f, 1.0f);
        if (d > -0.7f && d < 0.0f) dEdr -= wHBond * (1.0f / 0.7f);
    }
    return e;
}

/// Energy and analytical force evaluation against typed Vina affinity maps using
/// 32-bit pre-packed undirected intramolecular pairs (1x pair evaluation, balanced across
/// all 32 lanes, zero XS table lookups). Reuses `tg_force`'s 16-byte slots as atomic_int[4]
/// during pair accumulation so each lane converts its own atom in place with zero race.
static inline LSEnergy lsEnergyFast(
    threadgroup float3         *tg_pos,
    threadgroup float3         *tg_force,
    threadgroup const int8_t   *tg_type,
    constant DockLigandAtom    *atoms,
    uint                        nA,
    constant uint32_t          *packedIntraPairs,
    uint                        nPackedPairs,
    device const half          *affinityMaps,
    device const int32_t       *typeIndexLookup,
    constant GridParams        &gp,
    float                       referenceIntra,
    float                       normFactor,
    constant PharmacophoreConstraint *pharmaConstraints,
    constant PharmacophoreParams     &pharmaParams,
    bool                        wantForces,
    uint                        lane)
{
    float3 boxMin = searchBoxMin(gp);
    float3 boxMax = searchBoxMax(gp);
    float laneIntra = 0.0f;
    float laneGrid = 0.0f;
    float lanePenalty = 0.0f;

    // A torsion changes the heavy-atom centroid even when the translation
    // parameter stays fixed. Differentiate the restraint through every atom.
    float3 offset = 0;
    if (gp.siteBias > 0) {
        for (uint a = lane; a < nA; a += 32u) offset += tg_pos[a];
        offset = simd_sum(offset) / float(nA) - gp.searchCenter;
    }

    if (wantForces) {
        threadgroup atomic_int *abuf = (threadgroup atomic_int *)tg_force;
        if (nPackedPairs > 0u) {
            for (uint i = lane; i < nA * 4u; i += 32u) {
                atomic_store_explicit(&abuf[i], 0, memory_order_relaxed);
            }
            simdgroup_barrier(mem_flags::mem_threadgroup);
            for (uint p = lane; p < nPackedPairs; p += 32u) {
                uint packed = packedIntraPairs[p];
                uint i = packed & 0x7Fu;
                uint j = (packed >> 7u) & 0x7Fu;
                float3 diff = tg_pos[i] - tg_pos[j];
                float r2 = dot(diff, diff);
                if (r2 >= 64.0f || r2 < 1e-12f) continue;
                float invR = rsqrt(r2);
                float r = r2 * invR;
                float radSum = float(packed >> 16u) * 0.1f;
                float dEdr;
                laneIntra += lsVinaPairPackedWithDeriv(
                    r, radSum, (packed & (1u << 14u)) != 0u, (packed & (1u << 15u)) != 0u, dEdr);
                if (dEdr != 0.0f) {
                    float3 gc = (normFactor * dEdr * invR) * diff;
                    int qx = int(rint(gc.x * kLSForceScale));
                    int qy = int(rint(gc.y * kLSForceScale));
                    int qz = int(rint(gc.z * kLSForceScale));
                    if (qx != 0) {
                        atomic_fetch_add_explicit(&abuf[i * 4u + 0u], -qx, memory_order_relaxed);
                        atomic_fetch_add_explicit(&abuf[j * 4u + 0u],  qx, memory_order_relaxed);
                    }
                    if (qy != 0) {
                        atomic_fetch_add_explicit(&abuf[i * 4u + 1u], -qy, memory_order_relaxed);
                        atomic_fetch_add_explicit(&abuf[j * 4u + 1u],  qy, memory_order_relaxed);
                    }
                    if (qz != 0) {
                        atomic_fetch_add_explicit(&abuf[i * 4u + 2u], -qz, memory_order_relaxed);
                        atomic_fetch_add_explicit(&abuf[j * 4u + 2u],  qz, memory_order_relaxed);
                    }
                }
            }
            simdgroup_barrier(mem_flags::mem_threadgroup);
        }
        for (uint a = lane; a < nA; a += 32u) {
            float3 pa = tg_pos[a];
            float3 boxGrad;
            lanePenalty += outOfBoxPenaltyWithGrad(pa, boxMin, boxMax, boxGrad);
            float3 f = -wPenalty * boxGrad;
            if (insideGrid(pa, gp)) {
                float3 grad;
                laneGrid += sampleTypedAffinityMapWithGrad(
                    affinityMaps, typeIndexLookup, int(tg_type[a]), pa, gp, grad);
                f -= grad * normFactor;
            }
            if (nPackedPairs > 0u) {
                f += float3(
                    float(atomic_load_explicit(&abuf[a * 4u + 0u], memory_order_relaxed)),
                    float(atomic_load_explicit(&abuf[a * 4u + 1u], memory_order_relaxed)),
                    float(atomic_load_explicit(&abuf[a * 4u + 2u], memory_order_relaxed))
                ) * (1.0f / kLSForceScale);
            }
            tg_force[a] = f - (2.f * gp.siteBias / float(nA)) * offset;
        }
    } else {
        for (uint p = lane; p < nPackedPairs; p += 32u) {
            uint packed = packedIntraPairs[p];
            uint i = packed & 0x7Fu;
            uint j = (packed >> 7u) & 0x7Fu;
            float r2 = distance_squared(tg_pos[i], tg_pos[j]);
            if (r2 >= 64.0f || r2 < 1e-12f) continue;
            float radSum = float(packed >> 16u) * 0.1f;
            laneIntra += lsVinaPairPacked(
                r2 * rsqrt(r2), radSum, (packed & (1u << 14u)) != 0u, (packed & (1u << 15u)) != 0u);
        }
        for (uint a = lane; a < nA; a += 32u) {
            float3 pa = tg_pos[a];
            lanePenalty += outOfBoxPenalty(pa, boxMin, boxMax);
            if (insideGrid(pa, gp)) {
                laneGrid += sampleTypedAffinityMap(
                    affinityMaps, typeIndexLookup, int(tg_type[a]), pa, gp);
            }
        }
    }

    LSEnergy e;
    e.inter = simd_sum(laneGrid);
    e.intraDelta = ((nPackedPairs > 0u) ? simd_sum(laneIntra) : 0.0f) - referenceIntra;
    e.boundary = wPenalty * simd_sum(lanePenalty);
    e.constraint = gp.siteBias * dot(offset, offset);
    if (wantForces) simdgroup_barrier(mem_flags::mem_threadgroup);

    if (pharmaParams.numConstraints > 0) {
        float pen = 0.0f;
        if (lane == 0) {
            pen = wantForces
                ? lsEvalConstraintsIntoForceBuf(tg_pos, tg_force, atoms, nA, pharmaConstraints, pharmaParams)
                : evaluateConstraintPenalty(tg_pos, atoms, nA, pharmaConstraints, pharmaParams);
        }
        e.constraint += simd_broadcast_first(pen);
        if (wantForces) simdgroup_barrier(mem_flags::mem_threadgroup);
    }
    e.total = (e.inter + e.intraDelta) * normFactor + e.boundary + e.constraint;
    return e;
}

/// Bottom-up O(N + maxDepth) gradient projection on the rigid-segment tree via SIMD shuffles.
/// Eliminates the serial per-torsion movingIndices loops and per-torsion simd_sum reductions.
static inline float2 lsProjectGradientFK(
    threadgroup float3         *tg_pos,
    threadgroup float3         *tg_force,
    threadgroup float3         *tg_worldPivot,
    threadgroup float3         *tg_worldAxis,
    float3                      translation,
    constant RigidSegment      *segs,
    constant uint8_t           *segAtoms,
    constant uint8_t           *segChildren,
    uint                        nA,
    uint                        nTor,
    uint                        maxDepth,
    uint                        maxChildren,
    uint                        lane)
{
    float2 grad = float2(0.0f);
    // At full capacity there is no separate root lane to collect the total wrench.
    if (nTor == 0u || nTor == 32u) {
        float3 laneForce = float3(0.0f);
        float3 laneTorque = float3(0.0f);
        for (uint a = lane; a < nA; a += 32u) {
            float3 f = tg_force[a];
            laneForce += f;
            laneTorque += cross(tg_pos[a] - translation, f);
        }
        float3 totalForce = simd_sum(laneForce);
        float3 totalTorque = simd_sum(laneTorque);
        if (lane < 3u) grad.x = -totalForce[lane];
        else if (lane < 6u) grad.x = -totalTorque[lane - 3u];
        if (nTor == 0u) return grad;
    }

    uint nSeg = nTor + 1u;
    float3 segF = float3(0.0f);
    float3 segM = float3(0.0f);
    uint myDepth = 0u;
    uint cStart = 0u;
    uint cCount = 0u;
    uint myValid = 0u;

    uint segment = lsSegment(lane, nTor);
    if (segment < nSeg) {
        RigidSegment sg = segs[segment];
        myDepth = sg.depth;
        cStart = sg.childStart;
        cCount = sg.childCount;
        myValid = sg.valid;
        uint aEnd = uint(sg.atomStart) + uint(sg.atomCount);
        for (uint k = sg.atomStart; k < aEnd; k++) {
            uint a = segAtoms[k];
            float3 f = tg_force[a];
            segF += f;
            segM += cross(tg_pos[a], f);
        }
    }

    float myTorsGrad = 0.0f;
    for (int d = int(maxDepth); d >= 1; d--) {
        if (segment > 0u && segment < nSeg && myDepth == uint(d)) {
            myTorsGrad = (myValid != 0u)
                ? -dot(segM - cross(tg_worldPivot[lane], segF), tg_worldAxis[lane])
                : 0.0f;
        }
        for (uint k = 0u; k < maxChildren; k++) {
            bool active = (segment < nSeg && myDepth == uint(d - 1) && k < cCount);
            ushort ch = active ? ushort(segChildren[cStart + k] & 31u) : ushort(0);
            float3 cf = simd_shuffle(segF, ch);
            float3 cm = simd_shuffle(segM, ch);
            if (active) {
                segF += cf;
                segM += cm;
            }
        }
    }

    if (nTor < 32u) {
        float3 totalForce = simd_broadcast_first(segF);
        float3 totalTorque = simd_broadcast_first(segM) - cross(translation, totalForce);
        if (lane < 3u) grad.x = -totalForce[lane];
        else if (lane < 6u) grad.x = -totalTorque[lane - 3u];
    }

    float tValX = simd_shuffle(myTorsGrad, ushort(lane >= 6u ? lane - 5u : 0u));
    if (lane >= 6u && lane < 6u + nTor) grad.x = tValX;
    float tValY = simd_shuffle(myTorsGrad, ushort((lane + 27u) & 31u));
    if (lane + 32u < 6u + nTor) grad.y = tValY;

    return grad;
}

/// Core register-only L-BFGS refinement against typed Vina affinity maps using rigid-segment
/// forward kinematics, pre-packed undirected intra-pairs, and unrolled 6-deep shift-register
/// history (zero dynamic array indexing -> zero thread-local stack spills).
static inline LSEnergy lsRefineFastCore(
    thread float3              &translation,
    thread float4              &rotation,
    thread float2              &torsions,
    constant DockLigandAtom    *ligandAtoms,
    device const half          *affinityMaps,
    device const int32_t       *typeIndexLookup,
    constant GridParams        &gridParams,
    constant GAParams          &gaParams,
    constant RigidSegment      *segs,
    constant uint8_t           *atomSeg,
    constant uint8_t           *segAtoms,
    constant uint8_t           *segChildren,
    constant uint32_t          *packedIntraPairs,
    constant PharmacophoreConstraint *pharmaConstraints,
    constant PharmacophoreParams &pharmaParams,
    uint                        maxDepth,
    uint                        maxChildren,
    threadgroup float3         *tg_pos,
    threadgroup float3         *tg_force,
    threadgroup const int8_t   *tg_type,
    threadgroup float3         *tg_worldPivot,
    threadgroup float3         *tg_worldAxis,
    uint                        nA,
    uint                        nTor,
    uint                        nPackedPairs,
    float3                      searchMin,
    float3                      searchMax,
    float                       normFactor,
    bool                        torsionInX,
    bool                        torsionInY,
    uint                        lane)
{
    lsBuildPositionsFK(tg_pos, tg_worldPivot, tg_worldAxis, translation, rotation, torsions,
                       ligandAtoms, segs, atomSeg, nA, nTor, maxDepth, lane);
    LSEnergy energy = lsEnergyFast(tg_pos, tg_force, tg_type, ligandAtoms, nA,
                                   packedIntraPairs, nPackedPairs,
                                   affinityMaps, typeIndexLookup, gridParams,
                                   gaParams.referenceIntraEnergy, normFactor,
                                   pharmaConstraints, pharmaParams, true, lane);
    float2 grad = lsProjectGradientFK(tg_pos, tg_force, tg_worldPivot, tg_worldAxis, translation,
                                      segs, segAtoms, segChildren, nA, nTor, maxDepth, maxChildren, lane);
    if (lsDot(grad, grad) < 1e-6f) return energy;

    float2 s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f, s4 = 0.0f, s5 = 0.0f;
    float2 y0 = 0.0f, y1 = 0.0f, y2 = 0.0f, y3 = 0.0f, y4 = 0.0f, y5 = 0.0f;
    float  r0 = 0.0f, r1 = 0.0f, r2 = 0.0f, r3 = 0.0f, r4 = 0.0f, r5 = 0.0f;
    float gamma = 1.0f;
    uint stored = 0u;

    int maxSteps = max(int(gaParams.localSearchSteps), 1);
    for (int step = 0; step < maxSteps; step++) {
        // --- Direction: unrolled 6-deep L-BFGS two-loop recursion in registers ---
        float2 dir = grad;
        float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f, a4 = 0.0f, a5 = 0.0f;
        if (stored >= 1u) { a0 = r0 * lsDot(s0, dir); dir -= a0 * y0; }
        if (stored >= 2u) { a1 = r1 * lsDot(s1, dir); dir -= a1 * y1; }
        if (stored >= 3u) { a2 = r2 * lsDot(s2, dir); dir -= a2 * y2; }
        if (stored >= 4u) { a3 = r3 * lsDot(s3, dir); dir -= a3 * y3; }
        if (stored >= 5u) { a4 = r4 * lsDot(s4, dir); dir -= a4 * y4; }
        if (stored >= 6u) { a5 = r5 * lsDot(s5, dir); dir -= a5 * y5; }
        if (stored > 0u) dir *= gamma;
        if (stored >= 6u) { dir += (a5 - r5 * lsDot(y5, dir)) * s5; }
        if (stored >= 5u) { dir += (a4 - r4 * lsDot(y4, dir)) * s4; }
        if (stored >= 4u) { dir += (a3 - r3 * lsDot(y3, dir)) * s3; }
        if (stored >= 3u) { dir += (a2 - r2 * lsDot(y2, dir)) * s2; }
        if (stored >= 2u) { dir += (a1 - r1 * lsDot(y1, dir)) * s1; }
        if (stored >= 1u) { dir += (a0 - r0 * lsDot(y0, dir)) * s0; }
        dir = lsProjectBoxDir(-dir, translation, searchMin, searchMax, lane);

        float slope = lsDot(grad, dir);
        if (slope >= 0.0f) {
            dir = lsProjectBoxDir(-grad, translation, searchMin, searchMax, lane);
            slope = lsDot(grad, dir);
            stored = 0u;
            gamma = 1.0f;
        }
        if (slope > -1e-9f) break;

        // --- Armijo backtracking with L-BFGS reset + steepest-descent retry on failure ---
        float prevTotal = energy.total;
        float3 trialTranslation = translation;
        float4 trialRotation = rotation;
        float2 trialTorsions = torsions;
        float alpha = 1.0f;
        bool accepted = false;
        bool forcesCurrent = false;
        bool isLastStep = (step + 1 >= maxSteps);

        for (uint attemptMode = 0; attemptMode < 2u; attemptMode++) {
            float3 dirTranslation = float3(lsComponent(dir, 0u), lsComponent(dir, 1u), lsComponent(dir, 2u));
            float3 dirRotation = float3(lsComponent(dir, 3u), lsComponent(dir, 4u), lsComponent(dir, 5u));
            float laneTorsionMax = 0.0f;
            if (torsionInX) laneTorsionMax = abs(dir.x);
            if (torsionInY) laneTorsionMax = max(laneTorsionMax, abs(dir.y));
            float transNorm = length(dirTranslation);
            float rotNorm = length(dirRotation);
            float torsionMax = simd_max(laneTorsionMax);
            alpha = 1.0f;
            if (transNorm > 1e-12f) alpha = min(alpha, kLSTrustTrans / transNorm);
            if (rotNorm > 1e-12f) alpha = min(alpha, kLSTrustAngle / rotNorm);
            if (torsionMax > 1e-12f) alpha = min(alpha, kLSTrustAngle / torsionMax);

            for (uint attempt = 0; attempt < kLSMaxLineTry; attempt++) {
                trialTranslation = clamp(translation + alpha * dirTranslation, searchMin, searchMax);
                trialRotation = lsQuatIncrement(rotation, alpha * dirRotation);
                if (torsionInX) trialTorsions.x = lsWrapAngle(torsions.x + alpha * dir.x);
                if (torsionInY) trialTorsions.y = lsWrapAngle(torsions.y + alpha * dir.y);

                lsBuildPositionsFK(tg_pos, tg_worldPivot, tg_worldAxis,
                                   trialTranslation, trialRotation, trialTorsions,
                                   ligandAtoms, segs, atomSeg, nA, nTor, maxDepth, lane);
                forcesCurrent = (!isLastStep && attempt == 0u && stored > 0u);
                LSEnergy trialEnergy = lsEnergyFast(tg_pos, tg_force, tg_type, ligandAtoms, nA,
                                                    packedIntraPairs, nPackedPairs,
                                                    affinityMaps, typeIndexLookup, gridParams,
                                                    gaParams.referenceIntraEnergy, normFactor,
                                                    pharmaConstraints, pharmaParams, forcesCurrent, lane);
                if (trialEnergy.total <= prevTotal + kLSArmijoC1 * alpha * slope) {
                    energy = trialEnergy;
                    accepted = true;
                    break;
                }
                alpha *= 0.5f;
            }
            if (accepted || stored == 0u) break;
            stored = 0u;
            gamma = 1.0f;
            dir = lsProjectBoxDir(-grad, translation, searchMin, searchMax, lane);
            slope = lsDot(grad, dir);
            if (slope > -1e-9f) break;
        }
        if (!accepted) break;

        float2 applied = float2(0.0f);
        if (lane < 3u) applied.x = trialTranslation[lane] - translation[lane];
        else if (lane < 6u) applied.x = alpha * dir.x;
        else if (torsionInX) applied.x = lsWrapAngle(trialTorsions.x - torsions.x);
        if (torsionInY) applied.y = lsWrapAngle(trialTorsions.y - torsions.y);
        translation = trialTranslation;
        rotation = trialRotation;
        torsions = trialTorsions;

        if (isLastStep || (step >= 2 && (prevTotal - energy.total) < 5e-4f)) break;

        if (!forcesCurrent) {
            lsEnergyFast(tg_pos, tg_force, tg_type, ligandAtoms, nA,
                         packedIntraPairs, nPackedPairs,
                         affinityMaps, typeIndexLookup, gridParams,
                         gaParams.referenceIntraEnergy, normFactor,
                         pharmaConstraints, pharmaParams, true, lane);
        }
        float2 gradNext = lsProjectGradientFK(tg_pos, tg_force, tg_worldPivot, tg_worldAxis, translation,
                                              segs, segAtoms, segChildren, nA, nTor, maxDepth, maxChildren, lane);
        if (lsDot(gradNext, gradNext) < 1e-6f) break;

        float2 gradChange = gradNext - grad;
        float curvature = lsDot(applied, gradChange);
        if (curvature > 1e-10f) {
            s5 = s4; y5 = y4; r5 = r4;
            s4 = s3; y4 = y3; r4 = r3;
            s3 = s2; y3 = y2; r3 = r2;
            s2 = s1; y2 = y1; r2 = r1;
            s1 = s0; y1 = y0; r1 = r0;
            s0 = applied; y0 = gradChange; r0 = 1.0f / curvature;
            gamma = curvature / max(lsDot(gradChange, gradChange), 1e-20f);
            stored = min(stored + 1u, 6u);
        }
        grad = gradNext;
    }
    return energy;
}

/// Refine one pose with its SIMD group against typed Vina affinity maps (fast FK + packed pairs).
static inline void lsRefineFast(
    device DockPose            &pose,
    constant DockLigandAtom    *ligandAtoms,
    device const half          *affinityMaps,
    device const int32_t       *typeIndexLookup,
    constant GridParams        &gridParams,
    constant GAParams          &gaParams,
    constant RigidSegment      *segs,
    constant uint8_t           *atomSeg,
    constant uint8_t           *segAtoms,
    constant uint8_t           *segChildren,
    constant uint32_t          *packedIntraPairs,
    constant PharmacophoreConstraint *pharmaConstraints,
    constant PharmacophoreParams &pharmaParams,
    constant KinematicsMeta    &kinMeta,
    threadgroup float3         *tg_pos,
    threadgroup float3         *tg_force,
    threadgroup int8_t         *tg_type,
    threadgroup float3         *tg_worldPivot,
    threadgroup float3         *tg_worldAxis,
    uint                        atomCapacity,
    uint                        lane)
{
    uint nA = min(gaParams.numLigandAtoms, atomCapacity);
    uint nTor = min(gaParams.numTorsions, 32u);
    uint nPackedPairs = kinMeta.numPackedPairs;
    uint nDOF = 6u + nTor;
    float3 searchMin = gridParams.searchCenter - gridParams.searchHalfExtent;
    float3 searchMax = gridParams.searchCenter + gridParams.searchHalfExtent;
    float normFactor = vinaRotNormalization(float(nTor));

    for (uint a = lane; a < nA; a += 32u) {
        tg_type[a] = int8_t(ligandAtoms[a].vinaType);
    }
    simdgroup_barrier(mem_flags::mem_threadgroup);

    bool torsionInX = lane >= 6u && lane < nDOF;
    bool torsionInY = lane + 32u < nDOF;

    float3 translation = pose.translation;
    float4 rotation = pose.rotation;
    float2 torsions = float2(0.0f);
    if (torsionInX) torsions.x = pose.torsions[lane - 6u];
    if (torsionInY) torsions.y = pose.torsions[lane + 26u];

    LSEnergy energy = lsRefineFastCore(
        translation, rotation, torsions,
        ligandAtoms, affinityMaps, typeIndexLookup, gridParams, gaParams,
        segs, atomSeg, segAtoms, segChildren, packedIntraPairs,
        pharmaConstraints, pharmaParams, kinMeta.maxDepth, kinMeta.maxChildren,
        tg_pos, tg_force, tg_type, tg_worldPivot, tg_worldAxis,
        nA, nTor, nPackedPairs, searchMin, searchMax, normFactor,
        torsionInX, torsionInY, lane);

    if (lane == 0) {
        pose.translation = translation;
        pose.rotation = rotation;
        pose.energy = energy.total;
        pose.stericEnergy = energy.inter;
        pose.hydrophobicEnergy = 0.0f;
        pose.hbondEnergy = 0.0f;
        pose.torsionPenalty = (energy.inter + energy.intraDelta) * (normFactor - 1.0f);
        pose.clashPenalty = energy.boundary;
        pose.constraintPenalty = energy.constraint;
    }
    if (torsionInX) pose.torsions[lane - 6u] = torsions.x;
    if (torsionInY) pose.torsions[lane + 26u] = torsions.y;
}

/// Fused REMC epoch: runs `kinMeta.epochSteps` consecutive (mcPerturbReplica + lsRefineFastCore +
/// metropolisAcceptReplica) iterations for one walker per SIMD group. Keeps register pressure
/// minimal by reading `current[tgIdx]` from L1/L2 cache per step and updating `best[tgIdx]`
/// only on rare global improvements.
static inline void remcEpochRefine(
    device DockPose            *current,
    device DockPose            *best,
    constant DockLigandAtom    *ligandAtoms,
    device const half          *affinityMaps,
    device const int32_t       *typeIndexLookup,
    constant GridParams        &gridParams,
    constant GAParams          &gaParams,
    constant ReplicaParams     &repParams,
    constant RigidSegment      *segs,
    constant uint8_t           *atomSeg,
    constant uint8_t           *segAtoms,
    constant uint8_t           *segChildren,
    constant uint32_t          *packedIntraPairs,
    constant PharmacophoreConstraint *pharmaConstraints,
    constant PharmacophoreParams &pharmaParams,
    constant KinematicsMeta    &kinMeta,
    threadgroup float3         *tg_pos,
    threadgroup float3         *tg_force,
    threadgroup int8_t         *tg_type,
    threadgroup float3         *tg_worldPivot,
    threadgroup float3         *tg_worldAxis,
    uint                        atomCapacity,
    uint                        tgIdx,
    uint                        lane)
{
    uint nA = min(gaParams.numLigandAtoms, atomCapacity);
    uint nTor = min(gaParams.numTorsions, 32u);
    uint nPackedPairs = kinMeta.numPackedPairs;
    uint nDOF = 6u + nTor;
    float3 searchMin = gridParams.searchCenter - gridParams.searchHalfExtent;
    float3 searchMax = gridParams.searchCenter + gridParams.searchHalfExtent;
    float normFactor = vinaRotNormalization(float(nTor));
    float rotScale = 1.0f + wRotEntropy * float(nTor);

    for (uint a = lane; a < nA; a += 32u) {
        tg_type[a] = int8_t(ligandAtoms[a].vinaType);
    }
    simdgroup_barrier(mem_flags::mem_threadgroup);

    uint replicaIdx = tgIdx / repParams.populationPerReplica;
    float T = max(repParams.temperatures[min(replicaIdx, MAX_REPLICAS - 1u)], 1e-4f);
    float Tmin = repParams.temperatures[0];
    float tempScale = sqrt(max(T / max(Tmin, 0.01f), 1.0f));

    uint mutableEntities = 2u + nTor;
    float transStep = gaParams.translationStep * tempScale;
    float rotSpread = max(gaParams.rotationStep, gaParams.translationStep / max(gaParams.ligandRadius, 1.0f)) * tempScale;
    float resetProb = (tempScale > 1.5f)
        ? 1.0f
        : max(clamp(gaParams.torsionRandomResetProbability, 0.0f, 1.0f), 0.5f);

    bool torsionInX = lane >= 6u && lane < nDOF;
    bool torsionInY = lane + 32u < nDOF;

    device DockPose &curPose = current[tgIdx];
    device DockPose &bestPose = best[tgIdx];
    float bestEnergyVal = bestPose.energy;
    bool bestValid = isfinite(bestEnergyVal) && bestEnergyVal < 1e9f;

    uint epochSteps = kinMeta.epochSteps;
    for (uint e = 0; e < epochSteps; e++) {
        uint gen = gaParams.generation + e;
        uint pSeed = tgIdx * 314159u + gen * 271828u + gaParams.runSeed * 999983u + 42u;

        float3 candTrans = curPose.translation;
        float4 candRot = curPose.rotation;
        float2 candTors = float2(0.0f);
        if (torsionInX) candTors.x = curPose.torsions[lane - 6u];
        if (torsionInY) candTors.y = curPose.torsions[lane + 26u];
        float curEnergyVal = curPose.energy;

        uint which = uint(gpuRandom(pSeed, 0) * float(mutableEntities)) % mutableEntities;
        if (which == 0u) {
            float3 delta = transStep * randomInsideUnitSphere(pSeed, 10);
            candTrans = reflectIntoBox(candTrans + delta, searchMin, searchMax);
        } else if (which == 1u) {
            float3 rotVec = rotSpread * randomInsideUnitSphere(pSeed, 20);
            candRot = lsQuatIncrement(candRot, rotVec);
        } else {
            uint torsionIndex = which - 2u;
            if (torsionIndex < nTor) {
                bool isMyX = torsionInX && (lane - 6u == torsionIndex);
                bool isMyY = torsionInY && (lane + 26u == torsionIndex);
                if (isMyX || isMyY) {
                    float newAngle;
                    if (gpuRandom(pSeed, 29 + torsionIndex) < resetProb) {
                        newAngle = gpuRandom(pSeed, 30 + torsionIndex) * 2.0f * M_PI_F - M_PI_F;
                    } else {
                        float curA = isMyX ? candTors.x : candTors.y;
                        float perturbation = (gpuRandom(pSeed, 30 + torsionIndex) - 0.5f) * gaParams.torsionStep * tempScale;
                        newAngle = lsWrapAngle(curA + perturbation);
                    }
                    if (isMyX) candTors.x = newAngle;
                    else candTors.y = newAngle;
                }
            }
        }

        LSEnergy candEnergy = lsRefineFastCore(
            candTrans, candRot, candTors,
            ligandAtoms, affinityMaps, typeIndexLookup, gridParams, gaParams,
            segs, atomSeg, segAtoms, segChildren, packedIntraPairs,
            pharmaConstraints, pharmaParams, kinMeta.maxDepth, kinMeta.maxChildren,
            tg_pos, tg_force, tg_type, tg_worldPivot, tg_worldAxis,
            nA, nTor, nPackedPairs, searchMin, searchMax, normFactor,
            torsionInX, torsionInY, lane);

        bool candValid = isfinite(candEnergy.total) && candEnergy.total < 1e9f;
        bool curValid = isfinite(curEnergyVal) && curEnergyVal < 1e9f;
        bool accept = false;
        if (candValid) {
            if (!curValid || candEnergy.total < curEnergyVal) {
                accept = true;
            } else {
                float acceptance = exp((curEnergyVal - candEnergy.total) * rotScale / T);
                uint aSeed = tgIdx * 92837111u + gen * 689287499u + gaParams.runSeed * 1299827u + 17u;
                accept = gpuRandom(aSeed, 0) < min(acceptance, 1.0f);
            }
        }

        if (accept) {
            int nextGen = curPose.generation + 1;
            float torPen = (candEnergy.inter + candEnergy.intraDelta) * (normFactor - 1.0f);
            if (lane == 0) {
                curPose.translation = candTrans;
                curPose.rotation = candRot;
                curPose.generation = nextGen;
                curPose.energy = candEnergy.total;
                curPose.stericEnergy = candEnergy.inter;
                curPose.hydrophobicEnergy = 0.0f;
                curPose.hbondEnergy = 0.0f;
                curPose.torsionPenalty = torPen;
                curPose.clashPenalty = candEnergy.boundary;
                curPose.constraintPenalty = candEnergy.constraint;
            }
            if (torsionInX) curPose.torsions[lane - 6u] = candTors.x;
            if (torsionInY) curPose.torsions[lane + 26u] = candTors.y;

            // The next step reads fields written by lane zero from every
            // lane. Publish those writes before advancing the whole group.
            simdgroup_barrier(mem_flags::mem_device);
            if (!bestValid || candEnergy.total < bestEnergyVal) {
                bestEnergyVal = candEnergy.total;
                bestValid = true;
                if (lane == 0) {
                    bestPose.translation = candTrans;
                    bestPose.rotation = candRot;
                    bestPose.generation = nextGen;
                    bestPose.energy = candEnergy.total;
                    bestPose.stericEnergy = candEnergy.inter;
                    bestPose.hydrophobicEnergy = 0.0f;
                    bestPose.hbondEnergy = 0.0f;
                    bestPose.torsionPenalty = torPen;
                    bestPose.clashPenalty = candEnergy.boundary;
                    bestPose.constraintPenalty = candEnergy.constraint;
                }
                if (torsionInX) bestPose.torsions[lane - 6u] = candTors.x;
                if (torsionInY) bestPose.torsions[lane + 26u] = candTors.y;
            }
        }
    }
}

/// Refine one pose with its SIMD group against explicit pocket-culled protein atoms.
/// Used for final continuous refinement of cluster representatives before explicit rescoring.
kernel void localSearchExplicitSIMD(
    device DockPose            *poses         [[buffer(0)]],
    constant DockLigandAtom    *ligandAtoms   [[buffer(1)]],
    constant GridProteinAtom   *proteinAtoms  [[buffer(2)]],
    constant GridParams        &gridParams    [[buffer(3)]],
    constant GAParams          &gaParams      [[buffer(4)]],
    constant TorsionEdge       *torsionEdges  [[buffer(5)]],
    constant int32_t           *movingIndices [[buffer(6)]],
    constant uint32_t          *intraPairs    [[buffer(7)]],
    constant PharmacophoreConstraint *pharmaConstraints [[buffer(15)]],
    constant PharmacophoreParams &pharmaParams [[buffer(16)]],
    uint                        tgIdx         [[threadgroup_position_in_grid]],
    uint                        lane          [[thread_index_in_threadgroup]])
{
    if (tgIdx >= gaParams.populationSize) return;
    threadgroup float3 tg_pos[128];
    threadgroup atomic_int tg_forceBuf[128 * 3];
    threadgroup float3 tg_pPos[32];
    threadgroup int tg_pType[32];

    device DockPose &pose = poses[tgIdx];
    uint nA = min(gaParams.numLigandAtoms, 128u);
    uint nTor = min(gaParams.numTorsions, 32u);
    uint nPairs = gaParams.numIntraPairs;
    uint nProt = gridParams.numProteinAtoms;
    uint nDOF = 6u + nTor;
    float3 searchMin = gridParams.searchCenter - gridParams.searchHalfExtent;
    float3 searchMax = gridParams.searchCenter + gridParams.searchHalfExtent;
    float normFactor = vinaRotNormalization(float(nTor));

    bool torsionInX = lane >= 6u && lane < nDOF;
    bool torsionInY = lane + 32u < nDOF;

    float3 translation = pose.translation;
    float4 rotation = pose.rotation;
    float2 torsions = float2(0.0f);
    if (torsionInX) torsions.x = pose.torsions[lane - 6u];
    if (torsionInY) torsions.y = pose.torsions[lane + 26u];

    lsBuildPositions(tg_pos, translation, rotation, torsions,
                     ligandAtoms, nA, nTor, torsionEdges, movingIndices, lane);
    LSEnergy energy = lsEnergyExplicit(tg_pos, tg_forceBuf, tg_pPos, tg_pType, ligandAtoms, nA,
                                       proteinAtoms, nProt, intraPairs, nPairs, gridParams,
                                       gaParams.referenceIntraEnergy, normFactor,
                                       pharmaConstraints, pharmaParams, true, lane);
    float2 grad = lsProjectGradient(tg_pos, tg_forceBuf, translation, nA, nTor,
                                    torsionEdges, movingIndices, lane);

    float2 sHist[kLSHistory];
    float2 yHist[kLSHistory];
    float rho[kLSHistory];
    float coef[kLSHistory];
    float gamma = 1.0f;
    uint stored = 0u;
    uint head = 0u;

    int maxSteps = max(int(gaParams.localSearchSteps), 1);
    for (int step = 0; step < maxSteps; step++) {
        if (lsDot(grad, grad) < 1e-7f) break;
        float2 dir = grad;
        uint count = min(stored, kLSHistory);
        for (uint k = 0; k < count; k++) {
            uint slot = (head + kLSHistory - 1u - k) % kLSHistory;
            float a = rho[slot] * lsDot(sHist[slot], dir);
            coef[slot] = a;
            dir -= a * yHist[slot];
        }
        if (count > 0u) dir *= gamma;
        for (uint k = count; k > 0u; k--) {
            uint slot = (head + kLSHistory - k) % kLSHistory;
            float adjust = coef[slot] - rho[slot] * lsDot(yHist[slot], dir);
            dir += adjust * sHist[slot];
        }
        dir = lsProjectBoxDir(-dir, translation, searchMin, searchMax, lane);

        float slope = lsDot(grad, dir);
        if (slope >= 0.0f) {
            dir = lsProjectBoxDir(-grad, translation, searchMin, searchMax, lane);
            slope = lsDot(grad, dir);
            stored = 0u;
            head = 0u;
            gamma = 1.0f;
        }
        if (slope > -1e-9f) break;

        float prevTotal = energy.total;
        float3 trialTranslation = translation;
        float4 trialRotation = rotation;
        float2 trialTorsions = torsions;
        float alpha = 1.0f;
        bool accepted = false;
        bool forcesCurrent = false;
        bool isLastStep = (step + 1 >= maxSteps);

        for (uint attemptMode = 0; attemptMode < 2u; attemptMode++) {
            float3 dirTranslation = float3(lsComponent(dir, 0u), lsComponent(dir, 1u), lsComponent(dir, 2u));
            float3 dirRotation = float3(lsComponent(dir, 3u), lsComponent(dir, 4u), lsComponent(dir, 5u));
            float laneTorsionMax = 0.0f;
            if (torsionInX) laneTorsionMax = abs(dir.x);
            if (torsionInY) laneTorsionMax = max(laneTorsionMax, abs(dir.y));
            float transNorm = length(dirTranslation);
            float rotNorm = length(dirRotation);
            float torsionMax = simd_max(laneTorsionMax);
            alpha = 1.0f;
            if (transNorm > 1e-12f) alpha = min(alpha, kLSTrustTrans / transNorm);
            if (rotNorm > 1e-12f) alpha = min(alpha, kLSTrustAngle / rotNorm);
            if (torsionMax > 1e-12f) alpha = min(alpha, kLSTrustAngle / torsionMax);

            for (uint attempt = 0; attempt < kLSMaxLineTry; attempt++) {
                trialTranslation = clamp(translation + alpha * dirTranslation, searchMin, searchMax);
                trialRotation = lsQuatIncrement(rotation, alpha * dirRotation);
                if (torsionInX) trialTorsions.x = lsWrapAngle(torsions.x + alpha * dir.x);
                if (torsionInY) trialTorsions.y = lsWrapAngle(torsions.y + alpha * dir.y);

                lsBuildPositions(tg_pos, trialTranslation, trialRotation, trialTorsions,
                                 ligandAtoms, nA, nTor, torsionEdges, movingIndices, lane);
                forcesCurrent = (!isLastStep && attempt == 0u && stored > 0u);
                LSEnergy trialEnergy = lsEnergyExplicit(tg_pos, tg_forceBuf, tg_pPos, tg_pType, ligandAtoms, nA,
                                                        proteinAtoms, nProt, intraPairs, nPairs, gridParams,
                                                        gaParams.referenceIntraEnergy, normFactor,
                                                        pharmaConstraints, pharmaParams, forcesCurrent, lane);
                if (trialEnergy.total <= prevTotal + kLSArmijoC1 * alpha * slope) {
                    energy = trialEnergy;
                    accepted = true;
                    break;
                }
                alpha *= 0.5f;
            }
            if (accepted || stored == 0u) break;
            stored = 0u;
            head = 0u;
            gamma = 1.0f;
            dir = lsProjectBoxDir(-grad, translation, searchMin, searchMax, lane);
            slope = lsDot(grad, dir);
            if (slope > -1e-9f) break;
        }
        if (!accepted) break;

        float2 applied = float2(0.0f);
        if (lane < 3u) applied.x = trialTranslation[lane] - translation[lane];
        else if (lane < 6u) applied.x = alpha * dir.x;
        else if (torsionInX) applied.x = lsWrapAngle(trialTorsions.x - torsions.x);
        if (torsionInY) applied.y = lsWrapAngle(trialTorsions.y - torsions.y);
        translation = trialTranslation;
        rotation = trialRotation;
        torsions = trialTorsions;

        if (isLastStep || (step >= 3 && (prevTotal - energy.total) < 1e-4f)) break;

        if (!forcesCurrent) {
            lsEnergyExplicit(tg_pos, tg_forceBuf, tg_pPos, tg_pType, ligandAtoms, nA,
                             proteinAtoms, nProt, intraPairs, nPairs, gridParams,
                             gaParams.referenceIntraEnergy, normFactor,
                             pharmaConstraints, pharmaParams, true, lane);
        }
        float2 gradNext = lsProjectGradient(tg_pos, tg_forceBuf, translation, nA, nTor,
                                            torsionEdges, movingIndices, lane);
        float2 gradChange = gradNext - grad;
        float curvature = lsDot(applied, gradChange);
        if (curvature > 1e-10f) {
            sHist[head] = applied;
            yHist[head] = gradChange;
            rho[head] = 1.0f / curvature;
            gamma = curvature / max(lsDot(gradChange, gradChange), 1e-20f);
            head = (head + 1u) % kLSHistory;
            stored = min(stored + 1u, kLSHistory);
        }
        grad = gradNext;
    }

    if (lane == 0) {
        pose.translation = translation;
        pose.rotation = rotation;
        pose.energy = energy.total;
        pose.stericEnergy = energy.inter;
        pose.hydrophobicEnergy = 0.0f;
        pose.hbondEnergy = 0.0f;
        pose.torsionPenalty = (energy.inter + energy.intraDelta) * (normFactor - 1.0f);
        pose.clashPenalty = energy.boundary;
        pose.constraintPenalty = energy.constraint;
    }
    if (torsionInX) pose.torsions[lane - 6u] = torsions.x;
    if (torsionInY) pose.torsions[lane + 26u] = torsions.y;
}

/// One kernel per atom capacity, so a ligand reserves no more threadgroup memory than its
/// size class needs. Each refines one pose per SIMD group: dispatch `populationSize`
/// threadgroups of 32 threads. `DockingEngine` picks the smallest variant that fits.
#define LS_SIMD_KERNEL(NAME, ATOM_CAPACITY)                                         \
kernel void NAME(                                                                   \
    device DockPose            *poses         [[buffer(0)]],                        \
    constant DockLigandAtom    *ligandAtoms   [[buffer(1)]],                        \
    device const half          *affinityMaps  [[buffer(2)]],                        \
    device const int32_t       *typeIndexLookup [[buffer(3)]],                      \
    constant GridParams        &gridParams    [[buffer(4)]],                        \
    constant GAParams          &gaParams      [[buffer(5)]],                        \
    constant RigidSegment      *segs          [[buffer(9)]],                        \
    constant uint8_t           *atomSeg       [[buffer(10)]],                       \
    constant uint8_t           *segAtoms      [[buffer(11)]],                       \
    constant uint8_t           *segChildren   [[buffer(12)]],                       \
    constant uint32_t          *packedIntraPairs [[buffer(13)]],                    \
    constant PharmacophoreConstraint *pharmaConstraints [[buffer(15)]],             \
    constant PharmacophoreParams &pharmaParams [[buffer(16)]],                      \
    constant KinematicsMeta    &kinMeta       [[buffer(17)]],                       \
    uint                        tgIdx         [[threadgroup_position_in_grid]],     \
    uint                        lane          [[thread_index_in_threadgroup]])      \
{                                                                                   \
    if (tgIdx >= gaParams.populationSize) return;                                   \
    threadgroup float3 tg_pos[ATOM_CAPACITY];                                       \
    threadgroup float3 tg_force[ATOM_CAPACITY];                                     \
    threadgroup int8_t tg_type[ATOM_CAPACITY];                                      \
    threadgroup float3 tg_worldPivot[32];                                           \
    threadgroup float3 tg_worldAxis[32];                                            \
    lsRefineFast(poses[tgIdx], ligandAtoms, affinityMaps, typeIndexLookup,          \
                 gridParams, gaParams, segs, atomSeg, segAtoms, segChildren,        \
                 packedIntraPairs, pharmaConstraints, pharmaParams,                 \
                 kinMeta, tg_pos, tg_force, tg_type, tg_worldPivot, tg_worldAxis,   \
                 ATOM_CAPACITY, lane);                                              \
}

LS_SIMD_KERNEL(localSearchAnalyticalSIMD32, 32)
LS_SIMD_KERNEL(localSearchAnalyticalSIMD48, 48)
LS_SIMD_KERNEL(localSearchAnalyticalSIMD64, 64)
LS_SIMD_KERNEL(localSearchAnalyticalSIMD128, 128)

/// Fused REMC epoch kernels by ascending atom capacity (32 threads per walker).
#define REMC_EPOCH_SIMD_KERNEL(NAME, ATOM_CAPACITY)                                 \
kernel void NAME(                                                                   \
    device DockPose            *current       [[buffer(0)]],                        \
    device DockPose            *best          [[buffer(1)]],                        \
    constant DockLigandAtom    *ligandAtoms   [[buffer(2)]],                        \
    device const half          *affinityMaps  [[buffer(3)]],                        \
    device const int32_t       *typeIndexLookup [[buffer(4)]],                      \
    constant GridParams        &gridParams    [[buffer(5)]],                        \
    constant GAParams          &gaParams      [[buffer(6)]],                        \
    constant ReplicaParams     &repParams     [[buffer(7)]],                        \
    constant RigidSegment      *segs          [[buffer(9)]],                        \
    constant uint8_t           *atomSeg       [[buffer(10)]],                       \
    constant uint8_t           *segAtoms      [[buffer(11)]],                       \
    constant uint8_t           *segChildren   [[buffer(12)]],                       \
    constant uint32_t          *packedIntraPairs [[buffer(13)]],                    \
    constant PharmacophoreConstraint *pharmaConstraints [[buffer(15)]],             \
    constant PharmacophoreParams &pharmaParams [[buffer(16)]],                      \
    constant KinematicsMeta    &kinMeta       [[buffer(17)]],                       \
    uint                        tgIdx         [[threadgroup_position_in_grid]],     \
    uint                        lane          [[thread_index_in_threadgroup]])      \
{                                                                                   \
    if (tgIdx >= repParams.totalPoses) return;                                      \
    threadgroup float3 tg_pos[ATOM_CAPACITY];                                       \
    threadgroup float3 tg_force[ATOM_CAPACITY];                                     \
    threadgroup int8_t tg_type[ATOM_CAPACITY];                                      \
    threadgroup float3 tg_worldPivot[32];                                           \
    threadgroup float3 tg_worldAxis[32];                                            \
    remcEpochRefine(current, best, ligandAtoms, affinityMaps, typeIndexLookup,      \
                    gridParams, gaParams, repParams, segs, atomSeg, segAtoms,       \
                    segChildren, packedIntraPairs,                                  \
                    pharmaConstraints, pharmaParams, kinMeta,                       \
                    tg_pos, tg_force, tg_type, tg_worldPivot, tg_worldAxis,         \
                    ATOM_CAPACITY, tgIdx, lane);                                    \
}

REMC_EPOCH_SIMD_KERNEL(remcEpochSIMD32, 32)
REMC_EPOCH_SIMD_KERNEL(remcEpochSIMD48, 48)
REMC_EPOCH_SIMD_KERNEL(remcEpochSIMD64, 64)
REMC_EPOCH_SIMD_KERNEL(remcEpochSIMD128, 128)
