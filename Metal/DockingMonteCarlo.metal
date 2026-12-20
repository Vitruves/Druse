// SPDX-FileCopyrightText: 2026 Johan H.G. Natter
// SPDX-License-Identifier: Apache-2.0

#include "DockingCommon.h"

kernel void mcPerturb(
    device DockPose            *perturbed   [[buffer(0)]],
    device const DockPose      *current     [[buffer(1)]],
    constant GAParams          &gaParams    [[buffer(2)]],
    constant GridParams        &gridParams  [[buffer(3)]],
    uint                        tid         [[thread_position_in_grid]])
{
    if (tid >= gaParams.populationSize) return;

    uint seed = tid * 314159u + gaParams.generation * 271828u + gaParams.runSeed * 999983u + 42u;
    device const DockPose &src = current[tid];
    device DockPose &dst = perturbed[tid];

    float3 gMin = gridParams.searchCenter - gridParams.searchHalfExtent;
    float3 gMax = gridParams.searchCenter + gridParams.searchHalfExtent;

    dst = src;

    uint mutableEntities = 2u + gaParams.numTorsions;
    uint which = mutableEntities > 0u
        ? uint(gpuRandom(seed, 0) * float(mutableEntities)) % mutableEntities
        : 0u;

    if (which == 0u) {
        float3 delta = gaParams.translationStep * randomInsideUnitSphere(seed, 10);
        dst.translation = reflectIntoBox(src.translation + delta, gMin, gMax);
    } else if (which == 1u) {
        float radius = max(gaParams.ligandRadius, 1.0f);
        float rotSpread = max(gaParams.rotationStep, gaParams.translationStep / radius);
        float3 rotVec = rotSpread * randomInsideUnitSphere(seed, 20);
        float angle = length(rotVec);
        if (angle > 1e-6f) {
            float3 axis = rotVec / angle;
            float halfA = angle * 0.5f;
            float4 dq = float4(axis * sin(halfA), cos(halfA));
            float4 sq = src.rotation;
            dst.rotation = normalize(float4(
                dq.w*sq.x + dq.x*sq.w + dq.y*sq.z - dq.z*sq.y,
                dq.w*sq.y - dq.x*sq.z + dq.y*sq.w + dq.z*sq.x,
                dq.w*sq.z + dq.x*sq.y - dq.y*sq.x + dq.z*sq.w,
                dq.w*sq.w - dq.x*sq.x - dq.y*sq.y - dq.z*sq.z
            ));
        }
    } else {
        uint torsionIndex = which - 2u;
        if (torsionIndex < gaParams.numTorsions) {
            // Allow at least 50% full [-pi, pi] Vina-style torsion resets so walkers can
            // cross rotamer barriers and relax via L-BFGS.
            float resetProbability = max(clamp(gaParams.torsionRandomResetProbability, 0.0f, 1.0f), 0.5f);
            if (gpuRandom(seed, 29 + torsionIndex) < resetProbability) {
                dst.torsions[torsionIndex] = gpuRandom(seed, 30 + torsionIndex) * 2.0f * M_PI_F - M_PI_F;
            } else {
                float perturbationScale = max(gaParams.torsionPerturbationScale, 0.0f);
                float perturbation = (gpuRandom(seed, 30 + torsionIndex) - 0.5f) * gaParams.torsionStep * perturbationScale;
                float newVal = src.torsions[torsionIndex] + perturbation;
                dst.torsions[torsionIndex] = newVal - 2.0f * M_PI_F * floor((newVal + M_PI_F) / (2.0f * M_PI_F));
            }
        }
    }

    dst.numTorsions = src.numTorsions;
    dst.generation = src.generation + 1;
    dst.energy = 1e10f;
    dst.stericEnergy = 0.0f;
    dst.hydrophobicEnergy = 0.0f;
    dst.hbondEnergy = 0.0f;
    dst.torsionPenalty = 0.0f;
    dst.clashPenalty = 0.0f;
    dst.drusinaCorrection = 0.0f;
    dst.constraintPenalty = 0.0f;
}

kernel void metropolisAccept(
    device DockPose            *current     [[buffer(0)]],
    device const DockPose      *candidate   [[buffer(1)]],
    device DockPose            *best        [[buffer(2)]],
    constant GAParams          *runs        [[buffer(3)]],
    uint2                       gid         [[thread_position_in_grid]])
{
    // Each row owns an independent population. Keep ranks and random streams local to it.
    constant GAParams &gaParams = runs[gid.y];
    uint tid = gid.x;
    current += gid.y * gaParams.populationSize;
    candidate += gid.y * gaParams.populationSize;
    best += gid.y * gaParams.populationSize;
    if (tid >= gaParams.populationSize) return;

    device DockPose &cur = current[tid];
    device DockPose &bestPose = best[tid];
    DockPose cand = candidate[tid];

    bool candValid = isfinite(cand.energy) && cand.energy < 1e9f;
    bool curValid = isfinite(cur.energy) && cur.energy < 1e9f;
    bool accept = false;

    if (candValid) {
        if (!curValid || cand.energy < cur.energy) {
            accept = true;
        } else {
            float temperature = max(gaParams.mcTemperature, 1e-4f);
            // Undo N_rot normalization before Metropolis Boltzmann test so rotatable-bond
            // count does not artificially inflate the effective sampling temperature.
            float rotScale = 1.0f + wRotEntropy * float(min(gaParams.numTorsions, 32u));
            float acceptance = exp((cur.energy - cand.energy) * rotScale / temperature);
            uint seed = tid * 92837111u + gaParams.generation * 689287499u + gaParams.runSeed * 1299827u + 17u;
            accept = gpuRandom(seed, 0) < min(acceptance, 1.0f);
        }
    }

    if (accept) {
        cur = cand;
    }

    bool bestValid = isfinite(bestPose.energy) && bestPose.energy < 1e9f;
    bool nowValid = isfinite(cur.energy) && cur.energy < 1e9f;
    if (nowValid && (!bestValid || cur.energy < bestPose.energy)) {
        bestPose = cur;
    }
}

// MARK: - Batched GA Kernels for Virtual Screening

kernel void scorePosesBatched(
    device DockPose              *poses          [[buffer(0)]],
    constant DockLigandAtom      *allAtoms       [[buffer(1)]],
    device const half            *affinityMaps   [[buffer(2)]],
    device const int32_t         *typeIndexLookup [[buffer(3)]],
    constant GridParams          &gridParams     [[buffer(4)]],
    constant BatchedGAParams     &batchParams    [[buffer(5)]],
    constant TorsionEdge         *allTorsionEdges [[buffer(6)]],
    constant int32_t             *allMovingIndices [[buffer(7)]],
    constant uint32_t            *allIntraPairs   [[buffer(8)]],
    constant BatchedGALigandInfo *ligandInfo      [[buffer(9)]],
    uint                          tid             [[thread_position_in_grid]])
{
    if (tid >= batchParams.totalPoses) return;
    uint ligIdx = tid / batchParams.populationSizePerLigand;
    if (ligIdx >= batchParams.numLigands) return;

    BatchedGALigandInfo info = ligandInfo[ligIdx];
    constant DockLigandAtom *myAtoms = allAtoms + info.atomStart;
    constant TorsionEdge *myEdges = allTorsionEdges + info.torsionEdgeStart;
    constant int32_t *myMoving = allMovingIndices + info.movingIndicesStart;
    constant uint32_t *myPairs = allIntraPairs + info.pairListStart;

    device DockPose &pose = poses[tid];
    uint nA = min(info.atomCount, 128u);
    uint nTor = min(info.torsionEdgeCount, 32u);

    float3 positions[128];
    float3x3 rotMat = quatToMat3(pose.rotation);
    float3 trans = pose.translation;
    for (uint a = 0; a < nA; a++)
        positions[a] = rotMat * myAtoms[a].position + trans;
    applyTorsions(positions, nA, pose, myEdges, myMoving, nTor);

    float3 boxMin = searchBoxMin(gridParams);
    float3 boxMax = searchBoxMax(gridParams);
    float totalE = 0.0f, penalty = 0.0f;

    for (uint a = 0; a < nA; a++) {
        penalty += outOfBoxPenalty(positions[a], boxMin, boxMax);
        if (!insideGrid(positions[a], gridParams)) continue;
        totalE += sampleTypedAffinityMap(affinityMaps, typeIndexLookup, myAtoms[a].vinaType, positions[a], gridParams);
    }

    float intra = intramolecularLigandEnergy(positions, myAtoms, nA, myPairs, info.numPairs) - info.referenceIntraEnergy;
    float norm = vinaRotNormalization(float(nTor));
    pose.stericEnergy = totalE;
    pose.clashPenalty = wPenalty * penalty + intra;
    pose.energy = (totalE + intra) * norm + wPenalty * penalty;
}

/// Batched MC perturbation for virtual screening.
kernel void mcPerturbBatched(
    device DockPose              *perturbed     [[buffer(0)]],
    device const DockPose        *current       [[buffer(1)]],
    constant BatchedGAParams     &batchParams   [[buffer(2)]],
    constant GridParams          &gridParams    [[buffer(3)]],
    constant BatchedGALigandInfo *ligandInfo    [[buffer(4)]],
    uint                          tid           [[thread_position_in_grid]])
{
    if (tid >= batchParams.totalPoses) return;
    uint ligIdx = tid / batchParams.populationSizePerLigand;
    if (ligIdx >= batchParams.numLigands) return;

    BatchedGALigandInfo info = ligandInfo[ligIdx];
    uint nTor = min(info.torsionEdgeCount, 32u);

    uint seed = tid * 314159u + batchParams.generation * 271828u + 42u;
    device const DockPose &src = current[tid];
    device DockPose &dst = perturbed[tid];
    float3 gMin = gridParams.searchCenter - gridParams.searchHalfExtent;
    float3 gMax = gridParams.searchCenter + gridParams.searchHalfExtent;

    dst = src;
    uint which = (2u + nTor) > 0u ? uint(gpuRandom(seed, 0) * float(2u + nTor)) % (2u + nTor) : 0u;

    if (which == 0u) {
        dst.translation = reflectIntoBox(src.translation + batchParams.translationStep * randomInsideUnitSphere(seed, 10), gMin, gMax);
    } else if (which == 1u) {
        float radius = max(info.ligandRadius, 1.0f);
        float3 rv = max(batchParams.rotationStep, batchParams.translationStep / radius) * randomInsideUnitSphere(seed, 20);
        float a = length(rv);
        if (a > 1e-6f) {
            float3 ax = rv / a; float ha = a * 0.5f;
            float4 dq = float4(ax * sin(ha), cos(ha)); float4 sq = src.rotation;
            dst.rotation = normalize(float4(
                dq.w*sq.x+dq.x*sq.w+dq.y*sq.z-dq.z*sq.y, dq.w*sq.y-dq.x*sq.z+dq.y*sq.w+dq.z*sq.x,
                dq.w*sq.z+dq.x*sq.y-dq.y*sq.x+dq.z*sq.w, dq.w*sq.w-dq.x*sq.x-dq.y*sq.y-dq.z*sq.z));
        }
    } else if (which - 2u < nTor) {
        dst.torsions[which - 2u] = gpuRandom(seed, 30 + which - 2u) * 2.0f * M_PI_F - M_PI_F;
    }
    dst.numTorsions = int(nTor);
    dst.generation = src.generation + 1;
    dst.energy = 1e10f;
    dst.stericEnergy = 0.0f;
    dst.hydrophobicEnergy = 0.0f;
    dst.hbondEnergy = 0.0f;
    dst.torsionPenalty = 0.0f;
    dst.clashPenalty = 0.0f;
    dst.drusinaCorrection = 0.0f;
    dst.constraintPenalty = 0.0f;
}

/// Batched Metropolis acceptance for virtual screening.
kernel void metropolisAcceptBatched(
    device DockPose              *current       [[buffer(0)]],
    device const DockPose        *candidate     [[buffer(1)]],
    device DockPose              *best          [[buffer(2)]],
    constant BatchedGAParams     &batchParams   [[buffer(3)]],
    uint                          tid           [[thread_position_in_grid]])
{
    if (tid >= batchParams.totalPoses) return;
    device DockPose &cur = current[tid];
    device DockPose &bp = best[tid];
    DockPose cand = candidate[tid];
    bool cv = isfinite(cand.energy) && cand.energy < 1e9f;
    bool accept = false;
    if (cv) {
        if (!isfinite(cur.energy) || cur.energy >= 1e9f || cand.energy < cur.energy) {
            accept = true;
        } else {
            float T = max(batchParams.mcTemperature, 0.01f);
            float rotScale = 1.0f + wRotEntropy * float(clamp(cand.numTorsions, 0, 32));
            uint seed = tid * 1103515245u + batchParams.generation * 12345u;
            accept = gpuRandom(seed, 0) < exp((cur.energy - cand.energy) * rotScale / T);
        }
    }
    if (accept) { cur = cand; if (cand.energy < bp.energy || !isfinite(bp.energy)) bp = cand; }
}

// MARK: - Parallel Tempering

kernel void mcPerturbReplica(
    device DockPose            *perturbed   [[buffer(0)]],
    device const DockPose      *current     [[buffer(1)]],
    constant GAParams          &gaParams    [[buffer(2)]],
    constant GridParams        &gridParams  [[buffer(3)]],
    constant ReplicaParams     &repParams   [[buffer(4)]],
    uint                        tid         [[thread_position_in_grid]])
{
    if (tid >= repParams.totalPoses) return;

    uint replicaIdx = tid / repParams.populationPerReplica;
    float T = repParams.temperatures[min(replicaIdx, MAX_REPLICAS - 1u)];
    float Tmin = repParams.temperatures[0];
    float tempScale = sqrt(max(T / max(Tmin, 0.01f), 1.0f));

    uint seed = tid * 314159u + gaParams.generation * 271828u + gaParams.runSeed * 999983u + 42u;
    device const DockPose &src = current[tid];
    device DockPose &dst = perturbed[tid];

    float3 gMin = gridParams.searchCenter - gridParams.searchHalfExtent;
    float3 gMax = gridParams.searchCenter + gridParams.searchHalfExtent;

    dst = src;

    uint mutableEntities = 2u + gaParams.numTorsions;
    uint which = mutableEntities > 0u
        ? uint(gpuRandom(seed, 0) * float(mutableEntities)) % mutableEntities
        : 0u;

    if (which == 0u) {
        // Translation perturbation — scaled by temperature, reflected into box
        float step = gaParams.translationStep * tempScale;
        float3 delta = step * randomInsideUnitSphere(seed, 10);
        dst.translation = reflectIntoBox(src.translation + delta, gMin, gMax);
    } else if (which == 1u) {
        // Rotation perturbation — scaled by temperature
        float radius = max(gaParams.ligandRadius, 1.0f);
        float rotSpread = max(gaParams.rotationStep, gaParams.translationStep / radius) * tempScale;
        float3 rotVec = rotSpread * randomInsideUnitSphere(seed, 20);
        float angle = length(rotVec);
        if (angle > 1e-6f) {
            float3 axis = rotVec / angle;
            float halfA = angle * 0.5f;
            float4 dq = float4(axis * sin(halfA), cos(halfA));
            float4 sq = src.rotation;
            dst.rotation = normalize(float4(
                dq.w*sq.x + dq.x*sq.w + dq.y*sq.z - dq.z*sq.y,
                dq.w*sq.y - dq.x*sq.z + dq.y*sq.w + dq.z*sq.x,
                dq.w*sq.z + dq.x*sq.y - dq.y*sq.x + dq.z*sq.w,
                dq.w*sq.w - dq.x*sq.x - dq.y*sq.y - dq.z*sq.z
            ));
        }
    } else {
        // Torsion perturbation — Vina-style full [-pi, pi] resets (100% at high T, 50% at low T)
        // mixed with local jumps so cold walkers can cross rotamer barriers and relax via L-BFGS.
        uint torsionIndex = which - 2u;
        if (torsionIndex < gaParams.numTorsions) {
            float resetProb = (tempScale > 1.5f)
                ? 1.0f
                : max(clamp(gaParams.torsionRandomResetProbability, 0.0f, 1.0f), 0.5f);
            if (gpuRandom(seed, 29 + torsionIndex) < resetProb) {
                dst.torsions[torsionIndex] = gpuRandom(seed, 30 + torsionIndex) * 2.0f * M_PI_F - M_PI_F;
            } else {
                float perturbation = (gpuRandom(seed, 30 + torsionIndex) - 0.5f) * gaParams.torsionStep * tempScale;
                float newVal = src.torsions[torsionIndex] + perturbation;
                newVal = newVal - 2.0f * M_PI_F * floor((newVal + M_PI_F) / (2.0f * M_PI_F));
                dst.torsions[torsionIndex] = newVal;
            }
        }
    }

    dst.numTorsions = src.numTorsions;
    dst.generation = src.generation + 1;
    dst.energy = 1e10f;
    dst.stericEnergy = 0.0f;
    dst.hydrophobicEnergy = 0.0f;
    dst.hbondEnergy = 0.0f;
    dst.torsionPenalty = 0.0f;
    dst.clashPenalty = 0.0f;
    dst.drusinaCorrection = 0.0f;
    dst.constraintPenalty = 0.0f;
}

/// Temperature-aware Metropolis acceptance for replica exchange.
/// Acceptance probability uses the replica's own temperature.
kernel void metropolisAcceptReplica(
    device DockPose            *current     [[buffer(0)]],
    device const DockPose      *candidate   [[buffer(1)]],
    device DockPose            *best        [[buffer(2)]],
    constant GAParams          &gaParams    [[buffer(3)]],
    constant ReplicaParams     &repParams   [[buffer(4)]],
    uint                        tid         [[thread_position_in_grid]])
{
    if (tid >= repParams.totalPoses) return;

    uint replicaIdx = tid / repParams.populationPerReplica;
    float T = max(repParams.temperatures[min(replicaIdx, MAX_REPLICAS - 1u)], 1e-4f);

    device DockPose &cur = current[tid];
    device DockPose &bestPose = best[tid];
    DockPose cand = candidate[tid];

    bool candValid = isfinite(cand.energy) && cand.energy < 1e9f;
    bool curValid = isfinite(cur.energy) && cur.energy < 1e9f;
    bool accept = false;

    if (candValid) {
        if (!curValid || cand.energy < cur.energy) {
            accept = true;
        } else {
            // Undo N_rot normalization before Boltzmann test so N_rot doesn't inflate T.
            float rotScale = 1.0f + wRotEntropy * float(min(gaParams.numTorsions, 32u));
            float acceptance = exp((cur.energy - cand.energy) * rotScale / T);
            uint seed = tid * 92837111u + gaParams.generation * 689287499u + gaParams.runSeed * 1299827u + 17u;
            accept = gpuRandom(seed, 0) < min(acceptance, 1.0f);
        }
    }

    if (accept) {
        cur = cand;
    }

    bool bestValid = isfinite(bestPose.energy) && bestPose.energy < 1e9f;
    bool nowValid = isfinite(cur.energy) && cur.energy < 1e9f;
    if (nowValid && (!bestValid || cur.energy < bestPose.energy)) {
        bestPose = cur;
    }
}

/// Replica exchange swap kernel.
/// Each thread exchanges one pair of walkers on adjacent temperatures.
kernel void replicaSwap(
    device DockPose            *population  [[buffer(0)]],
    device DockPose            *best        [[buffer(1)]],
    constant ReplicaParams     &repParams   [[buffer(2)]],
    constant GAParams          &gaParams    [[buffer(3)]],
    uint                        tid         [[thread_position_in_grid]])
{
    uint numReplicas = min(repParams.numReplicas, MAX_REPLICAS);
    uint walkers = repParams.populationPerReplica;
    if (numReplicas < 2u || walkers == 0u) return;
    uint round = gaParams.generation / max(repParams.swapInterval, 1u);
    uint parity = numReplicas == 2u ? 0u : (round & 1u);
    uint replicaI = 2u * (tid / walkers) + parity;
    uint replicaJ = replicaI + 1u;
    if (replicaJ >= numReplicas) return;
    uint cold = replicaI * walkers + tid % walkers;
    uint hot = cold + walkers;
    float coldEnergy = population[cold].energy;
    float hotEnergy = population[hot].energy;
    if (!isfinite(coldEnergy) || !isfinite(hotEnergy) || coldEnergy >= 1e9f || hotEnergy >= 1e9f) return;

    float Ti = max(repParams.temperatures[replicaI], 1e-4f);
    float Tj = max(repParams.temperatures[replicaJ], 1e-4f);
    float betaI = 1.0f / Ti;
    float betaJ = 1.0f / Tj;

    // Metropolis swap criterion on unnormalized energy: P = min(1, exp((βi - βj)(Ei - Ej) * rotScale))
    float rotScale = 1.0f + wRotEntropy * float(min(gaParams.numTorsions, 32u));
    float delta = (betaI - betaJ) * (coldEnergy - hotEnergy) * rotScale;
    float P = min(1.0f, exp(delta));

    uint seed = tid * 482711u + gaParams.generation * 937373u + gaParams.runSeed * 1299827u + 777u;
    float r = gpuRandom(seed, 0);

    if (r < P) {
        DockPose tmp = population[cold];
        population[cold] = population[hot];
        population[hot] = tmp;
        tmp = best[cold];
        best[cold] = best[hot];
        best[hot] = tmp;
    }
}
