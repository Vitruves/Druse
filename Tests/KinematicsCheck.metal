// SPDX-License-Identifier: Apache-2.0
// Test bundle only. Probe the same transforms and projection as the REMC and GA kernels.
#include "../Metal/DockingLocalSearch.metal"

kernel void checkKinematics(
    constant DockLigandAtom *atoms [[buffer(0)]],
    constant DockPose &pose [[buffer(1)]],
    constant float3 *forces [[buffer(2)]],
    device float3 *positions [[buffer(3)]],
    device float *gradient [[buffer(4)]],
    constant uint &count [[buffer(5)]],
    constant RigidSegment *segments [[buffer(9)]],
    constant uint8_t *atomSegment [[buffer(10)]],
    constant uint8_t *segmentAtoms [[buffer(11)]],
    constant uint8_t *children [[buffer(12)]],
    constant KinematicsMeta &meta [[buffer(17)]],
    uint lane [[thread_index_in_threadgroup]])
{
    threadgroup float3 pos[128], force[128], pivots[32], axes[32];
    uint nTor = uint(pose.numTorsions);
    float2 torsions = 0;
    if (lane >= 6 && lane - 6 < nTor) torsions.x = pose.torsions[lane - 6];
    if (lane + 26 < nTor) torsions.y = pose.torsions[lane + 26];
    for (uint a = lane; a < count; a += 32) force[a] = forces[a];
    lsBuildPositionsFK(pos, pivots, axes, pose.translation, pose.rotation, torsions, atoms,
                       segments, atomSegment, count, nTor, meta.maxDepth, lane);
    float2 grad = lsProjectGradientFK(pos, force, pivots, axes, pose.translation, segments,
                                     segmentAtoms, children, count, nTor, meta.maxDepth, meta.maxChildren, lane);
    for (uint a = lane; a < count; a += 32) positions[a] = pos[a];
    gradient[lane] = grad.x;
    gradient[lane + 32] = grad.y;
}
