// SPDX-FileCopyrightText: 2026 Johan H.G. Natter
// SPDX-License-Identifier: Apache-2.0

#include "DockingCommon.h"

// MARK: - Pocket Detection
// ============================================================================

// Pre-normalized 26 unit ray directions (eliminates 26 sqrt+div per active voxel).
constant float kInvSqrt2 = 0.707106781f;
constant float kInvSqrt3 = 0.577350269f;
constant float3 pocketRayDirections[26] = {
    float3(-kInvSqrt3, -kInvSqrt3, -kInvSqrt3), float3(-kInvSqrt2, -kInvSqrt2,  0.0f),      float3(-kInvSqrt3, -kInvSqrt3,  kInvSqrt3),
    float3(-kInvSqrt2,  0.0f,      -kInvSqrt2), float3(-1.0f,       0.0f,       0.0f),      float3(-kInvSqrt2,  0.0f,       kInvSqrt2),
    float3(-kInvSqrt3,  kInvSqrt3, -kInvSqrt3), float3(-kInvSqrt2,  kInvSqrt2,  0.0f),      float3(-kInvSqrt3,  kInvSqrt3,  kInvSqrt3),
    float3( 0.0f,      -kInvSqrt2, -kInvSqrt2), float3( 0.0f,      -1.0f,       0.0f),      float3( 0.0f,      -kInvSqrt2,  kInvSqrt2),
    float3( 0.0f,       0.0f,      -1.0f),                                                  float3( 0.0f,       0.0f,       1.0f),
    float3( 0.0f,       kInvSqrt2, -kInvSqrt2), float3( 0.0f,       1.0f,       0.0f),      float3( 0.0f,       kInvSqrt2,  kInvSqrt2),
    float3( kInvSqrt3, -kInvSqrt3, -kInvSqrt3), float3( kInvSqrt2, -kInvSqrt2,  0.0f),      float3( kInvSqrt3, -kInvSqrt3,  kInvSqrt3),
    float3( kInvSqrt2,  0.0f,      -kInvSqrt2), float3( 1.0f,       0.0f,       0.0f),      float3( kInvSqrt2,  0.0f,       kInvSqrt2),
    float3( kInvSqrt3,  kInvSqrt3, -kInvSqrt3), float3( kInvSqrt2,  kInvSqrt2,  0.0f),      float3( kInvSqrt3,  kInvSqrt3,  kInvSqrt3)
};

inline float samplePocketDistanceGrid(
    device const float         *distanceGrid,
    float3                      pos,
    constant PocketGridParams  &params)
{
    float3 gc = (pos - params.origin) / params.spacing;

    if (gc.x < 0.0f || gc.y < 0.0f || gc.z < 0.0f ||
        gc.x >= float(params.dims.x - 1) ||
        gc.y >= float(params.dims.y - 1) ||
        gc.z >= float(params.dims.z - 1)) {
        return 1e4f;
    }

    uint ix = uint(gc.x);  uint iy = uint(gc.y);  uint iz = uint(gc.z);
    float fx = gc.x - float(ix);
    float fy = gc.y - float(iy);
    float fz = gc.z - float(iz);

    uint nx = params.dims.x;
    uint slice = nx * params.dims.y;
    uint b00 = iz * slice + iy * nx + ix;
    uint b10 = b00 + nx;
    uint b01 = b00 + slice;
    uint b11 = b01 + nx;

    float c000 = distanceGrid[b00];
    float c100 = distanceGrid[b00 + 1u];
    float c010 = distanceGrid[b10];
    float c110 = distanceGrid[b10 + 1u];
    float c001 = distanceGrid[b01];
    float c101 = distanceGrid[b01 + 1u];
    float c011 = distanceGrid[b11];
    float c111 = distanceGrid[b11 + 1u];

    return mix(mix(mix(c000, c100, fx), mix(c010, c110, fx), fy),
               mix(mix(c001, c101, fx), mix(c011, c111, fx), fy), fz);
}

// Scatter exact signed distances to the only grid points that can affect
// probe selection or the sign of a trilinearly interpolated sample. A cell
// containing a nonpositive corner has every corner within one cell diagonal
// of that atom's surface. All other cells interpolate to a positive value.
kernel void computePocketDistanceGrid(
    device atomic_uint *keys [[buffer(0)]],
    device const PocketAtomGPU *atoms [[buffer(1)]],
    constant PocketGridParams &params [[buffer(2)]],
    uint atomIndex [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_threadgroup]],
    uint width [[threads_per_threadgroup]])
{
    PocketAtomGPU atom = atoms[atomIndex];
    float reach = max(params.maxProbeDist, 1.733f * params.spacing) + atom.vdwRadius;
    // Include one extra spacing margin on the squared-distance cull to match ceil() box corners.
    float reachCull = reach + params.spacing;
    float reachCull2 = reachCull * reachCull;
    float3 center = (atom.position - params.origin) / params.spacing;
    float radius = reach / params.spacing;
    // Round outwards to keep probes exactly on a cutoff.
    int3 lo = max(int3(floor(center - radius)), int3(0));
    int3 hi = min(int3(ceil(center + radius)), int3(params.dims) - 1);
    if (any(hi < lo)) return;
    uint3 size = uint3(hi - lo) + 1;
    uint total = size.x * size.y * size.z;
    uint sliceXY = size.x * size.y;
    for (uint i = lane; i < total; i += width) {
        uint zOff = i / sliceXY;
        uint rem = i - zOff * sliceXY;
        uint yOff = rem / size.x;
        uint xOff = rem - yOff * size.x;
        uint3 pos = uint3(lo) + uint3(xOff, yOff, zOff);
        float3 point = params.origin + float3(pos) * params.spacing;
        float dist2 = distance_squared(point, atom.position);
        if (dist2 > reachCull2) continue;
        float surface = sqrt(dist2) - atom.vdwRadius;
        // Order-preserving bit transform. No offset or quantization at the zero crossing.
        uint bits = as_type<uint>(surface);
        uint key = bits ^ ((bits & 0x80000000u) ? 0xffffffffu : 0x80000000u);
        uint idx = (pos.z * params.dims.y + pos.y) * params.dims.x + pos.x;
        if (key < atomic_load_explicit(keys + idx, memory_order_relaxed)) {
            atomic_fetch_min_explicit(keys + idx, key, memory_order_relaxed);
        }
    }
}

// Decode in place. Untouched points must be positive, outside the probe
// shell and below the out-of-grid sentinel used by the ray marcher.
kernel void decodePocketDistances(
    device uint *keys [[buffer(0)]],
    constant PocketGridParams &params [[buffer(1)]],
    uint tid [[thread_position_in_grid]])
{
    uint key = keys[tid];
    keys[tid] = key == 0xffffffffu ? as_type<uint>(params.maxProbeDist + 1.0f)
        : key ^ ((key & 0x80000000u) ? 0x80000000u : 0xffffffffu);
}

kernel void scorePocketBuriedness(
    device float *scores [[buffer(0)]],
    device const float *distanceGrid [[buffer(1)]],
    constant PocketGridParams &params [[buffer(2)]],
    uint tid [[thread_position_in_grid]])
{
    float distance = distanceGrid[tid];
    if (distance < params.minProbeDist || distance > params.maxProbeDist) {
        scores[tid] = -1;
        return;
    }
    uint nx = params.dims.x, ny = params.dims.y;
    float3 origin = params.origin + float3(tid % nx, (tid / nx) % ny, tid / (nx * ny)) * params.spacing;
    uint blockedCount = 0;

    for (uint d = 0; d < 26; d++) {
        float3 dir = pocketRayDirections[d];
        bool blocked = false;

        for (float step = params.rayStep; step <= params.rayMaxDist; step += params.rayStep) {
            float3 samplePos = origin + dir * step;
            float sdf = samplePocketDistanceGrid(distanceGrid, samplePos, params);
            if (sdf > 9e3f) break;
            if (sdf <= 0.0f) {
                blocked = true;
                break;
            }
        }

        if (blocked) blockedCount += 1u;
    }

    scores[tid] = float(blockedCount) / 26.0f;
}

// ML voxels use the nearest atom's radius at each sample. The interpolated
// signed distance grid used by geometric pocket detection has different semantics.
// Each 4 Å cell is wider than every vdW radius. Only the 27 neighbors can hit.
inline int cavitySample(float3 sample, device const float4 *atoms,
                        device const uint *starts, float3 origin, uint3 dims) {
    int3 cell = int3(floor((sample - origin) * 0.25f));
    if (any(cell < 1) || any(cell >= int3(dims) - 1)) return -1;
    float nearest = 16, second = 16, radius2 = 0;
    for (int z = cell.z - 1; z <= cell.z + 1; ++z) {
        for (int y = cell.y - 1; y <= cell.y + 1; ++y) {
            // The three x cells are contiguous in the packed atom list.
            uint first = (uint(z) * dims.y + uint(y)) * dims.x + uint(cell.x - 1);
            uint end = starts[first + 3];
            for (uint i = starts[first]; i < end; ++i) {
                float4 atom = atoms[i];
                float3 d = sample - atom.xyz;
                float r2 = dot(d, d);
                second = min(second, max(nearest, r2));
                if (r2 < nearest) {
                    nearest = r2;
                    radius2 = atom.w;
                }
            }
        }
    }
    // Preserve CPU tie order and the inclusive sphere boundary if a few
    // ulps of difference in the squared distance could change a decision.
    if (nearest < 16 && (second - nearest < 2e-5f || abs(nearest - radius2) < 2e-5f)) return -1;
    return nearest <= radius2 ? 1 : 0;
}

// One SIMD group per voxel. Return a ray count, -1 for an occupied voxel,
// or -2 to recompute the voxel using the original CPU predicate.
kernel void scoreCavityVoxels(
    device const float3 *points [[buffer(0)]],
    device const float4 *atoms [[buffer(1)]],
    device const uint *starts [[buffer(2)]],
    constant float3 &origin [[buffer(3)]],
    constant uint3 &dims [[buffer(4)]],
    constant float3 *offsets [[buffer(5)]],
    constant uint &steps [[buffer(6)]],
    device int *scores [[buffer(7)]],
    uint tid [[thread_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]])
{
    uint voxel = tid / 32;
    float3 pos = points[voxel];
    int occupied = 0;
    if (lane == 0) occupied = cavitySample(pos, atoms, starts, origin, dims);
    occupied = simd_broadcast_first(occupied);
    int hit = 0;
    if (occupied == 0 && lane < 26) {
        for (uint step = 0; step < steps && hit == 0; ++step)
            hit = cavitySample(pos + offsets[step * 26 + lane], atoms, starts, origin, dims);
    }
    int blocked = simd_sum(hit);
    bool ambiguous = simd_any(hit < 0) || occupied < 0;
    if (lane == 0) scores[voxel] = ambiguous ? -2 : (occupied ? -1 : blocked);
}
