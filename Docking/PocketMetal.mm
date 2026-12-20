// SPDX-License-Identifier: Apache-2.0
#import <Metal/Metal.h>
#include <simd/simd.h>
#include "PocketMetal.h"
#include "druse_bond_constants.h"
#include "../Metal/PocketMinimize.h"
#include <algorithm>
#include <cmath>
#include <memory>
#include <mutex>
#include <numeric>
#include <vector>

namespace {
struct PocketPipeline {
    id<MTLDevice> device = MTLCreateSystemDefaultDevice();
    id<MTLCommandQueue> queue = [device newCommandQueue];
    id<MTLComputePipelineState> state = nil;
    mutable std::mutex scratchMutex;
    mutable id<MTLBuffer> scratch[9] = {nil};

    PocketPipeline() {
        auto fn = [[device newDefaultLibrary] newFunctionWithName:@"minimizePocket"];
        if (fn) state = [device newComputePipelineStateWithFunction:fn error:nil];
    }

    id<MTLBuffer> ensure(int idx, size_t size) const {
        size_t needed = std::max(size, size_t(64));
        if (scratch[idx] && scratch[idx].length >= needed) return scratch[idx];
        size_t grown = std::max(needed, scratch[idx] ? scratch[idx].length * 2 : size_t(64));
        scratch[idx] = [device newBufferWithLength:grown options:MTLResourceStorageModeShared];
        return scratch[idx];
    }
};

simd_float4 parameters(float charge, float sigma, float epsilon) {
    double root = std::sqrt(double(epsilon));
    return {charge, sigma, float(root), float(root - float(root))};
}

struct Displacement {
    simd_float3 hi, lo;
};

DruseOpenMMResult *copyResult(const DruseOpenMMAtom *atoms, int32_t count,
                              const PocketResult &result, const Displacement *dx) {
    std::unique_ptr<DruseOpenMMResult, decltype(&druse_free_openmm_result)> out(
        new DruseOpenMMResult{}, druse_free_openmm_result);
    out->interactionEnergyKcal = (double(result.interaction) + result.residual) * 0.239005736;
    if (!std::isfinite(out->interactionEnergyKcal)) return nullptr;
    out->atomCount = count;
    out->refinedPositionsX = new float[count];
    out->refinedPositionsY = new float[count];
    out->refinedPositionsZ = new float[count];
    for (int i = 0; i < count; ++i) {
        simd_double3 pos = {atoms[i].x, atoms[i].y, atoms[i].z};
        for (int k = 0; k < 3; ++k) {
            pos[k] += 10.0 * (double(dx[i].hi[k]) + dx[i].lo[k]);
            if (!std::isfinite(float(pos[k]))) return nullptr;
        }
        out->refinedPositionsX[i] = pos.x;
        out->refinedPositionsY[i] = pos.y;
        out->refinedPositionsZ[i] = pos.z;
    }
    out->success = true;
    return out.release();
}
}

DruseOpenMMResult *druse_metal_refine(
    const DruseOpenMMAtom *atoms, int32_t count, const DruseOpenMMBond *bonds, int32_t bondCount,
    const DruseOpenMMLigandSite *ligand, int32_t siteCount, float pocketK, float backboneK,
    int32_t iterations, int32_t *evaluations) {
    DruseOpenMMResult *result = nullptr;
    int32_t offsets[] = {0, siteCount};
    druse_metal_refine_batch(atoms, count, bonds, bondCount, ligand, offsets, 1,
                             pocketK, backboneK, iterations, &result, evaluations);
    return result;
}

void druse_metal_refine_batch(
    const DruseOpenMMAtom *atoms, int32_t count, const DruseOpenMMBond *bonds, int32_t bondCount,
    const DruseOpenMMLigandSite *ligands, const int32_t *siteOffsets, int32_t poseCount,
    float pocketK, float backboneK, int32_t iterations, DruseOpenMMResult **results, int32_t *evaluations) {
    if (!results || poseCount <= 0) return;
    std::fill_n(results, poseCount, nullptr);
    if (evaluations) std::fill_n(evaluations, poseCount, 0);
    if (!atoms || !ligands || count <= 0 || !siteOffsets || siteOffsets[0] != 0 || bondCount < 0 ||
        (bondCount && !bonds) || iterations <= 0 || !std::isfinite(pocketK) ||
        !std::isfinite(backboneK) || pocketK < 0 || backboneK < 0) return;
    for (int i = 0; i < poseCount; ++i)
        if (siteOffsets[i+1] <= siteOffsets[i]) return;

    @autoreleasepool {
        try {
            // Immutable pipeline and queue. Workspaces belong to individual solves.
            static const PocketPipeline gpu;
            auto pipeline = gpu.state;
            if (!gpu.queue || !pipeline || pipeline.threadExecutionWidth != 32) return;
            // Cap threadgroup width to 256 (or rounded atom count) so double-double registers
            // stay resident without spilling and small pockets do not idle 70%+ of a 1024-thread TG.
            NSUInteger targetWidth = std::min<NSUInteger>(256, std::max<NSUInteger>(32, ((NSUInteger(count) + 31) / 32) * 32));
            NSUInteger width = std::min<NSUInteger>(targetWidth, pipeline.maxTotalThreadsPerThreadgroup) / 32 * 32;
            if (!width) return;

            // Guard both GPU uint indexing and allocation sizes before multiplying by poseCount.
            const size_t vectorCount = size_t(count) * pocketVectors;
            const size_t totalSites = siteOffsets[poseCount];
            const size_t limit = gpu.device.maxBufferLength;
            if (vectorCount > UINT32_MAX / size_t(poseCount) ||
                vectorCount > limit / sizeof(Displacement) / poseCount ||
                totalSites > limit / sizeof(simd_float4) ||
                size_t(bondCount) > limit / sizeof(PocketEdge) / 2) return;

            std::lock_guard<std::mutex> lock(gpu.scratchMutex);
            auto reference = gpu.ensure(0, count * sizeof(simd_float4));
            auto protein = gpu.ensure(1, count * sizeof(simd_float4));
            auto sites = gpu.ensure(2, totalSites * sizeof(simd_float3));
            auto siteParams = gpu.ensure(3, totalSites * sizeof(simd_float4));
            auto offsets = gpu.ensure(4, (size_t(count) + 1) * sizeof(unsigned));
            auto edges = gpu.ensure(5, std::max<size_t>(1, 2 * size_t(bondCount)) * sizeof(PocketEdge));
            auto inputs = gpu.ensure(6, poseCount * sizeof(PocketParams));
            auto workspace = gpu.ensure(7, vectorCount * poseCount * sizeof(Displacement));
            auto output = gpu.ensure(8, poseCount * sizeof(PocketResult));
            if (!reference || !protein || !sites || !siteParams || !offsets || !edges ||
                !inputs || !workspace || !output) return;

            double norm = 0;
            for (int i = 0; i < count; ++i) {
                const auto &a = atoms[i];
                if (!(a.mass > 0) || !(a.epsilonKJ >= 0) || !std::isfinite(a.epsilonKJ) ||
                    !std::isfinite(a.charge) || !std::isfinite(a.sigmaNm)) return;
                static_cast<simd_float4 *>(reference.contents)[i] =
                    {a.x, a.y, a.z, a.isPocket ? pocketK : backboneK};
                static_cast<simd_float4 *>(protein.contents)[i] = parameters(a.charge, a.sigmaNm, a.epsilonKJ);
                auto pos = simd_double3{a.x, a.y, a.z} / 10.0;
                norm += simd_dot(pos, pos);
            }
            if (!std::isfinite(float(norm))) return;
            auto params = static_cast<PocketParams *>(inputs.contents);
            for (int pose = 0; pose < poseCount; ++pose) {
                double initialNorm = norm;
                const unsigned start = siteOffsets[pose];
                const unsigned end = siteOffsets[pose+1];
                for (unsigned index = start; index < end; ++index) {
                    const auto &a = ligands[index];
                    if (!(a.epsilonKJ >= 0) || !std::isfinite(a.epsilonKJ) ||
                        !std::isfinite(a.charge) || !std::isfinite(a.sigmaNm)) {
                        initialNorm = NAN;
                        break;
                    }
                    static_cast<simd_float3 *>(sites.contents)[index] = {a.x, a.y, a.z};
                    static_cast<simd_float4 *>(siteParams.contents)[index] = parameters(a.charge, a.sigmaNm, a.epsilonKJ);
                    simd_double3 pos = {a.x, a.y, a.z};
                    initialNorm += simd_dot(pos, pos);
                }
                params[pose] = {unsigned(count), end - start, unsigned(iterations), float(initialNorm), start};
            }

            // Both directions let each GPU thread own its gradient.
            auto starts = static_cast<unsigned *>(offsets.contents);
            std::fill_n(starts, size_t(count) + 1, 0u);
            for (int i = 0; i < bondCount; ++i) {
                int a = bonds[i].atom1, b = bonds[i].atom2;
                if (a < 0 || b < 0 || a >= count || b >= count ||
                    !std::isfinite(bonds[i].lengthNm) || bonds[i].lengthNm < 0) return;
                ++starts[a+1];
                ++starts[b+1];
            }
            std::partial_sum(starts, starts + count + 1, starts);
            std::vector<unsigned> cursor(starts, starts + count);
            auto list = static_cast<PocketEdge *>(edges.contents);
            for (int i = 0; i < bondCount; ++i) {
                int a = bonds[i].atom1, b = bonds[i].atom2;
                float k = estimateBondForceConstant(atoms[a].atomicNum, atoms[b].atomicNum);
                list[cursor[a]++] = {unsigned(b), k, bonds[i].lengthNm};
                list[cursor[b]++] = {unsigned(a), k, bonds[i].lengthNm};
            }

            auto cmd = [gpu.queue commandBuffer];
            auto enc = [cmd computeCommandEncoder];
            if (!enc) return;
            [enc setComputePipelineState:pipeline];
            [enc setBuffer:reference offset:0 atIndex:0];
            [enc setBuffer:protein offset:0 atIndex:1];
            [enc setBuffer:sites offset:0 atIndex:2];
            [enc setBuffer:siteParams offset:0 atIndex:3];
            [enc setBuffer:offsets offset:0 atIndex:4];
            [enc setBuffer:edges offset:0 atIndex:5];
            [enc setBuffer:inputs offset:0 atIndex:6];
            [enc setBuffer:workspace offset:0 atIndex:7];
            [enc setBuffer:output offset:0 atIndex:8];
            [enc dispatchThreadgroups:MTLSizeMake(poseCount, 1, 1) threadsPerThreadgroup:MTLSizeMake(width, 1, 1)];
            [enc endEncoding];
            [cmd commit];
            [cmd waitUntilCompleted];
            if (cmd.status != MTLCommandBufferStatusCompleted) return;
            auto outputData = static_cast<const PocketResult *>(output.contents);
            auto dx = static_cast<const Displacement *>(workspace.contents);
            for (int pose = 0; pose < poseCount; ++pose) {
                const auto &result = outputData[pose];
                if (evaluations) evaluations[pose] = int32_t(result.calls);
                if (result.status == PocketSuccess)
                    results[pose] = copyResult(atoms, count, result, dx + pose * vectorCount);
            }
        } catch (const std::exception &) {
            // Unwritten slots stay null. The caller can still use completed poses.
            return;
        }
    }
}
