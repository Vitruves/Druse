// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "../CppCore/druse_openmm.h"

#ifdef __cplusplus
extern "C" {
#endif

// The same pocket model and ownership as druse_openmm_refine.
// A null result requests fallback to OpenMM. evaluations may be null.
DruseOpenMMResult *druse_metal_refine(
    const DruseOpenMMAtom *atoms, int32_t count,
    const DruseOpenMMBond *bonds, int32_t bondCount,
    const DruseOpenMMLigandSite *ligand, int32_t siteCount,
    float pocketK, float backboneK, int32_t iterations, int32_t *evaluations);

// One shared receptor. siteOffsets has poseCount + 1 entries starting at 0.
// Pose i owns the ligand sites in [siteOffsets[i], siteOffsets[i+1]).
// Each output slot is owned by the caller (druse_free_openmm_result) or null
// when that pose needs fallback. evaluations is optional, one entry per pose.
void druse_metal_refine_batch(
    const DruseOpenMMAtom *atoms, int32_t count,
    const DruseOpenMMBond *bonds, int32_t bondCount,
    const DruseOpenMMLigandSite *ligands, const int32_t *siteOffsets, int32_t poseCount,
    float pocketK, float backboneK, int32_t iterations,
    DruseOpenMMResult **results, int32_t *evaluations);

#ifdef __cplusplus
}
#endif
