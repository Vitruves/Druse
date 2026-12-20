// SPDX-FileCopyrightText: 2026 Johan H.G. Natter
// SPDX-License-Identifier: Apache-2.0

#ifndef DRUSE_NEON_H
#define DRUSE_NEON_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

// ============================================================================
// Module 1: Renderer (Surface, Ribbons, Picking / Projection)
// ============================================================================

/// Parallel 2-pass ARM64 NEON exclusive prefix sum of uint32_t counts.
/// Writes outOffsets[i] = sum_{j < i} counts[j] and returns the total sum.
uint32_t druse_neon_exclusive_scan_u32(
    const uint32_t *counts,
    uint32_t *outOffsets,
    size_t count
);

/// Parallel ARM64 NEON ESP coloring into an interleaved vertex buffer.
/// Writes RGBA float4 color at (byte*)vertexBase + i * vertexStride + colorOffset.
void druse_neon_color_surface_esp(
    void *vertexBase,
    size_t vertexStride,
    size_t colorOffset,
    const float *values,
    size_t count,
    float maxAbs
);

/// Parallel ARM64 NEON hydrophobicity coloring into an interleaved vertex buffer.
void druse_neon_color_surface_hydrophobicity(
    void *vertexBase,
    size_t vertexStride,
    size_t colorOffset,
    const float *values,
    size_t count,
    float negativeScale,
    float positiveScale
);

/// Generate ribbon mesh vertices (matching Metal/ShaderTypes.h RibbonVertex, 64 bytes)
/// and triangle indices for a contiguous backbone segment of n >= 2 Cα atoms.
/// caXYZ: packed float[3 * n] (x0,y0,z0, ...).
/// ssTypes: uint8_t[n] (0=coil, 1=helix, 2=sheet, 3=turn).
/// selected: uint8_t[n] (0 or 1), or NULL if none selected.
/// subs: subdivisionsPerResidue (10), radialSegs: radialSegments (8).
/// outVertices: caller-allocated buffer of size ((n-1)*subs + 1) * (radialSegs + 1) * 64 bytes.
/// outIndices:  caller-allocated buffer of size ((n-1)*subs) * radialSegs * 6 uint32_t.
/// Returns number of vertices written (0 if n < 2).
size_t druse_neon_generate_ribbon(
    const float *caXYZ,
    const uint8_t *ssTypes,
    const uint8_t *selected,
    size_t n,
    int subs,
    int radialSegs,
    void *outVertices,
    uint32_t *outIndices
);

/// 4-wide NEON batch screen-space marquee test.
/// posXYZ: strided or packed float coordinates; strideFloats is the distance in floats
/// between consecutive points (3 for packed XYZ, 4 for SIMD3<Float> array).
/// viewProjColMajor: 16 floats (column-major float4x4).
/// Writes matching indices (0..count-1) into outIndices and returns the match count.
size_t druse_neon_points_in_rect(
    const float *posXYZ,
    size_t strideFloats,
    size_t count,
    const float *viewProjColMajor,
    float viewportW,
    float viewportH,
    float rectMinX,
    float rectMinY,
    float rectMaxX,
    float rectMaxY,
    int32_t *outIndices
);

/// 4-wide NEON batch screen-space marquee test with view-space Z-slab / frustum depth clipping.
/// viewZRow: 4 floats (row 2 of modelView matrix: [mv[0][2], mv[1][2], mv[2][2], mv[3][2]]),
/// such that viewDepth = -(viewZRow[0]*x + viewZRow[1]*y + viewZRow[2]*z + viewZRow[3]).
/// Points outside [minDepth, maxDepth] are rejected.
size_t druse_neon_points_in_rect_clipped(
    const float *posXYZ,
    size_t strideFloats,
    size_t count,
    const float *viewProjColMajor,
    const float *viewZRow,
    float minDepth,
    float maxDepth,
    float viewportW,
    float viewportH,
    float rectMinX,
    float rectMinY,
    float rectMaxX,
    float rectMaxY,
    int32_t *outIndices
);

/// 4-wide NEON ray-sphere intersection over `count` spheres of uniform `radius`.
/// Returns index of closest positive hit (smallest t > 0), or -1 if no hit.
int32_t druse_neon_ray_spheres_closest(
    const float *centersXYZ,
    size_t strideFloats,
    size_t count,
    float rayOx, float rayOy, float rayOz,
    float rayDx, float rayDy, float rayDz,
    float radius
);

/// 4-wide NEON ray-sphere intersection with view-space Z-slab depth clipping.
/// Rejects spheres whose hit point (or center) falls outside [minDepth, maxDepth].
int32_t druse_neon_ray_spheres_closest_clipped(
    const float *centersXYZ,
    size_t strideFloats,
    size_t count,
    float rayOx, float rayOy, float rayOz,
    float rayDx, float rayDy, float rayDz,
    float radius,
    const float *viewZRow,
    float minDepth,
    float maxDepth
);

// ============================================================================
// Module 2: Docking Analysis (PLIF, PoseEnergyBreakdown, PoseValidator)
// ============================================================================

// PLIF protein atom flags
#define DRUSE_PLIF_P_METAL      (1u << 0)
#define DRUSE_PLIF_P_NO         (1u << 1) // N or O
#define DRUSE_PLIF_P_NOS        (1u << 2) // N, O, or S
#define DRUSE_PLIF_P_CS         (1u << 3) // C or S
#define DRUSE_PLIF_P_BB_N       (1u << 4) // backbone N
#define DRUSE_PLIF_P_BB_O       (1u << 5) // backbone O/OXT
#define DRUSE_PLIF_P_SC_N       (1u << 6) // sidechain N
#define DRUSE_PLIF_P_SC_ACC     (1u << 7) // sidechain O or HIS/HID/HIE polar
#define DRUSE_PLIF_P_POS        (1u << 8) // LYS/ARG/HIP cationic atom
#define DRUSE_PLIF_P_NEG        (1u << 9) // ASP/GLU anionic atom

// PLIF ligand atom flags
#define DRUSE_PLIF_L_NOS        (1u << 0) // N, O, S
#define DRUSE_PLIF_L_NOF        (1u << 1) // N, O, F
#define DRUSE_PLIF_L_POS        (1u << 2)
#define DRUSE_PLIF_L_NEG        (1u << 3)
#define DRUSE_PLIF_L_HAL        (1u << 4) // Cl, Br, I
#define DRUSE_PLIF_L_HYDRO      (1u << 5) // C, S, Cl, Br, I
#define DRUSE_PLIF_L_C          (1u << 6) // C

// Output bit positions in uint16_t resMask[r]
#define DRUSE_PLIF_BIT_METAL      (1u << 0)
#define DRUSE_PLIF_BIT_BB_DONOR   (1u << 1)
#define DRUSE_PLIF_BIT_BB_ACC     (1u << 2)
#define DRUSE_PLIF_BIT_SC_DONOR   (1u << 3)
#define DRUSE_PLIF_BIT_SC_ACC     (1u << 4)
#define DRUSE_PLIF_BIT_IONIC      (1u << 5)
#define DRUSE_PLIF_BIT_HALOGEN    (1u << 6)
#define DRUSE_PLIF_BIT_HYDRO      (1u << 7)
#define DRUSE_PLIF_BIT_PICATION   (1u << 8)

/// 4-wide NEON PLIF pairwise interaction extraction into per-residue bitmasks.
void druse_neon_plif_extract(
    const float *px, const float *py, const float *pz,
    const uint16_t *pFlags, const int32_t *pResIdx, size_t nProt,
    const float *lx, const float *ly, const float *lz,
    const uint16_t *lFlags, size_t nLig,
    uint16_t *outResMask, size_t nRes
);

/// 128-bit NEON popcount Tanimoto similarity between packed uint64_t bitsets.
/// `nWords` is the number of uint64_t words per bitset.
float druse_neon_bitset_tanimoto(
    const uint64_t *a,
    const uint64_t *b,
    size_t nWords
);

/// Greedy leader clustering over `nPoses` sorted bitsets (each `nWords` uint64_t words).
/// Writes outClusterID[i] in [0..nClusters-1], outLeaderIdx[c] = pose index of leader c,
/// and returns total number of clusters.
size_t druse_neon_plif_cluster(
    const uint64_t *bitsets,
    size_t nPoses,
    size_t nWords,
    float threshold,
    int32_t *outClusterID,
    int32_t *outLeaderIdx
);

/// 4-wide NEON Shrake-Rupley SASA (free & complex) + shape complementarity dot counts.
void druse_neon_pose_sasa_sc(
    const float *lx, const float *ly, const float *lz, const float *lRad, size_t nLig,
    const float *px, const float *py, const float *pz, const float *pRad, size_t nProt,
    const float *dirX, const float *dirY, const float *dirZ, size_t nDirs,
    float probeRadius,
    float *outLigFreeSASA,
    float *outLigComplexSASA,
    int32_t *outTotalExposedDots,
    int32_t *outComplementaryDots
);

// PoseEnergyBreakdown flags
#define DRUSE_PEB_P_DONOR   (1u << 0)
#define DRUSE_PEB_P_ACC     (1u << 1)
#define DRUSE_PEB_P_HYDRO   (1u << 2)
#define DRUSE_PEB_P_POS     (1u << 3)
#define DRUSE_PEB_P_NEG     (1u << 4)
#define DRUSE_PEB_P_METAL   (1u << 5)
#define DRUSE_PEB_P_ON      (1u << 6) // element O or N
#define DRUSE_PEB_P_AROM    (1u << 7) // aromatic ring heavy atom

#define DRUSE_PEB_L_DONOR   (1u << 0)
#define DRUSE_PEB_L_ACC     (1u << 1)
#define DRUSE_PEB_L_HYDRO   (1u << 2)
#define DRUSE_PEB_L_POS     (1u << 3)
#define DRUSE_PEB_L_NEG     (1u << 4)
#define DRUSE_PEB_L_NOS     (1u << 5) // N, O, S
#define DRUSE_PEB_L_CL      (1u << 6)
#define DRUSE_PEB_L_BR      (1u << 7)
#define DRUSE_PEB_L_I       (1u << 8)
#define DRUSE_PEB_L_C       (1u << 9)

/// 4-wide NEON pairwise per-residue & per-ligand-atom energy decomposition.
void druse_neon_pose_energy_decomp(
    const float *px, const float *py, const float *pz,
    const float *pRad, const float *pCharge, const uint16_t *pFlags, const int32_t *pResIdx, size_t nProt,
    const float *lx, const float *ly, const float *lz,
    const float *lRad, const float *lCharge, const float *lBuried, const uint16_t *lFlags, size_t nLig,
    float dielectricScale,
    size_t nRes,
    float *outResSteric,
    float *outResHydro,
    float *outResHBond,
    float *outResElec,
    float *outResSpecial,
    float *outResClosestDist,
    uint8_t *outResTouched,
    float *outLigSteric,
    float *outLigHydro,
    float *outLigPolar,
    uint8_t *outLigPolarSat,
    uint8_t *outProtPolarSat
);

/// 4-wide NEON 46-ray BUPA protein atom burial test.
void druse_neon_bupa_burial(
    float ax, float ay, float az, float aRad, int32_t skipProtIdx,
    const float *px, const float *py, const float *pz, const float *pRad, size_t nProt,
    const float *lx, const float *ly, const float *lz, const float *lRad, size_t nLig,
    const float *dirX, const float *dirY, const float *dirZ, size_t nDirs,
    float probeRadius,
    int32_t *outFreeExposed,
    int32_t *outComplexExposed
);

/// 4-wide NEON batch PoseBusters clash check (protein clash + internal non-bonded clash).
/// posesXYZ: flat [nPoses * nLig * 3] floats.
void druse_neon_validate_clash_batch(
    const float *px, const float *py, const float *pz, size_t nProt,
    const float *posesXYZ, size_t nPoses, size_t nLig,
    const float *ligVdw,
    const int32_t *nbPairA, const int32_t *nbPairB, size_t nPairs,
    float *outMinProtDist,
    float *outMinIntDist,
    uint8_t *outIntClashOK
);

// ============================================================================
// Module 3: Docking Search, Clustering, TriangleMatcher, Drusina, DBSCAN, Water
// ============================================================================

/// Symmetry-aware NEON leader squared-distance batch for clustering.
/// posesSoAX/Y/Z: contiguous [nTotalPoses * strideAtoms] padded SoA coordinates.
/// leaderIdx: index of leader pose; candIndices[nCands]: candidate pose indices.
/// automorphisms: flat [nAut * nAtoms] int32_t permutations (or NULL / nAut <= 1 for identity).
/// Writes outSqDist[0..nCands-1], exact below `limit`.
void druse_neon_leader_sqdist_batch(
    const float *posesSoAX, const float *posesSoAY, const float *posesSoAZ,
    size_t strideAtoms, size_t nAtoms,
    int32_t leaderIdx,
    const int32_t *candIndices, size_t nCands,
    const int32_t *automorphisms, size_t nAut,
    float limit,
    float *outSqDist
);

/// Single-pair symmetry-aware squared-distance sum (exact below `limit`).
float druse_neon_pair_sqdist_sym(
    const float *ax, const float *ay, const float *az,
    const float *bx, const float *by, const float *bz,
    size_t nAtoms,
    const int32_t *automorphisms, size_t nAut,
    float limit
);

/// 4-wide NEON evaluation of alpha-sphere candidates against local protein atoms.
void druse_neon_alpha_spheres_eval(
    const float *candX, const float *candY, const float *candZ, size_t nCands,
    const float *protX, const float *protY, const float *protZ, const uint8_t *protPolar, size_t nProt,
    float *outMinDist,
    int32_t *outPolarContacts,
    int32_t *outNonPolarContacts,
    int32_t *outBuriedContacts
);

/// Native ARM64 FP16 NEON statistics over a Float16 grid buffer.
void druse_neon_grid_stats_f16(
    const uint16_t *halfData,
    size_t count,
    float *outMin,
    float *outMax,
    double *outSum,
    size_t *outNonZero
);

/// 4-wide NEON burial factor (`0.5 < d < 8.0`, zero sqrt) over strided XYZ positions.
float druse_neon_burial_factor(
    float cx, float cy, float cz,
    const float *posXYZ,
    size_t strideFloats,
    size_t count
);

/// Batch 4-wide NEON Drusina contacting-residue site prior for `nPoses` poses.
void druse_neon_drusina_site_priors(
    float pocketCx, float pocketCy, float pocketCz,
    float kT,
    const float *resAtomX, const float *resAtomY, const float *resAtomZ,
    const int32_t *resOffsets, // length nRes + 1
    const float *resCtrX, const float *resCtrY, const float *resCtrZ,
    const float *resRad,
    const float *resSumX, const float *resSumY, const float *resSumZ,
    const float *resCount,
    size_t nRes,
    const float *posesXYZ, // flat [nPoses * nLig * 3]
    size_t nPoses,
    size_t nLig,
    float *outPriors
);

/// Flat CSR 3D spatial grid + 4-wide NEON DBSCAN clustering for 3D points.
/// Writes labels[i] (-1 for noise, >= 0 for cluster ID) and returns number of clusters.
int32_t druse_neon_dbscan_3d(
    const float *ptsXYZ,
    size_t strideFloats,
    size_t count,
    float eps,
    int32_t minPts,
    int32_t *outLabels
);

/// 4-wide NEON pocket water H-bond & heavy-neighbor count analysis.
void druse_neon_water_pocket_stats(
    const float *wx, const float *wy, const float *wz, size_t nWaters,
    const float *polX, const float *polY, const float *polZ, size_t nPolar,
    const float *hvyX, const float *hvyY, const float *hvyZ, size_t nHeavy,
    int32_t *outHBonds,
    int32_t *outNeighbors
);

// ============================================================================
// Module 4: FASPR Sidechain Packing (DEE Goldstein/Split, Edge Decomp, VDW)
// ============================================================================

/// Run one Goldstein DEE pass over `nSites` active sites with CSR neighbor tables.
/// selfData: flat self energies indexed by selfOffsets[i] + r (modified in place: DEAD_MARK = 1e9f).
/// nbOffsets[nSites + 1]: CSR range of neighbors for site i.
/// nbSite[nEdges]: neighbor local site index j.
/// pairOffsets[nEdges]: offset into `pairData` of row-major [nrots[i] x nrots[j]] matrix.
/// Returns number of eliminated rotamers.
int32_t druse_neon_faspr_dee_goldstein(
    size_t nSites,
    const int32_t *nrots,
    const int32_t *selfOffsets,
    float *selfData,
    const int32_t *nbOffsets,
    const int32_t *nbSite,
    const int64_t *pairOffsets,
    const float *pairData,
    float deadEnergy,
    float deadMark,
    float deeThreshold
);

/// Run one Split DEE pass over `nSites` active sites with CSR neighbor tables.
/// Returns number of eliminated rotamers.
int32_t druse_neon_faspr_dee_split(
    size_t nSites,
    const int32_t *nrots,
    const int32_t *selfOffsets,
    float *selfData,
    const int32_t *nbOffsets,
    const int32_t *nbSite,
    const int64_t *pairOffsets,
    const float *pairData,
    float deadEnergy,
    float deadMark,
    float deeThreshold
);

/// Compute FASPR edge decomposition test on a single [nM x nN] pair matrix.
/// Only alive rows (selfK[m] <= deadEnergy) and alive cols (selfL[n] <= deadEnergy) are included.
/// If maxdev <= threshold, writes row offsets into outAk[nM], col offsets into outBl[nN], and returns 1.
/// Otherwise returns 0.
int32_t druse_neon_faspr_edge_decomp(
    const float *pairMat,
    int32_t nM,
    int32_t nN,
    const float *selfK,
    const float *selfL,
    float deadEnergy,
    float threshold,
    float *outAk,
    float *outBl
);

/// 4-wide NEON FASPR CHARMM19 LJ 6-12 VDW with H-bond / S-S equilibrium distance overrides.
/// Evaluates sum of pairVDW between atom group A (count nA) and atom group B (count nB).
/// If `onlyOverrideA != 0`, skips atoms in A whose type cannot trigger a distance override.
float druse_neon_faspr_vdw_pair_sum(
    const float *ax, const float *ay, const float *az,
    const float *aRad, const float *aDep, const int32_t *aType, size_t nA,
    const float *bx, const float *by, const float *bz,
    const float *bRad, const float *bDep, const int32_t *bType, size_t nB,
    int32_t onlyOverrideA
);

// ============================================================================
// Module 5: Chemistry (HBondNet, Protonation, LBFGS/Prep, Bonds, EEM/QEq, ExitVector)
// ============================================================================

/// 4-wide NEON pairwise interaction score between two HBondCandidateAtom lists.
/// flags bit 0 = DONOR, bit 1 = ACCEPTOR, bit 2 = HYDROGEN, bit 3 = CHARGED (matching ShaderTypes.h HBNET_FLAG_*).
float druse_neon_hbond_pairwise_score(
    const float *ax, const float *ay, const float *az,
    const float *aRad, const uint32_t *aFlags, const float *aCharge, size_t nA,
    const float *bx, const float *by, const float *bz,
    const float *bRad, const uint32_t *bFlags, const float *bCharge, size_t nB
);

/// Vectorized NEON exhaustive clique search for 1 <= nGroups <= 4.
/// stateCounts[nGroups], vScoreOffsets[nGroups], vScoresData (flat).
/// pairOffsets[nGroups * nGroups]: offset into pairData (or -1 if no edge between ci < cj).
/// Writes best state assignment into outBest[nGroups].
void druse_neon_hbond_exhaustive(
    int32_t nGroups,
    const int32_t *stateCounts,
    const int32_t *vScoreOffsets,
    const float *vScoresData,
    const int32_t *pairOffsets,
    const float *pairData,
    int32_t *outBest
);

/// 4-wide NEON PROPKA burial & desolvation batch over `nSites` centers against `nAtoms` heavy atoms.
/// siteSkipOff[nSites+1] / siteSkipAtoms: indices of own-residue atoms to skip per site.
void druse_neon_propka_desolv_burial(
    const float *ax, const float *ay, const float *az, const float *aVol, size_t nAtoms,
    const float *sx, const float *sy, const float *sz, size_t nSites,
    const int32_t *siteSkipOff, const int32_t *siteSkipAtoms,
    float desolvCutoff, float buriedCutoff, float minDist,
    float *outDesolvVol,
    int32_t *outBuriedStrict,
    int32_t *outBuriedInclusive
);

/// 4x-unrolled ARM64 NEON vector ops for L-BFGS.
float druse_neon_vec_dot(const float *a, const float *b, size_t n);
void  druse_neon_vec_axpy(float alpha, const float *x, float *y, size_t n);
void  druse_neon_vec_sub(const float *a, const float *b, float *out, size_t n);
void  druse_neon_vec_neg(float *a, size_t n);
void  druse_neon_vec_scale(float alpha, float *a, size_t n);
void  druse_neon_vec_add_scaled(const float *x0, float step, const float *d, float *out, size_t n);

/// 4-wide NEON harmonic bond energy & gradient accumulation for PreparationMinimizer.
float druse_neon_harmonic_bonds(
    const float *positionsXYZ,
    const int32_t *atom1, const int32_t *atom2,
    const float *eqLen, const float *kForce,
    size_t nBonds,
    float *inOutGradientXYZ
);

/// Flat CSR 3D uniform grid + 4-wide NEON covalent bond perception (zero sqrt).
/// Writes bond pairs into outA[0..ret-1], outB[0..ret-1] up to maxBonds.
/// Returns total number of perceived bonds (may exceed maxBonds if truncated).
size_t druse_neon_perceive_bonds(
    const float *ax, const float *ay, const float *az, const float *covRad, size_t nAtoms,
    float tolerance, float minDistance,
    int32_t *outA, int32_t *outB, size_t maxBonds
);

/// 4-wide NEON EEM (N+1)x(N+1) column-major matrix assembly.
void druse_neon_eem_matrix(
    const float *x, const float *y, const float *z,
    const float *eta, const float *chi, size_t n,
    float kappa, float totalCharge,
    float *outAColMajor, float *outB
);

/// 4-wide NEON QEq (N+1)x(N+1) column-major matrix assembly (Klopman-Ohno shielding).
void druse_neon_qeq_matrix(
    const float *x, const float *y, const float *z,
    const float *J0, const float *chi, size_t n,
    float coulombConst, float totalCharge,
    float *outAColMajor, float *outB
);

/// 4-wide NEON 7-ray cone clearance measurement for ExitVectorAnalyzer.
float druse_neon_cone_clearance(
    float ox, float oy, float oz,
    const float *rayX, const float *rayY, const float *rayZ, size_t nRays,
    const float *px, const float *py, const float *pz, const float *pMinSep2, size_t nProt,
    const float *lx, const float *ly, const float *lz, size_t nLigFilter,
    float startDist, float maxDist, float step
);

#ifdef __cplusplus
}
#endif

#endif /* DRUSE_NEON_H */
