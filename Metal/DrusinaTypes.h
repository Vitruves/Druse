// SPDX-FileCopyrightText: 2026 Johan H.G. Natter
// SPDX-License-Identifier: Apache-2.0

#ifndef DRUSINA_TYPES_H
#define DRUSINA_TYPES_H

// Included from Metal/ShaderTypes.h (which already pulls in <simd/simd.h> / Metal types).

// ============================================================================
// MARK: - Drusina v3 GPU Types (Literature-Calibrated Physics Engine)
// ============================================================================

// Per-pocket-protein-atom flags for Drusina v3 directional H-bonds & metals
#define DRUSINA_PROT_HAS_DONOR_GEOM   (1u << 0)
#define DRUSINA_PROT_HAS_ACC_GEOM     (1u << 1)
#define DRUSINA_PROT_IS_METAL         (1u << 2)
#define DRUSINA_PROT_HAS_METAL_TZ     (1u << 3)
#define DRUSINA_PROT_HAS_DONOR_VEC1   (1u << 4)
#define DRUSINA_PROT_HAS_ACC_PLANE    (1u << 5)
#define DRUSINA_PROT_IS_UNSAT_DONOR   (1u << 6)
#define DRUSINA_PROT_DONOR_KIND_SHIFT 8u   // 0=fixed H/bisector, 1=planar NH2, 2=rotatable sp3
#define DRUSINA_PROT_DONOR_KIND_MASK  3u
#define DRUSINA_PROT_ACC_KIND_SHIFT   10u  // 0=sp2 carbonyl/carb, 1=sp3 OH, 2=sp2 ring N
#define DRUSINA_PROT_ACC_KIND_MASK    3u

// 96 bytes, 16-byte aligned. Parallel to pocketProteinAtoms (~300-800 pocket atoms).
struct DrusinaProteinAtomV3 {
    simd_float3 position;
    float       vinardoRadius;   // C_aliph=2.0, C_arom=1.9, N=1.7, O=1.6, S=2.0, ...
    simd_float3 donorVec0;       // unit D->H (kind 0) or C->D axis (kind 1/2)
    float       donorStrength;   // Bissantz Table 1 / Labute Hückel epsilon_don
    simd_float3 donorVec1;       // 2nd unit D->H (if HAS_DONOR_VEC1), planar normal (kind 1), or metal TZ vector
    float       metalOptDist;    // Zn/Cu=2.05, Fe/Co/Ni=2.08, Mg=2.13, Mn=2.20, Ca=2.46
    simd_float3 accAxis;         // unit A->C vector
    float       accStrength;     // Bissantz Table 1 / Labute Hückel epsilon_acc
    simd_float3 accPlaneNormal;  // unit plane normal for sp2 C=O / COO-
    uint32_t    flags;           // DRUSINA_PROT_*
    int32_t     vinaType;        // VinaAtomType enum
    float       charge;          // heavy-summed partial charge for Labute nonlinear electrostatics
    uint32_t    _pad1;
    uint32_t    _pad2;
};

// Per-ligand-atom flags for Drusina v3 (<= 128 atoms)
#define DRUSINA_LIG_HAS_DONOR_GEOM    (1u << 0)
#define DRUSINA_LIG_HAS_ACC_GEOM      (1u << 1)
#define DRUSINA_LIG_IS_SULFONYL_O     (1u << 2)
#define DRUSINA_LIG_IS_POLAR_DONOR    (1u << 3)
#define DRUSINA_LIG_IS_POLAR_ACC_ONLY (1u << 4)
#define DRUSINA_LIG_IS_AROMATIC       (1u << 5)
#define DRUSINA_LIG_IS_SULFONYL_S     (1u << 6)
#define DRUSINA_LIG_IS_SULFONAMIDE_N  (1u << 7)
#define DRUSINA_LIG_DONOR_KIND_SHIFT  8u   // 0=planar NH bisector, 1=planar NH2, 2=sp3 cone
#define DRUSINA_LIG_DONOR_KIND_MASK   3u
#define DRUSINA_LIG_ACC_KIND_SHIFT    10u  // 0=sp2 C=O, 1=sp3 OH/ether, 2=sp2 ring N / nitrile
#define DRUSINA_LIG_ACC_KIND_MASK     3u

struct DrusinaLigandAtomV3 {
    float       vinardoRadius;
    float       donorStrength;
    float       accStrength;
    uint32_t    flags;
    int32_t     nbr0;            // first bonded heavy atom index (-1 if none)
    int32_t     nbr1;            // second bonded heavy atom index (-1 if none)
    int32_t     formalCharge;
    int32_t     vinaType;
};

// Protein amide with dipole + carbonyl C/O positions (Harder 2013 amide-pi + Bissantz C-F...C=O)
struct DrusinaAmideV3 {
    simd_float3 centroid;
    float       _pad0;
    simd_float3 normal;
    float       _pad1;
    simd_float3 dipole;          // unit N -> O
    float       _pad2;
    simd_float3 carbonylC;       // C position for orthogonal C-F...C=O
    float       _pad3;
    simd_float3 carbonylO;       // O position to exclude F...O clash
    float       _pad4;
};

// Donald 2011 salt bridge group: individual heavy N/O atoms (up to 3 for Arg) + plane normal + burial
struct DrusinaSaltBridgeGroupV3 {
    simd_float3 atom0;
    float       burialFactor;
    simd_float3 atom1;
    int32_t     chargeSign;      // +1 or -1
    simd_float3 atom2;
    int32_t     numAtoms;        // 1 (Lys), 2 (Asp/Glu/His), 3 (Arg)
    simd_float3 planeNormal;
    int32_t     hasPlane;        // 1 for Arg/Asp/Glu, 0 for Lys/His
};

// Ligand aromatic ring with N-heteroatom count (Harder 2013 & Togo 2023)
struct DrusinaLigandRingV3 {
    int32_t     atomIndices[6];
    int32_t     numAtoms;
    int32_t     numNitrogen;
};

// Compact pocket metal entry (typically 0-2 atoms)
struct DrusinaMetalV3 {
    simd_float3 position;
    float       optDist;
    simd_float3 tzVec;           // vacant tetrahedral site vector (AutoDock4Zn)
    int32_t     hasTZ;
};

// Fluorine-carbon pair for Bissantz 2010 orthogonal multipolar C-F...C=O
struct DrusinaFluorineV3 {
    int32_t     fluorineIndex;
    int32_t     carbonIndex;
};

// Pure physical-chemistry ligand torsion preference (Schärfer 2013 / Bissantz 2010)
// kind: 0 = sp3-sp3 3-fold eclipsed (0.5*(1+cos 3phi)), 1 = conjugated Ar-X 2-fold (0.5*(1-cos 2phi)),
//       2 = amide/ester 2-fold planarity (0.5*(1-cos 2phi))
struct DrusinaTorsionV3 {
    int32_t     atom0;
    int32_t     atom1;
    int32_t     atom2;
    int32_t     atom3;
    int32_t     kind;
    float       weight;
    uint32_t    _pad0;
    uint32_t    _pad1;
};

// Heavy-atom 1-4 steric clash pair (excluded from Vina's 1-5+ intramolecular list)
struct Drusina14PairV3 {
    int32_t     atom0;
    int32_t     atom1;
    float       rCut;
    float       _pad;
};

// Drusina v4 scoring parameters (calibrated on CASF-2016 + literature)
struct DrusinaV3Params {
    uint32_t    numPocketProteinAtoms;
    uint32_t    numMetals;
    uint32_t    numProteinRings;
    uint32_t    numLigandRings;
    uint32_t    numAmides;
    uint32_t    numSaltBridgeGroups;
    uint32_t    numHalogens;
    uint32_t    numFluorines;
    float       vinardoBlend;         // 0.30 (70% Vina + 30% Vinardo)
    float       gridDirHBFloor;       // 0.30 (grid: 0.30 + 0.70*p_ang*p_str)
    float       explicitDirHBFloor;   // 0.00 (explicit: 100% FullDirHB)
    float       wMetal;               // 0.70 (explicit best + 0.35*2nd)
    float       wMetalGrid;           // 1.15 (grid coordination well depth)
    float       wOORepulsion;         // 0.12 (acceptor-acceptor lone-pair repulsion)
    float       wDesolvDonor;         // 0.35 (buried unsatisfied polar donor)
    float       wDesolvAcceptor;      // 0.08 (buried unsatisfied polar acceptor, excl sulfonyl O)
    float       wPiPi;                // -0.12 (parallel-displaced + heteroarene N)
    float       wAmidePi;             // -0.15 (Harder 2013 dipole-aligned)
    float       wSaltBridge;          // -0.18 (Donald 2011 heavy-atom + coplanar + bidentate)
    float       wHalogen;             // -0.25 (Cl/Br/I I>Br>Cl + orthogonal C-F...C=O)
    float       wCHPi;                // -0.08 (aliphatic CH-pi)
    uint32_t    useRepulsiveOnlyIntra;// 1 = asymmetric damped intra (0.30x when <0, 1.0x when >0)
    float       wHBExposed;           // 0.55 (Glide XP / Williams 2013 exposed surface H-bond weight)
    float       wHBBuried;            // 1.85 (deeply enclosed concave pocket H-bond weight)
    float       wHydroEncl;           // 0.08 (hydrophobic concave enclosure reward per atom)
    float       wSurfaceDangling;     // 0.50 (solvent-exposed dangling-atom fraction penalty)
    float       wSulfurPi;            // -0.25 (Bissantz 2010 sulfur-pi stacking)
    float       wClash14;             // 1.50 (1-4 heavy-atom steric repulsion)
    float       nonHBScale;           // 0.85 (balances non-specific gauss1/gauss2 vs directional chemistry)
    uint32_t    numTorsionsV3;
    uint32_t    numPairs14;
    uint32_t    _pad0;
};

#endif /* DRUSINA_TYPES_H */
