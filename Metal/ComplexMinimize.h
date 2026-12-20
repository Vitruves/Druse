// SPDX-FileCopyrightText: 2026 Johan H.G. Natter
// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <simd/simd.h>
#ifndef __METAL_VERSION__
#include <stdint.h>
#endif

#define COMPLEX_ATOM_LIGAND   (1u << 0)
#define COMPLEX_ATOM_MOBILE   (1u << 1)
#define COMPLEX_ATOM_BACKBONE (1u << 2)
#define COMPLEX_ATOM_WATER    (1u << 3)

struct ComplexAtomGPU {
    simd_float3 refPos;      // initial coordinates (Å)
    float       charge;      // partial charge (e)
    float       sigma;       // LJ sigma (Å)
    float       epsilon;     // LJ epsilon (kcal/mol)
    float       bornRadius;  // intrinsic mbondi2 radius (Å)
    float       bornScale;   // HCT descreening scale factor
    float       vdwRadius;   // Bondi / mbondi2 radius for SA (Å)
    float       tetherK;     // harmonic positional restraint (kcal/mol/Å²), 0 = free
    uint32_t    flags;       // COMPLEX_ATOM_*
    float       invMass;     // 1 / atomic mass (1/Da), 0 for frozen atoms
};

struct ComplexBondGPU {
    uint32_t a;
    uint32_t b;
    float    length;         // equilibrium bond length (Å)
    float    k;              // harmonic constant (kcal/mol/Å²)
};

struct ComplexAngleGPU {
    uint32_t i;
    uint32_t j;              // central atom
    uint32_t k;
    float    theta0;         // equilibrium angle (rad)
    float    forceK;         // harmonic constant (kcal/mol/rad²)
    uint32_t _pad0;
};

struct ComplexTorsionGPU {
    uint32_t i;
    uint32_t j;
    uint32_t k;
    uint32_t l;
    float    v;              // barrier half-height (kcal/mol)
    float    phase;          // phase (rad)
    float    periodicity;    // integer periodicity as float (1, 2, 3, ...)
    float    _pad0;
};

struct ComplexExclusionPairGPU {
    uint32_t partner;
    float    ljScale;        // 0 = 1-2/1-3 excluded, 0.5 = protein 1-4, 1.0 = MMFF 1-4
    float    elecScale;      // 0 = 1-2/1-3 excluded, 0.8333 = protein 1-4, 0.75 = MMFF 1-4
    uint32_t _pad0;
};

struct ComplexMinParamsGPU {
    uint32_t numAtoms;
    uint32_t numLigandAtoms;
    uint32_t numBonds;
    uint32_t numAngles;
    uint32_t numTorsions;
    uint32_t maxIterations;
    uint32_t useGBSA;        // 1 = OBC-II GBSA enabled, 0 = vacuum
    uint32_t subsetMode;     // 0 = full complex, 1 = receptor only, 2 = ligand only
    float    epsIn;          // interior dielectric (default 1.0)
    float    epsOut;         // solvent dielectric (default 78.5)
    float    saGamma;        // apolar surface tension (kcal/mol/Å², default 0.00542)
    float    cutoff;         // non-bonded cutoff (Å, default 12.0)
};

struct ComplexEnergyResultGPU {
    uint32_t status;         // 0 = ok, 1 = maxIter, 2 = invalid
    uint32_t iterations;
    float    totalEnergy;
    float    bondEnergy;
    float    angleEnergy;
    float    torsionEnergy;
    float    tetherEnergy;
    float    vdwEnergy;
    float    elecEnergy;
    float    gbEnergy;
    float    saEnergy;
    float    gradNorm;
};

struct ComplexMDParamsGPU {
    uint32_t numAtoms;
    uint32_t numMobileAtoms; // mobile atoms occupy contiguous indices [0 ..< numMobileAtoms]
    uint32_t numLigandAtoms; // ligand atoms occupy [0 ..< numLigandAtoms]
    uint32_t numBonds;
    uint32_t numAngles;
    uint32_t numTorsions;
    uint32_t useGBSA;        // 1 = OBC-II GBSA, 0 = fast implicit (epsIn)
    uint32_t stepIndex;      // monotonic step counter for stateless RNG
    uint32_t rngSeed;        // deterministic RNG seed
    uint32_t computeEnergy;  // 1 on frame-sampling step, 0 on inner steps
    uint32_t doKickB;        // 1 to apply second BAOAB half-kick in combine kernel, 0 on initial eval
    uint32_t _pad0;
    float    epsIn;          // 1.0 for GBSA, 4.0 for fast implicit
    float    epsOut;         // 78.5
    float    saGamma;        // 0.00542 kcal/mol/Å²
    float    cutoff;         // non-bonded cutoff (Å, default 10.0)
    float    dtPs;           // timestep (ps, e.g. 0.0025)
    float    c1;             // exp(-gamma * dt)
    float    kBT;            // R * T in Da * (Å/ps)^2 = 0.83144626 * T
    float    maxForce;       // gradient magnitude clamp (kcal/mol/Å) for float32 safety
};
