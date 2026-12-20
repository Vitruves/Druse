// SPDX-License-Identifier: Apache-2.0
#pragma once
#include <algorithm>

inline double estimateBondForceConstant(int atomicNum1, int atomicNum2) {
    // Approximate harmonic bond force constants (kJ/mol/nm²)
    // Based on AMBER ff14SB typical values for protein bonds.
    // These don't need to be exact — they just prevent bond stretching
    // during the small displacements of pocket refinement.
    int minZ = std::min(atomicNum1, atomicNum2);
    int maxZ = std::max(atomicNum1, atomicNum2);

    if (minZ == 6 && maxZ == 6)   return 259408;   // C-C  (~310 kcal/mol/Å²)
    if (minZ == 6 && maxZ == 7)   return 282001;   // C-N  (~337 kcal/mol/Å²)
    if (minZ == 6 && maxZ == 8)   return 301248;   // C-O  (~360 kcal/mol/Å²)
    if (minZ == 6 && maxZ == 16)  return 198320;   // C-S  (~237 kcal/mol/Å²)
    if (minZ == 7 && maxZ == 7)   return 282001;   // N-N
    if (minZ == 7 && maxZ == 8)   return 301248;   // N-O
    if (minZ == 8 && maxZ == 15)  return 230120;   // O-P
    if (minZ == 8 && maxZ == 16)  return 230120;   // O-S
    if (minZ == 16 && maxZ == 16) return 166000;    // S-S  (disulfide)
    return 250000;  // general fallback (~300 kcal/mol/Å²)
}
