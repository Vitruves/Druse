// SPDX-License-Identifier: Apache-2.0
#pragma once
#define MMFF_MAX_ATOMS 128

// Compact shared layout. Atom indices refer to the hydrogen-complete
// conformer. Lengths are in Å, angles in radians and energies in kcal/mol.
struct MMFFCounts {
    unsigned atoms, bonds, angles, torsions, bends, pairs, iterations;
};
struct MMFFBond {
    unsigned short a, b;
    float length, k;
};
struct MMFFAngle {
    unsigned short i, j, k, linear;
    float target, stiffness, r1, r2, stretch1, stretch2;
};
struct MMFFTorsion {
    unsigned short i, j, k, l;
    float v1, v2, v3;
};
struct MMFFBend {
    unsigned short i, j, k, l;
    float stiffness;
};
struct MMFFPair {
    unsigned short i, j;
    float radius, epsilon, electrostatic;
};
