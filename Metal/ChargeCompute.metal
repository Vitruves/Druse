// SPDX-FileCopyrightText: 2026 Johan H.G. Natter
// SPDX-License-Identifier: Apache-2.0

#include <metal_stdlib>
using namespace metal;

#include "ShaderTypes.h"

// MARK: - EEM Matrix Construction

/// Compute the (N+1)x(N+1) EEM matrix and RHS vector on GPU.
///
/// Matrix layout (row-major):
///   A[i,j] = kappa / r_ij          (i != j, both < N)
///   A[i,i] = eta[i]                (diagonal hardness)
///   A[i,N] = A[N,i] = -1           (Lagrange multiplier)
///   A[N,N] = 0
///   b[i]   = -chi[i]               (i < N)
///   b[N]   = -totalCharge
///
kernel void computeEEMMatrix(
    device const float3 *positions   [[buffer(0)]],
    device const float  *eta         [[buffer(1)]],   // diagonal hardness
    device const float  *chi         [[buffer(2)]],   // electronegativity
    device float        *matrix      [[buffer(3)]],   // (N+1)x(N+1) row-major
    device float        *rhs         [[buffer(4)]],   // (N+1) RHS vector
    constant uint       &atomCount   [[buffer(5)]],
    constant float      &kappa       [[buffer(6)]],
    constant float      &totalCharge [[buffer(7)]],
    uint2 tid [[thread_position_in_grid]],
    uint2 lid [[thread_position_in_threadgroup]])
{
    uint i = tid.y;
    uint j = tid.x;
    uint dim = atomCount + 1;

    // Cooperatively load row/column atom positions once per 16x16 tile (16x fewer global reads).
    threadgroup float3 tgPosI[16];
    threadgroup float3 tgPosJ[16];
    if (lid.x == 0u && lid.y < 16u && i < atomCount) tgPosI[lid.y] = positions[i];
    if (lid.y == 0u && lid.x < 16u && j < atomCount) tgPosJ[lid.x] = positions[j];
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (i >= dim || j >= dim) return;

    uint idx = i * dim + j;

    if (i < atomCount && j < atomCount) {
        if (i == j) {
            matrix[idx] = eta[i];
            rhs[i] = -chi[i];
        } else {
            float3 pi = (lid.y < 16u) ? tgPosI[lid.y] : positions[i];
            float3 pj = (lid.x < 16u) ? tgPosJ[lid.x] : positions[j];
            float r2 = max(distance_squared(pi, pj), 0.01f);
            matrix[idx] = kappa * rsqrt(r2);
        }
    } else if (i == atomCount && j < atomCount) {
        matrix[idx] = -1.0f;
        if (j == 0) {
            rhs[atomCount] = -totalCharge;
        }
    } else if (i < atomCount && j == atomCount) {
        matrix[idx] = -1.0f;
    } else {
        matrix[idx] = 0.0f;
    }
}

// MARK: - QEq Matrix Construction

/// Compute the (N+1)x(N+1) QEq matrix with shielded Coulomb interactions.
///
/// Off-diagonal (Klopman–Ohno shielded Coulomb; Klopman, JACS 1964, 86, 4550):
///   J_ij = k / sqrt(r_ij^2 + a_ij^2),  a_ij = k * (1/(2*J_i) + 1/(2*J_j))  [Å]
///   with k = e^2/(4*pi*eps0) = 14.3996 eV*Å. Must match QEqChargeCalculator.solveCPU.
/// Diagonal: J_ii = J0[i] (idempotential / self-Coulomb)
///
kernel void computeQEqMatrix(
    device const float3 *positions   [[buffer(0)]],
    device const float  *J0          [[buffer(1)]],   // idempotential per atom
    device const float  *chi         [[buffer(2)]],   // electronegativity
    device float        *matrix      [[buffer(3)]],   // (N+1)x(N+1)
    device float        *rhs         [[buffer(4)]],
    constant uint       &atomCount   [[buffer(5)]],
    constant float      &totalCharge [[buffer(6)]],
    uint2 tid [[thread_position_in_grid]],
    uint2 lid [[thread_position_in_threadgroup]])
{
    uint i = tid.y;
    uint j = tid.x;
    uint dim = atomCount + 1;
    const float k = 14.3996f;

    // Cooperatively load positions and pre-divided 0.5*k/J0 once per 16x16 tile (16x fewer global reads & divs).
    threadgroup float3 tgPosI[16];
    threadgroup float3 tgPosJ[16];
    threadgroup float  tgHalfA_I[16];
    threadgroup float  tgHalfA_J[16];
    if (lid.x == 0u && lid.y < 16u && i < atomCount) {
        tgPosI[lid.y] = positions[i];
        tgHalfA_I[lid.y] = (0.5f * k) / J0[i];
    }
    if (lid.y == 0u && lid.x < 16u && j < atomCount) {
        tgPosJ[lid.x] = positions[j];
        tgHalfA_J[lid.x] = (0.5f * k) / J0[j];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (i >= dim || j >= dim) return;

    uint idx = i * dim + j;

    if (i < atomCount && j < atomCount) {
        if (i == j) {
            matrix[idx] = J0[i];
            rhs[i] = -chi[i];
        } else {
            float3 pi = (lid.y < 16u) ? tgPosI[lid.y] : positions[i];
            float3 pj = (lid.x < 16u) ? tgPosJ[lid.x] : positions[j];
            float r2 = distance_squared(pi, pj);
            float a = ((lid.y < 16u) ? tgHalfA_I[lid.y] : ((0.5f * k) / J0[i]))
                    + ((lid.x < 16u) ? tgHalfA_J[lid.x] : ((0.5f * k) / J0[j]));
            matrix[idx] = k * rsqrt(r2 + a * a);
        }
    } else if (i == atomCount && j < atomCount) {
        matrix[idx] = -1.0f;
        if (j == 0) {
            rhs[atomCount] = -totalCharge;
        }
    } else if (i < atomCount && j == atomCount) {
        matrix[idx] = -1.0f;
    } else {
        matrix[idx] = 0.0f;
    }
}

// MARK: - Gasteiger-Marsili Iterative Charge Equilibration

/// Pass 1 of each Gasteiger iteration: compute orbital electronegativity chi_i = a_i + b_i*q_i + c_i*q_i^2.
kernel void computeGasteigerChi(
    device const GasteigerAtomParams *atomParams [[buffer(0)]],
    device const float               *charges    [[buffer(1)]],
    device float                     *chiOut     [[buffer(2)]],
    constant GasteigerStepParams     &step       [[buffer(3)]],
    uint tid [[thread_position_in_grid]]
) {
    if (tid >= step.numAtoms) return;
    GasteigerAtomParams p = atomParams[tid];
    float q = charges[tid];
    chiOut[tid] = fma(fma(p.c, q, p.b), q, p.a);
}

/// Pass 2 of each Gasteiger iteration: accumulate damped charge transfer across covalent bonds
/// (plus any implicit H virtual neighbors) and update per-atom partial charges in-place.
kernel void applyGasteigerTransfer(
    device const GasteigerAtomParams *atomParams [[buffer(0)]],
    device const uint32_t            *nbrIndices [[buffer(1)]],
    device const float               *chi        [[buffer(2)]],
    device float                     *charges    [[buffer(3)]],
    device float                     *hCharges   [[buffer(4)]],
    constant GasteigerStepParams     &step       [[buffer(5)]],
    uint tid [[thread_position_in_grid]]
) {
    if (tid >= step.numAtoms) return;
    GasteigerAtomParams p = atomParams[tid];
    if (p.ionX == 0.0f) return;

    float chiI = chi[tid];
    float ionI = p.ionX;
    float dq = 0.0f;

    uint start = p.nbrStart;
    uint end = start + p.nbrCount;
    for (uint e = start; e < end; e++) {
        uint j = nbrIndices[e];
        float ionJ = atomParams[j].ionX;
        if (ionJ == 0.0f) continue;
        float chiJ = chi[j];
        float denom = (chiJ > chiI) ? ionI : ionJ;
        dq += (chiJ - chiI) / denom;
    }

    if (p.implicitH > 0u) {
        float qH = hCharges[tid];
        float chiH = fma(fma(-0.56f, qH, 6.24f), qH, 7.17f);
        float denom = (chiH > chiI) ? ionI : 20.02f;
        float deltaH = (chiH - chiI) / denom;
        dq += float(p.implicitH) * deltaH;
        hCharges[tid] = qH - deltaH * step.damp;
    }

    charges[tid] += dq * step.damp;
}

/// Finalize pass: fold implicit H charge share into the parent heavy atom charge
/// (matching RDKit's _GasteigerCharge + _GasteigerHCharge).
kernel void finalizeGasteigerCharges(
    device const GasteigerAtomParams *atomParams [[buffer(0)]],
    device float                     *charges    [[buffer(1)]],
    device const float               *hCharges   [[buffer(2)]],
    constant GasteigerStepParams     &step       [[buffer(3)]],
    uint tid [[thread_position_in_grid]]
) {
    if (tid >= step.numAtoms) return;
    uint impH = atomParams[tid].implicitH;
    if (impH > 0u) {
        charges[tid] += float(impH) * hCharges[tid];
    }
}
