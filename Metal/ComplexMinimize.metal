// SPDX-FileCopyrightText: 2026 Johan H.G. Natter
// SPDX-License-Identifier: Apache-2.0

#include <metal_stdlib>
#include "ComplexMinimize.h"
using namespace metal;

// ============================================================================
// MARK: - Constants (AMBER/OBC-II GBSA & MMFF94/AMBER Nonbonded)
// ============================================================================

constant float kCoulombKcalA = 332.063713f; // e^2 / (4 pi eps0) in kcal·Å/mol
constant float kOBCAlpha     = 1.0f;
constant float kOBCBeta      = 0.8f;
constant float kOBCGamma     = 4.85f;
constant float kOBCOffset    = 0.09f;       // dielectric offset (Å)
constant float kProbeWater   = 1.4f;        // solvent probe radius (Å)
constant float kFourPi       = 12.566370614f;

// Subset helper: returns true if atom belongs to the requested thermodynamic state.
static inline bool atomInSubset(uint idx, uint numLig, uint subsetMode) {
    if (subsetMode == 0u) return true;
    if (subsetMode == 1u) return idx >= numLig; // receptor only
    return idx < numLig;                        // ligand only
}

// Binary search in sorted CSR exclusion list for atom i.
static inline void lookupExclusion(
    uint i, uint j,
    device const uint *exclOffsets,
    device const ComplexExclusionPairGPU *exclPairs,
    thread float &ljScale,
    thread float &elecScale)
{
    uint lo = exclOffsets[i];
    uint hi = exclOffsets[i + 1u];
    while (lo < hi) {
        uint mid = (lo + hi) >> 1u;
        uint p = exclPairs[mid].partner;
        if (p == j) {
            ljScale = exclPairs[mid].ljScale;
            elecScale = exclPairs[mid].elecScale;
            return;
        }
        if (p < j) lo = mid + 1u;
        else hi = mid;
    }
    ljScale = 1.0f;
    elecScale = 1.0f;
}

// ============================================================================
// MARK: - Pass 1: OBC-II Effective Born Radii (Analytical HCT Integral)
// ============================================================================

// Evaluates ONLY the HCT pairwise descreening integral H_ij (no derivative work, single log).
// rho_i = R_i - offset, sr_j = scale_j * (R_j - offset).
static inline float hctIntegral(float r, float rhoI, float srJ) {
    float uVal = r + srJ;
    if (uVal <= rhoI || r < 1e-4f) return 0.0f;
    float lVal = max(rhoI, r - srJ);
    if (lVal >= uVal) return 0.0f;
    float invR = 1.0f / r;
    float invL = 1.0f / lVal;
    float invU = 1.0f / uVal;
    float invL2 = invL * invL;
    float invU2 = invU * invU;
    float srJ2 = srJ * srJ;

    float term1 = invL - invU;
    float term2 = 0.25f * (r - srJ2 * invR) * (invU2 - invL2);
    float term3 = 0.5f * invR * log(lVal * invU);
    return 0.5f * (term1 + term2 + term3);
}

// Evaluates ONLY dH_ij / dr (no H work, single log).
static inline float hctDeriv(float r, float rhoI, float srJ) {
    float uVal = r + srJ;
    if (uVal <= rhoI || r < 1e-4f) return 0.0f;
    float rMinus = r - srJ;
    float lVal = max(rhoI, rMinus);
    if (lVal >= uVal) return 0.0f;
    float invR = 1.0f / r;
    float invR2 = invR * invR;
    float invL = 1.0f / lVal;
    float invU = 1.0f / uVal;
    float invL2 = invL * invL;
    float invU2 = invU * invU;
    float srJ2 = srJ * srJ;

    float dLdr = (r >= rhoI + srJ && rMinus > rhoI) ? 1.0f : 0.0f;
    float dTerm1 = -dLdr * invL2 + invU2;
    float coeff  = 0.25f * (r - srJ2 * invR);
    float dCoeff = 0.25f * (1.0f + srJ2 * invR2);
    float dTerm2 = dCoeff * (invU2 - invL2) + coeff * (-2.0f * invU2 * invU + 2.0f * dLdr * invL2 * invL);
    float dTerm3 = -0.5f * invR2 * log(lVal * invU) + 0.5f * invR * (dLdr * invL - invU);
    return 0.5f * (dTerm1 + dTerm2 + dTerm3);
}

constant uint kCMTile = 64u;

kernel void computeBornRadiiKernel(
    device const float4 *positions          [[buffer(0)]],
    device const ComplexAtomGPU *atoms      [[buffer(1)]],
    constant ComplexMinParamsGPU &params    [[buffer(2)]],
    device float *bornRadiiOut              [[buffer(3)]],
    device float *obcChainFactorOut         [[buffer(4)]], // dR_i / dI_i = R_i^2 * (rho_i / R_vdw) * sech^2(...) * (...)
    uint i                                  [[thread_position_in_grid]],
    uint lid                                [[thread_index_in_threadgroup]],
    uint tgWidth                            [[threads_per_threadgroup]])
{
    uint n = params.numAtoms;
    if (params.useGBSA == 0u) {
        if (i < n) {
            bornRadiiOut[i] = max(atoms[i].bornRadius, 1.0f);
            obcChainFactorOut[i] = 0.0f;
        }
        return;
    }
    bool active = (i < n) && atomInSubset(i, params.numLigandAtoms, params.subsetMode);
    if (i < n && !active) {
        bornRadiiOut[i] = max(atoms[i].bornRadius, 1.0f);
        obcChainFactorOut[i] = 0.0f;
    }

    float3 pi = active ? positions[i].xyz : float3(0.0f);
    float rVdwI = active ? max(atoms[i].bornRadius, 1.0f) : 1.0f;
    float rhoI = max(rVdwI - kOBCOffset, 0.5f);
    float cutoff2 = params.cutoff * params.cutoff;

    uint jStart = (params.subsetMode == 1u) ? params.numLigandAtoms : 0u;
    uint jEnd   = (params.subsetMode == 2u) ? params.numLigandAtoms : n;
    uint tileSpan = min(tgWidth, kCMTile);

    threadgroup float3 tgPos[kCMTile];
    threadgroup float  tgSr[kCMTile];

    float I = 0.0f;
    for (uint base = jStart; base < jEnd; base += tileSpan) {
        uint count = min(tileSpan, jEnd - base);
        if (lid < count) {
            uint j = base + lid;
            tgPos[lid] = positions[j].xyz;
            float rhoJ = max(atoms[j].bornRadius - kOBCOffset, 0.5f);
            tgSr[lid] = atoms[j].bornScale * rhoJ;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (active) {
            for (uint k = 0; k < count; ++k) {
                uint j = base + k;
                if (j == i) continue;
                float3 d = tgPos[k] - pi;
                float r2 = dot(d, d);
                if (r2 >= cutoff2 || r2 < 1e-8f) continue;
                I += hctIntegral(sqrt(r2), rhoI, tgSr[k]);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (!active) return;

    float psi = rhoI * I;
    float psi2 = psi * psi;
    float poly = kOBCAlpha * psi - kOBCBeta * psi2 + kOBCGamma * psi2 * psi;
    float polyClamped = clamp(poly, -12.0f, 12.0f);
    float th = tanh(polyClamped);
    float invR = (1.0f / rhoI) - (th / rVdwI);
    invR = max(invR, 1.0f / 30.0f); // cap effective Born radius at 30 Å for numerical safety
    float R = 1.0f / invR;

    // Exact chain factor dR_i / dI_i:
    float sech2 = max(1.0f - th * th, 0.0f);
    float dPoly = kOBCAlpha - 2.0f * kOBCBeta * psi + 3.0f * kOBCGamma * psi2;
    float dRdI = (R * R) * (rhoI / rVdwI) * sech2 * dPoly;
    if (invR <= (1.0f / 30.0f) + 1e-6f) dRdI = 0.0f;

    bornRadiiOut[i] = R;
    obcChainFactorOut[i] = dRdI;
}

// ============================================================================
// MARK: - Pass 2: Pairwise Non-Bonded (LJ + Coulomb + GB + SA) & Forces
// ============================================================================

kernel void evaluateNonbondedAndGBKernel(
    device const float4 *positions                 [[buffer(0)]],
    device const ComplexAtomGPU *atoms             [[buffer(1)]],
    device const uint *exclOffsets                 [[buffer(2)]],
    device const ComplexExclusionPairGPU *exclPairs [[buffer(3)]],
    device const float *bornRadii                  [[buffer(4)]],
    constant ComplexMinParamsGPU &params           [[buffer(5)]],
    device float4 *gradOut                         [[buffer(6)]], // xyz = direct dE/dr_i, w = dE/dR_i
    device float4 *energyOut                       [[buffer(7)]], // x=vdw, y=elec, z=gb, w=sa
    uint i                                         [[thread_position_in_grid]],
    uint lid                                       [[thread_index_in_threadgroup]],
    uint tgWidth                                   [[threads_per_threadgroup]])
{
    uint n = params.numAtoms;
    bool active = (i < n) && atomInSubset(i, params.numLigandAtoms, params.subsetMode);
    if (i < n && !active) {
        gradOut[i] = float4(0.0f);
        energyOut[i] = float4(0.0f);
    }

    float3 pi = active ? positions[i].xyz : float3(0.0f);
    float chargeI = active ? atoms[i].charge : 0.0f;
    float sigmaI  = active ? atoms[i].sigma : 0.0f;
    float sqrtEpsI = active ? sqrt(max(atoms[i].epsilon, 0.0f)) : 0.0f;
    float vdwRadI = active ? atoms[i].vdwRadius : 0.0f;
    float Ri = active ? bornRadii[i] : 1.0f;
    float cutoff2 = params.cutoff * params.cutoff;
    float invEpsIn = 1.0f / max(params.epsIn, 1.0f);
    float gbPref = (params.useGBSA != 0u)
        ? (-0.5f * kCoulombKcalA * (invEpsIn - (1.0f / max(params.epsOut, 1.0f))))
        : 0.0f;

    float3 gradI = float3(0.0f);
    float dEdRi = 0.0f;
    float eVdw = 0.0f;
    float eElec = 0.0f;
    float eGB = 0.0f;
    float eSA = 0.0f;

    // Self GB term + ACE-style analytical SA term
    if (active && params.useGBSA != 0u) {
        float qi2 = chargeI * chargeI;
        eGB += gbPref * (qi2 / Ri);
        dEdRi += -gbPref * (qi2 / (Ri * Ri));

        float rSolv = vdwRadI + kProbeWater;
        float ratio = vdwRadI / Ri;
        float ratio2 = ratio * ratio;
        float ratio6 = ratio2 * ratio2 * ratio2;
        float saCoeff = params.saGamma * kFourPi * rSolv * rSolv;
        eSA = saCoeff * ratio6;
        dEdRi += -6.0f * saCoeff * ratio6 / Ri;
    }

    uint jStart = (params.subsetMode == 1u) ? params.numLigandAtoms : 0u;
    uint jEnd   = (params.subsetMode == 2u) ? params.numLigandAtoms : n;
    uint tileSpan = min(tgWidth, kCMTile);

    threadgroup float3 tgPos[kCMTile];
    threadgroup float4 tgParams[kCMTile]; // x=charge, y=sigma, z=sqrt(eps), w=bornR

    for (uint base = jStart; base < jEnd; base += tileSpan) {
        uint count = min(tileSpan, jEnd - base);
        if (lid < count) {
            uint j = base + lid;
            ComplexAtomGPU aj = atoms[j];
            tgPos[lid] = positions[j].xyz;
            tgParams[lid] = float4(aj.charge, aj.sigma, sqrt(max(aj.epsilon, 0.0f)), bornRadii[j]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (active) {
            for (uint k = 0; k < count; ++k) {
                uint j = base + k;
                if (j == i) continue;

                float3 d = pi - tgPos[k]; // r_i - r_j
                float r2 = dot(d, d);
                if (r2 >= cutoff2 || r2 < 1e-8f) continue;

                float r = sqrt(r2);
                float invR = 1.0f / r;
                float4 jp = tgParams[k];

                // 1. Lennard-Jones & Direct Coulomb (with 1-2/1-3/1-4 exclusions)
                float ljScale = 1.0f;
                float elecScale = 1.0f;
                lookupExclusion(i, j, exclOffsets, exclPairs, ljScale, elecScale);

                if (ljScale > 0.0f) {
                    float eps = sqrtEpsI * jp.z * ljScale;
                    float sig = 0.5f * (sigmaI + jp.y);
                    if (eps > 1e-8f && sig > 0.1f) {
                        float rMin = 0.65f * sig;
                        if (r >= rMin) {
                            float sr = sig * invR;
                            float sr2 = sr * sr;
                            float sr6 = sr2 * sr2 * sr2;
                            float sr12 = sr6 * sr6;
                            eVdw += 0.5f * (4.0f * eps * (sr12 - sr6));
                            float dEdr = 4.0f * eps * (-12.0f * sr12 + 6.0f * sr6) * invR;
                            gradI += (dEdr * invR) * d;
                        } else {
                            float invRMin = 1.0f / rMin;
                            float sr = sig * invRMin;
                            float sr2 = sr * sr;
                            float sr6 = sr2 * sr2 * sr2;
                            float sr12 = sr6 * sr6;
                            float eWall = 4.0f * eps * (sr12 - sr6);
                            float slope = 4.0f * eps * (-12.0f * sr12 + 6.0f * sr6) * invRMin;
                            eVdw += 0.5f * (eWall + slope * (r - rMin));
                            gradI += (slope * invR) * d;
                        }
                    }
                }

                if (elecScale > 0.0f) {
                    float qij = chargeI * jp.x * elecScale;
                    if (abs(qij) > 1e-9f) {
                        float rEff = max(r, 0.8f);
                        float eC = kCoulombKcalA * qij * invEpsIn / rEff;
                        eElec += 0.5f * eC;
                        if (r >= 0.8f) {
                            float dCdr = -eC * invR;
                            gradI += (dCdr * invR) * d;
                        }
                    }
                }

                // 2. Pairwise GB polar solvation (applies to ALL pairs including 1-2/1-3/1-4)
                if (params.useGBSA != 0u) {
                    float qij = chargeI * jp.x;
                    if (abs(qij) > 1e-9f) {
                        float Rj = jp.w;
                        float RiRj = Ri * Rj;
                        float D = r2 / (4.0f * RiRj);
                        float expD = exp(-D);
                        float fGB2 = r2 + RiRj * expD;
                        float fGB = sqrt(fGB2);
                        float invFGB = 1.0f / fGB;
                        float invFGB3 = invFGB * invFGB * invFGB;

                        eGB += gbPref * qij * invFGB;
                        float dEdrOverR = -2.0f * gbPref * qij * invFGB3 * (1.0f - 0.25f * expD);
                        gradI += dEdrOverR * d;

                        float df2dRi = Rj * expD * (1.0f + D);
                        dEdRi += -gbPref * qij * invFGB3 * df2dRi;
                    }
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (!active) return;
    gradOut[i] = float4(gradI, dEdRi);
    energyOut[i] = float4(eVdw, eElec, eGB, eSA);
}

// ============================================================================
// MARK: - Pass 3: Born Radius Chain-Rule Force Accumulation
// ============================================================================

kernel void accumulateBornChainForceKernel(
    device const float4 *positions       [[buffer(0)]],
    device const ComplexAtomGPU *atoms   [[buffer(1)]],
    device const float *obcChainFactor   [[buffer(2)]],
    constant ComplexMinParamsGPU &params [[buffer(3)]],
    device float4 *gradInOut             [[buffer(4)]], // reads .w (dE/dR), adds chain force to .xyz
    uint i                               [[thread_position_in_grid]],
    uint lid                             [[thread_index_in_threadgroup]],
    uint tgWidth                         [[threads_per_threadgroup]])
{
    uint n = params.numAtoms;
    if (params.useGBSA == 0u) return;
    bool active = (i < n) && atomInSubset(i, params.numLigandAtoms, params.subsetMode);

    float3 pi = active ? positions[i].xyz : float3(0.0f);
    float rhoI = active ? max(atoms[i].bornRadius - kOBCOffset, 0.5f) : 0.5f;
    float srI  = active ? atoms[i].bornScale * rhoI : 0.5f;
    float bi   = active ? (gradInOut[i].w * obcChainFactor[i]) : 0.0f; // dE/dI_i
    float cutoff2 = params.cutoff * params.cutoff;

    uint jStart = (params.subsetMode == 1u) ? params.numLigandAtoms : 0u;
    uint jEnd   = (params.subsetMode == 2u) ? params.numLigandAtoms : n;
    uint tileSpan = min(tgWidth, kCMTile);

    threadgroup float3 tgPos[kCMTile];
    threadgroup float3 tgBorn[kCMTile]; // x=rhoJ, y=srJ, z=bj

    float3 chainGrad = float3(0.0f);
    for (uint base = jStart; base < jEnd; base += tileSpan) {
        uint count = min(tileSpan, jEnd - base);
        if (lid < count) {
            uint j = base + lid;
            float rhoJ = max(atoms[j].bornRadius - kOBCOffset, 0.5f);
            float srJ  = atoms[j].bornScale * rhoJ;
            float bj   = gradInOut[j].w * obcChainFactor[j];
            tgPos[lid] = positions[j].xyz;
            tgBorn[lid] = float3(rhoJ, srJ, bj);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (active) {
            for (uint k = 0; k < count; ++k) {
                uint j = base + k;
                if (j == i) continue;
                float3 d = pi - tgPos[k]; // r_i - r_j
                float r2 = dot(d, d);
                if (r2 >= cutoff2 || r2 < 1e-8f) continue;
                float r = sqrt(r2);
                float invR = 1.0f / r;

                float3 jb = tgBorn[k];
                float dHij = (abs(bi) > 1e-10f) ? hctDeriv(r, rhoI, jb.y) : 0.0f;
                float dHji = (abs(jb.z) > 1e-10f) ? hctDeriv(r, jb.x, srI) : 0.0f;
                chainGrad += ((bi * dHij + jb.z * dHji) * invR) * d;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (active) {
        gradInOut[i].xyz += chainGrad;
    }
}

// ============================================================================
// MARK: - Pass 4: Bonded Terms (Bonds, Angles, Torsions) & Harmonic Tethers
// ============================================================================
// Evaluated per atom using host-assembled CSR or small per-term host/GPU dispatch.
// Here we run deterministic per-atom harmonic tether kernel on GPU; bonded terms
// (bonds/angles/torsions) for the ~500-atom pocket are tiny (~0.05 ms) and evaluated
// in a single threadgroup kernel with fixed-point atomic gradients for exact determinism.

constant float kGradFixScale = 65536.0f;

static inline void addAtomicGrad(device atomic_int *accum, uint idx, float3 g) {
    if (!all(isfinite(g))) return;
    float3 clamped = clamp(g, float3(-16000.0f), float3(16000.0f));
    int3 q = int3(rint(clamped * kGradFixScale));
    atomic_fetch_add_explicit(accum + 3u * idx + 0u, q.x, memory_order_relaxed);
    atomic_fetch_add_explicit(accum + 3u * idx + 1u, q.y, memory_order_relaxed);
    atomic_fetch_add_explicit(accum + 3u * idx + 2u, q.z, memory_order_relaxed);
}

kernel void zeroBondedAccumKernel(
    device atomic_int *accum [[buffer(0)]],
    device float *termEnergies [[buffer(1)]],
    constant ComplexMinParamsGPU &params [[buffer(2)]],
    uint tid [[thread_position_in_grid]])
{
    if (tid < 3u * params.numAtoms) {
        atomic_store_explicit(accum + tid, 0, memory_order_relaxed);
    }
    if (tid < 4u) {
        termEnergies[tid] = 0.0f;
    }
}

kernel void evaluateBondedTermsKernel(
    device const float4 *positions         [[buffer(0)]],
    device const ComplexAtomGPU *atoms     [[buffer(1)]],
    device const ComplexBondGPU *bonds     [[buffer(2)]],
    device const ComplexAngleGPU *angles   [[buffer(3)]],
    device const ComplexTorsionGPU *tors   [[buffer(4)]],
    constant ComplexMinParamsGPU &params   [[buffer(5)]],
    device atomic_int *gradAccum           [[buffer(6)]],
    device float *termEnergies             [[buffer(7)]], // 0=bond, 1=angle, 2=torsion, 3=tether
    uint tid                               [[thread_index_in_threadgroup]],
    uint width                             [[threads_per_threadgroup]])
{
    threadgroup float4 tgSum[8];

    // 1. Harmonic bonds
    float eBond = 0.0f;
    for (uint idx = tid; idx < params.numBonds; idx += width) {
        ComplexBondGPU b = bonds[idx];
        if (!atomInSubset(b.a, params.numLigandAtoms, params.subsetMode) ||
            !atomInSubset(b.b, params.numLigandAtoms, params.subsetMode)) continue;
        float3 v = positions[b.a].xyz - positions[b.b].xyz;
        float r = max(length(v), 1e-6f);
        float dr = r - b.length;
        eBond += 0.5f * b.k * dr * dr;
        float3 g = (b.k * dr / r) * v;
        addAtomicGrad(gradAccum, b.a, g);
        addAtomicGrad(gradAccum, b.b, -g);
    }

    // 2. Harmonic angles
    float eAngle = 0.0f;
    for (uint idx = tid; idx < params.numAngles; idx += width) {
        ComplexAngleGPU a = angles[idx];
        if (!atomInSubset(a.i, params.numLigandAtoms, params.subsetMode) ||
            !atomInSubset(a.j, params.numLigandAtoms, params.subsetMode) ||
            !atomInSubset(a.k, params.numLigandAtoms, params.subsetMode)) continue;
        float3 v1 = positions[a.i].xyz - positions[a.j].xyz;
        float3 v2 = positions[a.k].xyz - positions[a.j].xyz;
        float r1 = max(length(v1), 1e-6f);
        float r2 = max(length(v2), 1e-6f);
        float3 u1 = v1 / r1;
        float3 u2 = v2 / r2;
        float cosT = clamp(dot(u1, u2), -0.999999f, 0.999999f);
        float theta = acos(cosT);
        float dTheta = theta - a.theta0;
        eAngle += 0.5f * a.forceK * dTheta * dTheta;
        float sinT = max(sqrt(max(1.0f - cosT * cosT, 0.0f)), 1e-5f);
        float dEdCos = -a.forceK * dTheta / sinT;
        float3 gi = dEdCos * (u2 - cosT * u1) / r1;
        float3 gk = dEdCos * (u1 - cosT * u2) / r2;
        addAtomicGrad(gradAccum, a.i, gi);
        addAtomicGrad(gradAccum, a.k, gk);
        addAtomicGrad(gradAccum, a.j, -(gi + gk));
    }

    // 3. Periodic torsions: E = v * (1 + cos(n * phi - phase))
    float eTor = 0.0f;
    for (uint idx = tid; idx < params.numTorsions; idx += width) {
        ComplexTorsionGPU t = tors[idx];
        if (!atomInSubset(t.i, params.numLigandAtoms, params.subsetMode) ||
            !atomInSubset(t.j, params.numLigandAtoms, params.subsetMode) ||
            !atomInSubset(t.k, params.numLigandAtoms, params.subsetMode) ||
            !atomInSubset(t.l, params.numLigandAtoms, params.subsetMode)) continue;
        float3 b1 = positions[t.j].xyz - positions[t.i].xyz;
        float3 b2 = positions[t.k].xyz - positions[t.j].xyz;
        float3 b3 = positions[t.l].xyz - positions[t.k].xyz;
        float3 m = cross(b1, b2);
        float3 nVec = cross(b2, b3);
        float m2 = dot(m, m);
        float n2 = dot(nVec, nVec);
        float b2Len = length(b2);
        if (m2 < 1e-8f || n2 < 1e-8f || b2Len < 1e-6f) continue;

        float x = dot(m, nVec);
        float y = dot(cross(m, nVec), b2 / b2Len);
        float phi = atan2(y, x);
        float arg = t.periodicity * phi - t.phase;
        eTor += t.v * (1.0f + cos(arg));
        float dEdPhi = -t.v * t.periodicity * sin(arg);

        float3 gi = -dEdPhi * (b2Len / m2) * m;
        float3 gl =  dEdPhi * (b2Len / n2) * nVec;
        float b1DotB2 = dot(b1, b2);
        float b3DotB2 = dot(b3, b2);
        float invB2Sq = 1.0f / (b2Len * b2Len);
        float3 gj = -(1.0f + b1DotB2 * invB2Sq) * gi + (b3DotB2 * invB2Sq) * gl;
        float3 gk = -(1.0f + b3DotB2 * invB2Sq) * gl + (b1DotB2 * invB2Sq) * gi;
        addAtomicGrad(gradAccum, t.i, gi);
        addAtomicGrad(gradAccum, t.j, gj);
        addAtomicGrad(gradAccum, t.k, gk);
        addAtomicGrad(gradAccum, t.l, gl);
    }

    // 4. Harmonic positional tethers (subsetMode == 0 only)
    float eTether = 0.0f;
    if (params.subsetMode == 0u) {
        for (uint idx = tid; idx < params.numAtoms; idx += width) {
            ComplexAtomGPU a = atoms[idx];
            if ((a.flags & COMPLEX_ATOM_MOBILE) == 0u || a.tetherK <= 0.0f) continue;
            float3 dx = positions[idx].xyz - a.refPos;
            eTether += 0.5f * a.tetherK * dot(dx, dx);
            addAtomicGrad(gradAccum, idx, a.tetherK * dx);
        }
    }

    // SIMD-group + 8-slot threadgroup reduction (1 barrier instead of 32)
    float4 s = simd_sum(float4(eBond, eAngle, eTor, eTether));
    if ((tid & 31u) == 0u) tgSum[tid >> 5u] = s;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint nGroups = max(width >> 5u, 1u);
    if (tid < 32u) {
        float4 v = (tid < nGroups) ? tgSum[tid] : float4(0.0f);
        float4 total = simd_sum(v);
        if (tid == 0u) {
            termEnergies[0] = total.x;
            termEnergies[1] = total.y;
            termEnergies[2] = total.z;
            termEnergies[3] = total.w;
        }
    }
}

kernel void combineGradientsKernel(
    device const ComplexAtomGPU *atoms [[buffer(0)]],
    device const atomic_int *bondedAccum [[buffer(1)]],
    constant ComplexMinParamsGPU &params [[buffer(2)]],
    device float4 *gradInOut [[buffer(3)]],
    uint i [[thread_position_in_grid]])
{
    if (i >= params.numAtoms) return;
    if ((atoms[i].flags & COMPLEX_ATOM_MOBILE) == 0u) {
        gradInOut[i].xyz = float3(0.0f);
        return;
    }
    int gx = atomic_load_explicit(bondedAccum + 3u * i + 0u, memory_order_relaxed);
    int gy = atomic_load_explicit(bondedAccum + 3u * i + 1u, memory_order_relaxed);
    int gz = atomic_load_explicit(bondedAccum + 3u * i + 2u, memory_order_relaxed);
    gradInOut[i].xyz += float3(gx, gy, gz) * (1.0f / kGradFixScale);
}
