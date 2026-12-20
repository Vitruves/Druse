// SPDX-FileCopyrightText: 2026 Johan H.G. Natter
// SPDX-License-Identifier: Apache-2.0

#include <metal_stdlib>
#include "ComplexMinimize.h"
using namespace metal;

// ============================================================================
// MARK: - Native Metal Langevin Middle (BAOAB) Mini-MD Kernels
// ============================================================================
// Compiled with default MTL_FAST_MATH=YES (hardware log/exp/tanh/rsqrt).
// Units: positions in Å, velocities in Å/ps, energies in kcal/mol,
// gradients in kcal/(mol·Å), masses in Da (g/mol), time in ps.
// 1 kcal/(mol·Å·Da) = 4184 / 10 = 418.4 Å/ps².

constant float kMDCoulombKcalA = 332.063713f;
constant float kMDOBCAlpha     = 1.0f;
constant float kMDOBCBeta      = 0.8f;
constant float kMDOBCGamma     = 4.85f;
constant float kMDOBCOffset    = 0.09f;
constant float kMDProbeWater   = 1.4f;
constant float kMDFourPi       = 12.566370614f;
constant float kForceToAccelMD = 418.4f;
constant float kMaxVelMD       = 200.0f;
constant float kMDGradFixScale = 65536.0f;
constant uint  kMDTile         = 64u;
constant uint  kFusedMaxAtoms  = 512u;

// ============================================================================
// MARK: - Math & RNG Helpers
// ============================================================================

static inline uint mdHashU32(uint x) {
    x ^= x >> 16u;
    x *= 0x7feb352du;
    x ^= x >> 15u;
    x *= 0x846ca68bu;
    x ^= x >> 16u;
    return x;
}

static inline float4 mdGaussian4(uint seed, uint step, uint atomIdx) {
    uint k0 = mdHashU32(seed ^ (step * 0x9e3779b9u) ^ (atomIdx * 0x85ebca6bu));
    uint k1 = mdHashU32(k0   ^ 0xc2b2ae35u          ^ (atomIdx * 0x27d4eb2du));
    uint k2 = mdHashU32(k1   ^ 0x165667b1u          ^ (step    * 0x94d049bbu));
    uint k3 = mdHashU32(k2   ^ 0xd3a2646cu          ^ (seed    * 0x517cc1b7u));

    const float inv2p32 = 1.0f / 4294967296.0f;
    float u1 = max((float(k0) + 0.5f) * inv2p32, 1e-7f);
    float u2 = (float(k1) + 0.5f) * inv2p32;
    float u3 = max((float(k2) + 0.5f) * inv2p32, 1e-7f);
    float u4 = (float(k3) + 0.5f) * inv2p32;

    float r1 = sqrt(-2.0f * log(u1));
    float t1 = 6.28318530718f * u2;
    float r2 = sqrt(-2.0f * log(u3));
    float t2 = 6.28318530718f * u4;
    return float4(r1 * cos(t1), r1 * sin(t1), r2 * cos(t2), r2 * sin(t2));
}

static inline float mdHctIntegral(float r, float rhoI, float srJ) {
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

static inline float mdHctDeriv(float r, float rhoI, float srJ) {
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

static inline void mdLookupExclusion(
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

static inline void mdAddTgGrad(threadgroup atomic_int *accum, uint idx, float3 g) {
    if (!all(isfinite(g))) return;
    float3 clamped = clamp(g, float3(-16000.0f), float3(16000.0f));
    int3 q = int3(rint(clamped * kMDGradFixScale));
    atomic_fetch_add_explicit(accum + 3u * idx + 0u, q.x, memory_order_relaxed);
    atomic_fetch_add_explicit(accum + 3u * idx + 1u, q.y, memory_order_relaxed);
    atomic_fetch_add_explicit(accum + 3u * idx + 2u, q.z, memory_order_relaxed);
}

// ============================================================================
// MARK: - Fused Single-Threadgroup Persistent MD Kernel (N <= 512)
// ============================================================================
// Runs an entire frame (hundreds of BAOAB steps) in ONE single GPU dispatch!
// All per-atom coordinates, Born radii, nonbonded params and bonded gradient
// accumulators stay in 24 KB of on-chip threadgroup SRAM with ~10 ns barriers
// (eliminating >100,000 serial kernel dispatches and global memory round-trips).

kernel void mdRunStepsFusedKernel(
    device float4 *positions                        [[buffer(0)]],
    device float4 *velocities                       [[buffer(1)]],
    device float4 *grads                            [[buffer(2)]],
    device const ComplexAtomGPU *atoms              [[buffer(3)]],
    device const float *staticBornI                 [[buffer(4)]],
    device const uint *exclOffsets                  [[buffer(5)]],
    device const ComplexExclusionPairGPU *exclPairs [[buffer(6)]],
    device const ComplexBondGPU *bonds              [[buffer(7)]],
    device const ComplexAngleGPU *angles            [[buffer(8)]],
    device const ComplexTorsionGPU *torsions        [[buffer(9)]],
    constant ComplexMDParamsGPU &params             [[buffer(10)]],
    device float *frameEnergyOut                    [[buffer(11)]],
    uint tid                                        [[thread_index_in_threadgroup]],
    uint tgWidth                                    [[threads_per_threadgroup]])
{
    // 24 KB total threadgroup SRAM (fits within Apple Silicon's 32 KB budget)
    threadgroup float tgX[kFusedMaxAtoms];
    threadgroup float tgY[kFusedMaxAtoms];
    threadgroup float tgZ[kFusedMaxAtoms];
    threadgroup float tgBornR[kFusedMaxAtoms];      // holds R_j in Pass 2, then b_j = dEdR_j * dRdI_j in Pass 3
    threadgroup float tgCharge[kFusedMaxAtoms];
    threadgroup float tgSigma[kFusedMaxAtoms];
    threadgroup float tgSqrtEps[kFusedMaxAtoms];
    threadgroup float tgRho[kFusedMaxAtoms];
    threadgroup float tgSr[kFusedMaxAtoms];
    threadgroup atomic_int tgGradFix[3u * kFusedMaxAtoms];

    const uint n = params.numAtoms;
    const uint nMob = params.numMobileAtoms;
    const bool useGB = (params.useGBSA != 0u);
    const bool active = (tid < n);
    const bool isMobile = (tid < nMob);

    // Load per-atom constants and initial state into registers & threadgroup SRAM
    float3 pi = float3(0.0f);
    float3 vi = float3(0.0f);
    float3 gi = float3(0.0f);
    float3 refPosI = float3(0.0f);
    float chargeI = 0.0f;
    float sigmaI = 0.0f;
    float sqrtEpsI = 0.0f;
    float rVdwI = 1.0f;
    float rhoI = 0.5f;
    float srI = 0.5f;
    float vdwRadI = 1.5f;
    float tetherKI = 0.0f;
    float invMassI = 0.0f;
    float staticBI = 0.0f;
    uint exclStartI = 0u;
    uint exclEndI = 0u;

    if (active) {
        ComplexAtomGPU a = atoms[tid];
        pi = positions[tid].xyz;
        vi = isMobile ? velocities[tid].xyz : float3(0.0f);
        gi = isMobile ? grads[tid].xyz : float3(0.0f);
        refPosI = a.refPos;
        chargeI = a.charge;
        sigmaI = a.sigma;
        sqrtEpsI = sqrt(max(a.epsilon, 0.0f));
        rVdwI = max(a.bornRadius, 1.0f);
        rhoI = max(rVdwI - kMDOBCOffset, 0.5f);
        srI = a.bornScale * rhoI;
        vdwRadI = a.vdwRadius;
        tetherKI = isMobile ? a.tetherK : 0.0f;
        invMassI = isMobile ? a.invMass : 0.0f;
        staticBI = (!isMobile && useGB) ? staticBornI[tid] : 0.0f;
        if (isMobile) {
            exclStartI = exclOffsets[tid];
            exclEndI = exclOffsets[tid + 1u];
        }

        tgX[tid] = pi.x;
        tgY[tid] = pi.y;
        tgZ[tid] = pi.z;
        tgCharge[tid] = chargeI;
        tgSigma[tid] = sigmaI;
        tgSqrtEps[tid] = sqrtEpsI;
        tgRho[tid] = rhoI;
        tgSr[tid] = srI;
        tgBornR[tid] = rVdwI;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const float cutoff2 = params.cutoff * params.cutoff;
    const float invEpsIn = 1.0f / max(params.epsIn, 1.0f);
    const float gbPref = useGB
        ? (-0.5f * kMDCoulombKcalA * (invEpsIn - (1.0f / max(params.epsOut, 1.0f))))
        : 0.0f;
    const float halfDt = 0.5f * params.dtPs;
    const float kickScaleI = halfDt * kForceToAccelMD * invMassI;
    const float sigmaVI = sqrt(max(1.0f - params.c1 * params.c1, 0.0f) * params.kBT * invMassI);
    const float saCoeffI = useGB ? (params.saGamma * kMDFourPi * (vdwRadI + kMDProbeWater) * (vdwRadI + kMDProbeWater)) : 0.0f;
    const bool frozenNeedsGB = (!isMobile) && active && useGB && (abs(chargeI) > 1e-9f);

    // numSteps packed in params._pad0 (0 = initial force eval only, >0 = BAOAB steps)
    const uint numSteps = params._pad0;
    const bool initOnly = (numSteps == 0u);
    const uint loopCount = initOnly ? 1u : numSteps;
    const uint baseStep = params.stepIndex;

    float lastAtomEnergy = 0.0f;

    for (uint s = 0u; s < loopCount; ++s) {
        const bool wantE = (!initOnly) && (params.computeEnergy != 0u) && (s == loopCount - 1u);

        // --------------------------------------------------------------------
        // 1. BAOA half-step on mobile atoms (in registers) + publish coords
        // --------------------------------------------------------------------
        if (!initOnly && isMobile && invMassI > 0.0f) {
            vi -= kickScaleI * gi;
            pi += halfDt * vi;
            float4 xi = mdGaussian4(params.rngSeed, baseStep + s, tid);
            vi = params.c1 * vi + sigmaVI * xi.xyz;
            float vLen = length(vi);
            if (vLen > kMaxVelMD) vi *= (kMaxVelMD / vLen);
            pi += halfDt * vi;

            tgX[tid] = pi.x;
            tgY[tid] = pi.y;
            tgZ[tid] = pi.z;
        }
        // Clear bonded gradient accumulators for mobile atoms
        if (isMobile) {
            atomic_store_explicit(tgGradFix + 3u * tid + 0u, 0, memory_order_relaxed);
            atomic_store_explicit(tgGradFix + 3u * tid + 1u, 0, memory_order_relaxed);
            atomic_store_explicit(tgGradFix + 3u * tid + 2u, 0, memory_order_relaxed);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // --------------------------------------------------------------------
        // 2. Pass 1: OBC-II Effective Born Radii (reusing precomputed staticBI)
        // --------------------------------------------------------------------
        float Ri = rVdwI;
        float dRdI = 0.0f;
        if (useGB) {
            if (active) {
                float I = isMobile ? 0.0f : staticBI;
                uint jLim = isMobile ? n : nMob;
                for (uint j = 0u; j < jLim; ++j) {
                    if (j == tid) continue;
                    float dx = tgX[j] - pi.x;
                    float dy = tgY[j] - pi.y;
                    float dz = tgZ[j] - pi.z;
                    float r2 = dx * dx + dy * dy + dz * dz;
                    if (r2 >= cutoff2 || r2 < 1e-8f) continue;
                    I += mdHctIntegral(sqrt(r2), rhoI, tgSr[j]);
                }
                float psi = rhoI * I;
                float psi2 = psi * psi;
                float poly = clamp(kMDOBCAlpha * psi - kMDOBCBeta * psi2 + kMDOBCGamma * psi2 * psi, -12.0f, 12.0f);
                float th = tanh(poly);
                float invR = max((1.0f / rhoI) - (th / rVdwI), 1.0f / 30.0f);
                Ri = 1.0f / invR;
                float sech2 = max(1.0f - th * th, 0.0f);
                float dPoly = kMDOBCAlpha - 2.0f * kMDOBCBeta * psi + 3.0f * kMDOBCGamma * psi2;
                dRdI = (invR <= (1.0f / 30.0f) + 1e-6f) ? 0.0f : ((Ri * Ri) * (rhoI / rVdwI) * sech2 * dPoly);
                tgBornR[tid] = Ri;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        // --------------------------------------------------------------------
        // 3. Pass 2: Pairwise LJ + Coulomb + OBC-II GB/SA (O(1) sorted exclusions)
        // --------------------------------------------------------------------
        float3 gradI = float3(0.0f);
        float dEdRi = 0.0f;
        float eAtom = 0.0f;

        if (active && useGB) {
            float qi2 = chargeI * chargeI;
            float invRi = 1.0f / Ri;
            if (wantE) eAtom += gbPref * (qi2 * invRi);
            dEdRi += -gbPref * (qi2 * invRi * invRi);

            float ratio = vdwRadI * invRi;
            float ratio2 = ratio * ratio;
            float ratio6 = ratio2 * ratio2 * ratio2;
            float saVal = saCoeffI * ratio6;
            if (wantE) eAtom += saVal;
            dEdRi += -6.0f * saVal * invRi;
        }

        if (isMobile) {
            uint ePtr = exclStartI;
            uint nextExcl = (ePtr < exclEndI) ? exclPairs[ePtr].partner : 0xffffffffu;

            for (uint j = 0u; j < n; ++j) {
                float ljScale = 1.0f;
                float elecScale = 1.0f;
                if (j == nextExcl) {
                    ljScale = exclPairs[ePtr].ljScale;
                    elecScale = exclPairs[ePtr].elecScale;
                    ePtr++;
                    nextExcl = (ePtr < exclEndI) ? exclPairs[ePtr].partner : 0xffffffffu;
                }
                if (j == tid) continue;

                float3 d = float3(pi.x - tgX[j], pi.y - tgY[j], pi.z - tgZ[j]);
                float r2 = dot(d, d);
                if (r2 >= cutoff2 || r2 < 1e-8f) continue;

                float invR = rsqrt(r2);
                float r = r2 * invR;
                float pairEScale = (j < nMob) ? 0.5f : 1.0f;

                if (ljScale > 0.0f) {
                    float eps = sqrtEpsI * tgSqrtEps[j] * ljScale;
                    float sig = 0.5f * (sigmaI + tgSigma[j]);
                    if (eps > 1e-8f && sig > 0.1f) {
                        float rMin = 0.65f * sig;
                        if (r >= rMin) {
                            float sr = sig * invR;
                            float sr2 = sr * sr;
                            float sr6 = sr2 * sr2 * sr2;
                            float sr12 = sr6 * sr6;
                            if (wantE) eAtom += pairEScale * (4.0f * eps * (sr12 - sr6));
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
                            if (wantE) eAtom += pairEScale * (eWall + slope * (r - rMin));
                            gradI += (slope * invR) * d;
                        }
                    }
                }

                float qj = tgCharge[j];
                if (elecScale > 0.0f) {
                    float qij = chargeI * qj * elecScale;
                    if (abs(qij) > 1e-9f) {
                        float rEff = max(r, 0.8f);
                        float eC = kMDCoulombKcalA * qij * invEpsIn / rEff;
                        if (wantE) eAtom += pairEScale * eC;
                        if (r >= 0.8f) {
                            float dCdr = -eC * invR;
                            gradI += (dCdr * invR) * d;
                        }
                    }
                }

                if (useGB) {
                    float qij = chargeI * qj;
                    if (abs(qij) > 1e-9f) {
                        float Rj = tgBornR[j];
                        float RiRj = Ri * Rj;
                        float D = r2 / (4.0f * RiRj);
                        float expD = exp(-D);
                        float fGB2 = r2 + RiRj * expD;
                        float invFGB = rsqrt(fGB2);
                        float invFGB3 = invFGB * invFGB * invFGB;

                        if (wantE) eAtom += gbPref * qij * invFGB;
                        float dEdrOverR = -2.0f * gbPref * qij * invFGB3 * (1.0f - 0.25f * expD);
                        gradI += dEdrOverR * d;

                        float df2dRi = Rj * expD * (1.0f + D);
                        dEdRi += -gbPref * qij * invFGB3 * df2dRi;
                    }
                }
            }
        } else if (frozenNeedsGB) {
            for (uint j = 0u; j < n; ++j) {
                if (j == tid) continue;
                float qij = chargeI * tgCharge[j];
                if (abs(qij) <= 1e-9f) continue;

                float dx = pi.x - tgX[j];
                float dy = pi.y - tgY[j];
                float dz = pi.z - tgZ[j];
                float r2 = dx * dx + dy * dy + dz * dz;
                if (r2 >= cutoff2 || r2 < 1e-8f) continue;

                float Rj = tgBornR[j];
                float RiRj = Ri * Rj;
                float D = r2 / (4.0f * RiRj);
                float expD = exp(-D);
                float fGB2 = r2 + RiRj * expD;
                float invFGB = rsqrt(fGB2);
                float invFGB3 = invFGB * invFGB * invFGB;

                if (wantE) eAtom += gbPref * qij * invFGB;
                float df2dRi = Rj * expD * (1.0f + D);
                dEdRi += -gbPref * qij * invFGB3 * df2dRi;
            }
        }

        // --------------------------------------------------------------------
        // 4. Pass 3: Exact Born Radius Chain-Rule Force (mobile threads only)
        // --------------------------------------------------------------------
        if (useGB) {
            // Barrier before overwriting tgBornR with b_i = dEdR_i * dRdI_i
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (active) {
                tgBornR[tid] = dEdRi * dRdI;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            if (isMobile) {
                float bi = tgBornR[tid];
                float3 chainGrad = float3(0.0f);
                for (uint j = 0u; j < n; ++j) {
                    if (j == tid) continue;
                    float3 d = float3(pi.x - tgX[j], pi.y - tgY[j], pi.z - tgZ[j]);
                    float r2 = dot(d, d);
                    if (r2 >= cutoff2 || r2 < 1e-8f) continue;
                    float invR = rsqrt(r2);
                    float r = r2 * invR;
                    float bj = tgBornR[j];
                    float dHij = (abs(bi) > 1e-10f) ? mdHctDeriv(r, rhoI, tgSr[j]) : 0.0f;
                    float dHji = (abs(bj) > 1e-10f) ? mdHctDeriv(r, tgRho[j], srI) : 0.0f;
                    chainGrad += ((bi * dHij + bj * dHji) * invR) * d;
                }
                gradI += chainGrad;
            }
        }

        // --------------------------------------------------------------------
        // 5. Pass 4: Bonded Terms (Bonds, Angles, Torsions) in Threadgroup SRAM
        // --------------------------------------------------------------------
        float eBonded = 0.0f;
        for (uint idx = tid; idx < params.numBonds; idx += tgWidth) {
            ComplexBondGPU b = bonds[idx];
            float3 v = float3(tgX[b.a] - tgX[b.b], tgY[b.a] - tgY[b.b], tgZ[b.a] - tgZ[b.b]);
            float r = max(length(v), 1e-6f);
            float dr = r - b.length;
            if (wantE) eBonded += 0.5f * b.k * dr * dr;
            float3 g = (b.k * dr / r) * v;
            if (b.a < nMob) mdAddTgGrad(tgGradFix, b.a, g);
            if (b.b < nMob) mdAddTgGrad(tgGradFix, b.b, -g);
        }

        for (uint idx = tid; idx < params.numAngles; idx += tgWidth) {
            ComplexAngleGPU a = angles[idx];
            float3 pj = float3(tgX[a.j], tgY[a.j], tgZ[a.j]);
            float3 v1 = float3(tgX[a.i], tgY[a.i], tgZ[a.i]) - pj;
            float3 v2 = float3(tgX[a.k], tgY[a.k], tgZ[a.k]) - pj;
            float r1 = max(length(v1), 1e-6f);
            float r2 = max(length(v2), 1e-6f);
            float3 u1 = v1 / r1;
            float3 u2 = v2 / r2;
            float cosT = clamp(dot(u1, u2), -0.999999f, 0.999999f);
            float theta = acos(cosT);
            float dTheta = theta - a.theta0;
            if (wantE) eBonded += 0.5f * a.forceK * dTheta * dTheta;
            float sinT = max(sqrt(max(1.0f - cosT * cosT, 0.0f)), 1e-5f);
            float dEdCos = -a.forceK * dTheta / sinT;
            float3 giA = dEdCos * (u2 - cosT * u1) / r1;
            float3 gkA = dEdCos * (u1 - cosT * u2) / r2;
            if (a.i < nMob) mdAddTgGrad(tgGradFix, a.i, giA);
            if (a.k < nMob) mdAddTgGrad(tgGradFix, a.k, gkA);
            if (a.j < nMob) mdAddTgGrad(tgGradFix, a.j, -(giA + gkA));
        }

        for (uint idx = tid; idx < params.numTorsions; idx += tgWidth) {
            ComplexTorsionGPU t = torsions[idx];
            float3 pI = float3(tgX[t.i], tgY[t.i], tgZ[t.i]);
            float3 pJ = float3(tgX[t.j], tgY[t.j], tgZ[t.j]);
            float3 pK = float3(tgX[t.k], tgY[t.k], tgZ[t.k]);
            float3 pL = float3(tgX[t.l], tgY[t.l], tgZ[t.l]);
            float3 b1 = pJ - pI;
            float3 b2 = pK - pJ;
            float3 b3 = pL - pK;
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
            if (wantE) eBonded += t.v * (1.0f + cos(arg));
            float dEdPhi = -t.v * t.periodicity * sin(arg);

            float3 giT = -dEdPhi * (b2Len / m2) * m;
            float3 glT =  dEdPhi * (b2Len / n2) * nVec;
            float b1DotB2 = dot(b1, b2);
            float b3DotB2 = dot(b3, b2);
            float invB2Sq = 1.0f / (b2Len * b2Len);
            float3 gjT = -(1.0f + b1DotB2 * invB2Sq) * giT + (b3DotB2 * invB2Sq) * glT;
            float3 gkT = -(1.0f + b3DotB2 * invB2Sq) * glT + (b1DotB2 * invB2Sq) * giT;
            if (t.i < nMob) mdAddTgGrad(tgGradFix, t.i, giT);
            if (t.j < nMob) mdAddTgGrad(tgGradFix, t.j, gjT);
            if (t.k < nMob) mdAddTgGrad(tgGradFix, t.k, gkT);
            if (t.l < nMob) mdAddTgGrad(tgGradFix, t.l, glT);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // --------------------------------------------------------------------
        // 6. Combine Bonded + Tether + Nonbonded, Clamp & Second B Half-Kick
        // --------------------------------------------------------------------
        if (isMobile) {
            int gx = atomic_load_explicit(tgGradFix + 3u * tid + 0u, memory_order_relaxed);
            int gy = atomic_load_explicit(tgGradFix + 3u * tid + 1u, memory_order_relaxed);
            int gz = atomic_load_explicit(tgGradFix + 3u * tid + 2u, memory_order_relaxed);
            gradI += float3(gx, gy, gz) * (1.0f / kMDGradFixScale);

            if (tetherKI > 0.0f) {
                float3 dx = pi - refPosI;
                if (wantE) eAtom += 0.5f * tetherKI * dot(dx, dx);
                gradI += tetherKI * dx;
            }

            if (!all(isfinite(gradI))) {
                gradI = float3(0.0f);
            } else {
                float gLen = length(gradI);
                if (gLen > params.maxForce) gradI *= (params.maxForce / gLen);
            }
            gi = gradI;

            if (!initOnly && invMassI > 0.0f) {
                vi -= kickScaleI * gi;
                float vLen = length(vi);
                if (vLen > kMaxVelMD) vi *= (kMaxVelMD / vLen);
            }
        }

        if (wantE) {
            lastAtomEnergy = eAtom + eBonded;
        }
    }

    // Write final state of frame back to global memory ONCE
    if (isMobile) {
        positions[tid] = float4(pi, 0.0f);
        velocities[tid] = float4(vi, 0.0f);
        grads[tid] = float4(gi, 0.0f);
    }

    if (!initOnly && params.computeEnergy != 0u) {
        // Reduce total potential energy across the threadgroup (reusing tgX[0..15])
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float sVal = simd_sum(lastAtomEnergy);
        if ((tid & 31u) == 0u) {
            tgX[tid >> 5u] = sVal;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        uint nSimd = max(tgWidth >> 5u, 1u);
        if (tid < 32u) {
            float v = (tid < nSimd) ? tgX[tid] : 0.0f;
            float totalE = simd_sum(v);
            if (tid == 0u) {
                frameEnergyOut[0] = totalE;
            }
        }
    }
}

// ============================================================================
// MARK: - Initialization & Multi-Threadgroup Fallback Kernels (N > 512)
// ============================================================================

kernel void mdInitVelocitiesKernel(
    device const ComplexAtomGPU *atoms  [[buffer(0)]],
    constant ComplexMDParamsGPU &params [[buffer(1)]],
    device float4 *velocitiesOut        [[buffer(2)]],
    uint i                              [[thread_position_in_grid]])
{
    if (i >= params.numAtoms) return;
    float invMass = (i < params.numMobileAtoms) ? atoms[i].invMass : 0.0f;
    if (invMass <= 0.0f) {
        velocitiesOut[i] = float4(0.0f);
        return;
    }
    float4 xi = mdGaussian4(params.rngSeed, 0xffffffffu, i);
    float sigmaV = sqrt(max(params.kBT * invMass, 0.0f));
    velocitiesOut[i] = float4(sigmaV * xi.xyz, 0.0f);
}

kernel void mdPrecomputeStaticBornKernel(
    device const float4 *positions      [[buffer(0)]],
    device const ComplexAtomGPU *atoms  [[buffer(1)]],
    constant ComplexMDParamsGPU &params [[buffer(2)]],
    device float *staticBornIOut        [[buffer(3)]],
    uint i                              [[thread_position_in_grid]],
    uint lid                            [[thread_index_in_threadgroup]],
    uint tgWidth                        [[threads_per_threadgroup]])
{
    uint n = params.numAtoms;
    uint nMob = params.numMobileAtoms;
    bool isFrozen = (i >= nMob) && (i < n);
    float3 pi = isFrozen ? positions[i].xyz : float3(0.0f);
    float rhoI = isFrozen ? max(max(atoms[i].bornRadius, 1.0f) - kMDOBCOffset, 0.5f) : 0.5f;
    float cutoff2 = params.cutoff * params.cutoff;
    uint tileSpan = min(tgWidth, kMDTile);

    threadgroup float3 tgPos[kMDTile];
    threadgroup float  tgSr[kMDTile];

    float I = 0.0f;
    for (uint base = nMob; base < n; base += tileSpan) {
        uint count = min(tileSpan, n - base);
        if (lid < count) {
            uint j = base + lid;
            tgPos[lid] = positions[j].xyz;
            float rhoJ = max(atoms[j].bornRadius - kMDOBCOffset, 0.5f);
            tgSr[lid] = atoms[j].bornScale * rhoJ;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (isFrozen) {
            for (uint k = 0; k < count; ++k) {
                uint j = base + k;
                if (j == i) continue;
                float3 d = tgPos[k] - pi;
                float r2 = dot(d, d);
                if (r2 >= cutoff2 || r2 < 1e-8f) continue;
                I += mdHctIntegral(sqrt(r2), rhoI, tgSr[k]);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (i < n) {
        staticBornIOut[i] = isFrozen ? I : 0.0f;
    }
}

kernel void mdComputeBornRadiiKernel(
    device const float4 *positions      [[buffer(0)]],
    device const ComplexAtomGPU *atoms  [[buffer(1)]],
    device const float *staticBornI     [[buffer(2)]],
    constant ComplexMDParamsGPU &params [[buffer(3)]],
    device float *bornRadiiOut          [[buffer(4)]],
    device float *obcChainFactorOut     [[buffer(5)]],
    uint i                              [[thread_position_in_grid]],
    uint lid                            [[thread_index_in_threadgroup]],
    uint tgWidth                        [[threads_per_threadgroup]])
{
    uint n = params.numAtoms;
    uint nMob = params.numMobileAtoms;
    uint tgBase = i - lid;
    uint jLimit = (tgBase >= nMob) ? nMob : n;

    bool active = (i < n);
    bool isMobile = (i < nMob);
    float3 pi = active ? positions[i].xyz : float3(0.0f);
    float rVdwI = active ? max(atoms[i].bornRadius, 1.0f) : 1.0f;
    float rhoI = max(rVdwI - kMDOBCOffset, 0.5f);
    float cutoff2 = params.cutoff * params.cutoff;
    uint tileSpan = min(tgWidth, kMDTile);

    threadgroup float3 tgPos[kMDTile];
    threadgroup float  tgSr[kMDTile];

    float I = (active && !isMobile) ? staticBornI[i] : 0.0f;
    for (uint base = 0u; base < jLimit; base += tileSpan) {
        uint count = min(tileSpan, jLimit - base);
        if (lid < count) {
            uint j = base + lid;
            tgPos[lid] = positions[j].xyz;
            float rhoJ = max(atoms[j].bornRadius - kMDOBCOffset, 0.5f);
            tgSr[lid] = atoms[j].bornScale * rhoJ;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (active && (isMobile || base < nMob)) {
            uint kEnd = isMobile ? count : min(count, nMob - base);
            for (uint k = 0; k < kEnd; ++k) {
                uint j = base + k;
                if (j == i) continue;
                float3 d = tgPos[k] - pi;
                float r2 = dot(d, d);
                if (r2 >= cutoff2 || r2 < 1e-8f) continue;
                I += mdHctIntegral(sqrt(r2), rhoI, tgSr[k]);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (!active) return;

    float psi = rhoI * I;
    float psi2 = psi * psi;
    float poly = clamp(kMDOBCAlpha * psi - kMDOBCBeta * psi2 + kMDOBCGamma * psi2 * psi, -12.0f, 12.0f);
    float th = tanh(poly);
    float invR = max((1.0f / rhoI) - (th / rVdwI), 1.0f / 30.0f);
    float R = 1.0f / invR;

    float sech2 = max(1.0f - th * th, 0.0f);
    float dPoly = kMDOBCAlpha - 2.0f * kMDOBCBeta * psi + 3.0f * kMDOBCGamma * psi2;
    float dRdI = (invR <= (1.0f / 30.0f) + 1e-6f) ? 0.0f : ((R * R) * (rhoI / rVdwI) * sech2 * dPoly);

    bornRadiiOut[i] = R;
    obcChainFactorOut[i] = dRdI;
}

kernel void mdEvaluateNonbondedKernel(
    device const float4 *positions                 [[buffer(0)]],
    device const ComplexAtomGPU *atoms             [[buffer(1)]],
    device const uint *exclOffsets                 [[buffer(2)]],
    device const ComplexExclusionPairGPU *exclPairs [[buffer(3)]],
    device const float *bornRadii                  [[buffer(4)]],
    constant ComplexMDParamsGPU &params            [[buffer(5)]],
    device float4 *gradOut                         [[buffer(6)]],
    device float4 *energyOut                       [[buffer(7)]],
    uint i                                         [[thread_position_in_grid]],
    uint lid                                       [[thread_index_in_threadgroup]],
    uint tgWidth                                   [[threads_per_threadgroup]])
{
    uint n = params.numAtoms;
    uint nMob = params.numMobileAtoms;
    bool useGB = (params.useGBSA != 0u);
    bool wantE = (params.computeEnergy != 0u);
    uint activeLimit = useGB ? n : nMob;
    bool active = (i < activeLimit);
    bool isMobile = (i < nMob);

    float3 pi = active ? positions[i].xyz : float3(0.0f);
    float chargeI = active ? atoms[i].charge : 0.0f;
    float sigmaI  = (active && isMobile) ? atoms[i].sigma : 0.0f;
    float sqrtEpsI = (active && isMobile) ? sqrt(max(atoms[i].epsilon, 0.0f)) : 0.0f;
    float vdwRadI = active ? atoms[i].vdwRadius : 0.0f;
    float Ri = (active && useGB) ? bornRadii[i] : 1.0f;
    float cutoff2 = params.cutoff * params.cutoff;
    float invEpsIn = 1.0f / max(params.epsIn, 1.0f);
    float gbPref = useGB
        ? (-0.5f * kMDCoulombKcalA * (invEpsIn - (1.0f / max(params.epsOut, 1.0f))))
        : 0.0f;

    float3 gradI = float3(0.0f);
    float dEdRi = 0.0f;
    float eVdw = 0.0f;
    float eElec = 0.0f;
    float eGB = 0.0f;
    float eSA = 0.0f;

    if (active && useGB) {
        float qi2 = chargeI * chargeI;
        if (wantE) eGB += gbPref * (qi2 / Ri);
        dEdRi += -gbPref * (qi2 / (Ri * Ri));

        float rSolv = vdwRadI + kMDProbeWater;
        float ratio = vdwRadI / Ri;
        float ratio2 = ratio * ratio;
        float ratio6 = ratio2 * ratio2 * ratio2;
        float saCoeff = params.saGamma * kMDFourPi * rSolv * rSolv;
        if (wantE) eSA = saCoeff * ratio6;
        dEdRi += -6.0f * saCoeff * ratio6 / Ri;
    }

    bool frozenNeedsGBLoop = (!isMobile) && useGB && (abs(chargeI) > 1e-9f);
    uint tileSpan = min(tgWidth, kMDTile);

    threadgroup float3 tgPos[kMDTile];
    threadgroup float4 tgParams[kMDTile];

    for (uint base = 0u; base < n; base += tileSpan) {
        uint count = min(tileSpan, n - base);
        if (lid < count) {
            uint j = base + lid;
            ComplexAtomGPU aj = atoms[j];
            tgPos[lid] = positions[j].xyz;
            tgParams[lid] = float4(aj.charge, aj.sigma, sqrt(max(aj.epsilon, 0.0f)), useGB ? bornRadii[j] : 1.0f);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (active && isMobile) {
            for (uint k = 0; k < count; ++k) {
                uint j = base + k;
                if (j == i) continue;

                float3 d = pi - tgPos[k];
                float r2 = dot(d, d);
                if (r2 >= cutoff2 || r2 < 1e-8f) continue;

                float invR = rsqrt(r2);
                float r = r2 * invR;
                float4 jp = tgParams[k];

                float ljScale = 1.0f;
                float elecScale = 1.0f;
                mdLookupExclusion(i, j, exclOffsets, exclPairs, ljScale, elecScale);

                float pairEScale = (j < nMob) ? 0.5f : 1.0f;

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
                            if (wantE) eVdw += pairEScale * (4.0f * eps * (sr12 - sr6));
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
                            if (wantE) eVdw += pairEScale * (eWall + slope * (r - rMin));
                            gradI += (slope * invR) * d;
                        }
                    }
                }

                if (elecScale > 0.0f) {
                    float qij = chargeI * jp.x * elecScale;
                    if (abs(qij) > 1e-9f) {
                        float rEff = max(r, 0.8f);
                        float eC = kMDCoulombKcalA * qij * invEpsIn / rEff;
                        if (wantE) eElec += pairEScale * eC;
                        if (r >= 0.8f) {
                            float dCdr = -eC * invR;
                            gradI += (dCdr * invR) * d;
                        }
                    }
                }

                if (useGB) {
                    float qij = chargeI * jp.x;
                    if (abs(qij) > 1e-9f) {
                        float Rj = jp.w;
                        float RiRj = Ri * Rj;
                        float D = r2 / (4.0f * RiRj);
                        float expD = exp(-D);
                        float fGB2 = r2 + RiRj * expD;
                        float invFGB = rsqrt(fGB2);
                        float invFGB3 = invFGB * invFGB * invFGB;

                        if (wantE) eGB += gbPref * qij * invFGB;
                        float dEdrOverR = -2.0f * gbPref * qij * invFGB3 * (1.0f - 0.25f * expD);
                        gradI += dEdrOverR * d;

                        float df2dRi = Rj * expD * (1.0f + D);
                        dEdRi += -gbPref * qij * invFGB3 * df2dRi;
                    }
                }
            }
        } else if (active && frozenNeedsGBLoop) {
            for (uint k = 0; k < count; ++k) {
                uint j = base + k;
                if (j == i) continue;
                float4 jp = tgParams[k];
                float qij = chargeI * jp.x;
                if (abs(qij) <= 1e-9f) continue;

                float3 d = pi - tgPos[k];
                float r2 = dot(d, d);
                if (r2 >= cutoff2 || r2 < 1e-8f) continue;

                float Rj = jp.w;
                float RiRj = Ri * Rj;
                float D = r2 / (4.0f * RiRj);
                float expD = exp(-D);
                float fGB2 = r2 + RiRj * expD;
                float invFGB = rsqrt(fGB2);
                float invFGB3 = invFGB * invFGB * invFGB;

                if (wantE) eGB += gbPref * qij * invFGB;
                float df2dRi = Rj * expD * (1.0f + D);
                dEdRi += -gbPref * qij * invFGB3 * df2dRi;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (!active) return;
    gradOut[i] = float4(gradI, dEdRi);
    if (wantE) {
        energyOut[i] = float4(eVdw, eElec, eGB, eSA);
    }
}

kernel void mdAccumulateBornChainKernel(
    device const float4 *positions      [[buffer(0)]],
    device const ComplexAtomGPU *atoms  [[buffer(1)]],
    device const float *obcChainFactor  [[buffer(2)]],
    constant ComplexMDParamsGPU &params [[buffer(3)]],
    device float4 *gradInOut            [[buffer(4)]],
    uint i                              [[thread_position_in_grid]],
    uint lid                            [[thread_index_in_threadgroup]],
    uint tgWidth                        [[threads_per_threadgroup]])
{
    uint n = params.numAtoms;
    uint nMob = params.numMobileAtoms;
    bool active = (i < nMob);

    float3 pi = active ? positions[i].xyz : float3(0.0f);
    float rhoI = active ? max(atoms[i].bornRadius - kMDOBCOffset, 0.5f) : 0.5f;
    float srI  = active ? atoms[i].bornScale * rhoI : 0.5f;
    float bi   = active ? (gradInOut[i].w * obcChainFactor[i]) : 0.0f;
    float cutoff2 = params.cutoff * params.cutoff;
    uint tileSpan = min(tgWidth, kMDTile);

    threadgroup float3 tgPos[kMDTile];
    threadgroup float3 tgBorn[kMDTile];

    float3 chainGrad = float3(0.0f);
    for (uint base = 0u; base < n; base += tileSpan) {
        uint count = min(tileSpan, n - base);
        if (lid < count) {
            uint j = base + lid;
            float rhoJ = max(atoms[j].bornRadius - kMDOBCOffset, 0.5f);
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
                float3 d = pi - tgPos[k];
                float r2 = dot(d, d);
                if (r2 >= cutoff2 || r2 < 1e-8f) continue;
                float invR = rsqrt(r2);
                float r = r2 * invR;

                float3 jb = tgBorn[k];
                float dHij = (abs(bi) > 1e-10f) ? mdHctDeriv(r, rhoI, jb.y) : 0.0f;
                float dHji = (abs(jb.z) > 1e-10f) ? mdHctDeriv(r, jb.x, srI) : 0.0f;
                chainGrad += ((bi * dHij + jb.z * dHji) * invR) * d;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (active) {
        gradInOut[i].xyz += chainGrad;
    }
}

kernel void mdCombineAndKickBKernel(
    device const ComplexAtomGPU *atoms   [[buffer(0)]],
    device const atomic_int *bondedAccum [[buffer(1)]],
    constant ComplexMDParamsGPU &params  [[buffer(2)]],
    device float4 *gradInOut             [[buffer(3)]],
    device float4 *velocitiesInOut       [[buffer(4)]],
    uint i                               [[thread_position_in_grid]])
{
    if (i >= params.numMobileAtoms) return;
    int gx = atomic_load_explicit(bondedAccum + 3u * i + 0u, memory_order_relaxed);
    int gy = atomic_load_explicit(bondedAccum + 3u * i + 1u, memory_order_relaxed);
    int gz = atomic_load_explicit(bondedAccum + 3u * i + 2u, memory_order_relaxed);
    float3 g = gradInOut[i].xyz + float3(gx, gy, gz) * (1.0f / kMDGradFixScale);

    if (!all(isfinite(g))) {
        g = float3(0.0f);
    } else {
        float gLen = length(g);
        if (gLen > params.maxForce) g *= (params.maxForce / gLen);
    }
    gradInOut[i].xyz = g;

    if (params.doKickB != 0u) {
        float invMass = atoms[i].invMass;
        if (invMass > 0.0f) {
            float3 v = velocitiesInOut[i].xyz - (0.5f * params.dtPs * kForceToAccelMD * invMass) * g;
            float vLen = length(v);
            if (vLen > kMaxVelMD) v *= (kMaxVelMD / vLen);
            velocitiesInOut[i].xyz = v;
        }
    }
}

kernel void mdBaoaStepKernel(
    device const ComplexAtomGPU *atoms  [[buffer(0)]],
    device const float4 *gradIn         [[buffer(1)]],
    constant ComplexMDParamsGPU &params [[buffer(2)]],
    constant uint &stepIndex            [[buffer(3)]],
    device float4 *positionsInOut       [[buffer(4)]],
    device float4 *velocitiesInOut      [[buffer(5)]],
    uint i                              [[thread_position_in_grid]])
{
    if (i >= params.numMobileAtoms) return;
    float invMass = atoms[i].invMass;
    if (invMass <= 0.0f) return;

    float3 pos = positionsInOut[i].xyz;
    float3 vel = velocitiesInOut[i].xyz;
    float3 g   = gradIn[i].xyz;

    float halfDt = 0.5f * params.dtPs;
    vel -= (halfDt * kForceToAccelMD * invMass) * g;
    pos += halfDt * vel;
    float4 xi = mdGaussian4(params.rngSeed, stepIndex, i);
    float sigmaV = sqrt(max(1.0f - params.c1 * params.c1, 0.0f) * params.kBT * invMass);
    vel = params.c1 * vel + sigmaV * xi.xyz;
    float vLen = length(vel);
    if (vLen > kMaxVelMD) vel *= (kMaxVelMD / vLen);
    pos += halfDt * vel;

    positionsInOut[i].xyz = pos;
    velocitiesInOut[i].xyz = vel;
}
