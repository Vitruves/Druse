// SPDX-License-Identifier: Apache-2.0
#include "DockingCommon.h"
#include "DrusML1.h"

// The same kernels produce the training tensors and the inputs to
// inference. All coordinates are relative to the selected box center.
static inline float3 mlUnit(float3 v) {
    return v * rsqrt(max(dot(v, v), 1.e-10f));
}

static inline float mlGaussian(float x) { return exp(-x * x); }

static inline float mlRadius(int t, float fallback) {
    return xsTypeSupported(t) ? kVinaXSRadii[t] : fallback;
}

kernel void drusML1Receptor(
    device const GridProteinAtom *atoms [[buffer(0)]],
    constant uint &count [[buffer(1)]],
    device float4 *geometry [[buffer(2)]],
    uint i [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]])
{
    float3 pi = atoms[i].position;
    float3 outward = 0;
    float depth = 0;
    for (uint j = lane; j < count; j += 32u) {
        float3 v = pi - atoms[j].position;
        float d2 = dot(v, v);
        if (d2 > 0.01f && d2 < 1.92f * 1.92f) outward += v;
        if (d2 > 0.01f && d2 < 25.f) depth += 1.f;
    }
    float4 value = float4(mlUnit(simd_sum(outward)), simd_sum(depth));
    if (lane == 0) geometry[i] = value;
}

// One SIMD group per ligand heavy atom and pose. No reference coordinates,
// crystal contacts, target identifiers or precomputed rankings are inputs.
kernel void drusML1Contacts(
    device const GridProteinAtom *receptor [[buffer(0)]],
    device const float4 *geometry [[buffer(1)]],
    constant DockLigandAtom *ligand [[buffer(2)]],
    constant DrusML1Topology *graph [[buffer(3)]],
    device const float3 *positions [[buffer(4)]],
    constant uint2 &counts [[buffer(5)]],
    device float *features [[buffer(6)]],
    uint index [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]])
{
    uint i = index % counts.x;
    device const float3 *xyz = positions + index - i;
    const float3 p = xyz[i];
    const DockLigandAtom a = ligand[i];
    const DrusML1Topology g = graph[i];
    const int t = a.vinaType;
    const float rad = mlRadius(t, a.vdwRadius);
    const bool donor = xsIsDonor(t), acceptor = xsIsAcceptor(t);
    float3 outward = 0, center = 0;
    float own = 0, strain = 0;
    for (uint j = lane; j < counts.x; j += 32u) {
        uint bit = 1u << (j & 31u);
        float3 v = p - xyz[j];
        center += xyz[j];
        if (g.neighbors[j >> 5u] & bit) outward += v;
        if (!(g.excluded[j >> 5u] & bit)) {
            float d = length(v);
            float gap = d - rad - mlRadius(ligand[j].vinaType, ligand[j].vdwRadius);
            float overlap = min(gap + .4f, 0.f);
            strain += overlap * overlap;
            own += saturate(5.f - d);
        }
    }
    center = simd_sum(center) / float(counts.x);
    outward = mlUnit(simd_sum(outward));
    float4 carbon = 0, polarCarbon = 0, nitrogen = 0, oxygen = 0;
    float4 donors = 0, acceptors = 0, metals = 0, charged = 0;
    float4 vina = 0, hydrogen = 0, ions = 0, packing = 0, burial = 0;
    float3 asymmetry = 0;
    float hbBest = 0, polarBest = 0, metalBest = 0;
    float nearest = 8, nearestPolar = 8;
    for (uint j = lane; j < counts.y; j += 32u) {
        GridProteinAtom b = receptor[j];
        float3 v = b.position - p;
        float d2 = dot(v, v);
        if (d2 >= 64.f) continue;
        float d = sqrt(d2);
        float3 u = v / max(d, .01f);
        int s = b.vinaType;
        bool met = (b.flags & GRPROT_METAL_MASK) != 0u || s == VINA_MET_D;
        bool n = s >= VINA_N_P && s <= VINA_N_DA;
        bool o = s >= VINA_O_P && s <= VINA_O_DA;
        bool pos = (b.flags & GRPROT_FLAG_POS_CHARGED) != 0u;
        bool neg = (b.flags & GRPROT_FLAG_NEG_CHARGED) != 0u;
        float4 shell = saturate(float4(3.65f, 4.5f, 5.75f, 7.f) - d);
        if (s == VINA_C_H) carbon += shell;
        if (s == VINA_C_P) polarCarbon += shell;
        if (n) nitrogen += shell;
        if (o) oxygen += shell;
        if (xsIsDonor(s)) donors += shell;
        if (xsIsAcceptor(s)) acceptors += shell;
        if (met) metals += shell;
        if (pos || neg) charged += shell;
        nearest = min(nearest, d);
        if (n || o) nearestPolar = min(nearestPolar, d);
        VinaTerms term = vinaPairEnergyDecomposed(t, s, d);
        vina += float4(term.steric, term.hydrophobic, term.hbond, term.total);

        float gap = d - rad - mlRadius(s, b.vdwRadius);
        float contact = mlGaussian(gap / .45f);
        float close = min(0.f, gap);
        packing += float4(close * close, contact, min(0.f, gap + .4f) * min(0.f, gap + .4f),
                          (xsIsHydrophobic(t) && xsIsHydrophobic(s)) ? contact : 0.f);
        asymmetry += shell.w * u;
        float4 geom = geometry[j];
        burial += float4(shell.w, shell.y * geom.w, shell.z * abs(b.charge), shell.z * b.charge);
        if (n || o) {
            float w = mlGaussian((d - 2.85f) / .45f);
            float align = saturate((dot(u, outward) + .1f) * 1.6f)
                        * saturate((.1f - dot(u, geom.xyz)) * 1.6f);
            bool hb = xsHBondPossible(t, s);
            hydrogen += float4(w, w * align, hb ? w : 0.f, hb ? w * align : 0.f);
            polarBest = max(polarBest, w * align);
            if (hb) hbBest = max(hbBest, w * align);
        }
        if (met) metalBest = max(metalBest, mlGaussian((d - 2.3f) / .42f));
        float w = saturate(4.f - d);
        float q = a.charge * b.charge;
        ions += float4(pos ? w : 0.f, neg ? w : 0.f, q / max(1.f, d2), abs(q) * shell.y);
    }

    // The feature axis is contiguous, shared with the CUDA trainer.
    device float *out = features + index * DRUS_ML1_FEATURES;
    if (lane == 0) {
        out[0] = g.element == 6u; out[1] = g.element == 7u;
        out[2] = g.element == 8u; out[3] = g.element == 16u;
        out[4] = g.element == 15u;
        out[5] = g.element == 9u || g.element == 17u || g.element == 35u || g.element == 53u;
        out[6] = xsIsHydrophobic(t); out[7] = donor; out[8] = acceptor;
        out[9] = float(a.formalCharge); out[10] = a.charge; out[11] = a.vdwRadius;
        out[12] = float(g.degree); out[13] = float(g.unsaturated); out[14] = float(g.aromatic);
        out[15] = rad;
    }
    // Four related values are reduced together, then written by one lane.
    device float4 *vout = (device float4 *)out;
    float4 c = simd_sum(carbon), cp = simd_sum(polarCarbon);
    float4 ns = simd_sum(nitrogen), os = simd_sum(oxygen);
    float4 ds = simd_sum(donors), ac = simd_sum(acceptors);
    float4 me = simd_sum(metals), ch = simd_sum(charged);
    vina = simd_sum(vina); packing = simd_sum(packing); hydrogen = simd_sum(hydrogen);
    ions = simd_sum(ions); burial = simd_sum(burial);
    float4 best = float4(simd_max(hbBest), simd_max(polarBest), simd_max(metalBest),
                         length(simd_sum(asymmetry)) / max(1.f, burial.x));
    float4 local = float4(simd_sum(own), simd_sum(strain), simd_min(nearest), simd_min(nearestPolar));
    if (lane == 0) {
        vout[4] = c; vout[5] = cp; vout[6] = ns; vout[7] = os;
        vout[8] = ds; vout[9] = ac; vout[10] = me; vout[11] = ch;
        vout[12] = vina; vout[13] = packing; vout[14] = hydrogen;
        vout[15] = ions; vout[16] = burial; vout[17] = best; vout[18] = local;
        vout[19] = float4(length(p - center), length(p), length(center), float(counts.x));
    }
}

// Rigid, pre-relaxation interactions in Å and kcal/mol. No minimization
// results are visible to the descriptor kernels.
constant float mlKcalPerKJ = .239005736f;
constant float mlCoulomb = 138.935456f * 10.f * mlKcalPerKJ;

static inline float mlSixth(float u) {
    float cube = u * u * u;
    return cube * cube;
}

// One thread per receptor atom and pose. Sum the ligand field *before*
// estimating a displacement. This captures reinforcement and cancellation
// between sites, including opposite charges on a neutral ligand.
kernel void drusML1ReceptorResponse(
    device const float4 *protein [[buffer(0)]],     // xyz / q
    device const float4 *params [[buffer(1)]],     // sigma, sqrt(epsilon), pocket flag, restraint
    constant float4 *ligand [[buffer(2)]],         // sigma, sqrt(epsilon), q, unused
    device const float3 *positions [[buffer(3)]],
    constant uint2 &counts [[buffer(4)]],
    device float4 *response [[buffer(5)]],
    uint2 index [[thread_position_in_grid]])
{
    float4 b = protein[index.x], r = params[index.x];
    float3 field = 0, vdw = 0;
    for (uint j = 0; j < counts.x; ++j) {
        float4 a = ligand[j];
        float3 v = b.xyz - positions[index.y * counts.x + j];
        float ir = rsqrt(max(dot(v, v), .25f));
        float3 direction = v * ir * ir;
        field += mlCoulomb * a.z * b.w * ir * direction;
        float u6 = mlSixth(min(2.f, .5f * (a.x + r.x) * ir));
        float lj = (4.f * mlKcalPerKJ) * a.y * r.y * u6;
        vdw += 6.f * lj * (2.f * u6 - 1.f) * direction;
    }
    // Linear response F/k with a smooth 2 Å limit for large fields.
    float k = r.w * (.01f * mlKcalPerKJ);
    float3 dx = field / (k + .5f * length(field));
    response[index.y * counts.y + index.x] = float4(dx, length_squared(field + vdw));
}

kernel void drusML1RigidInteractions(
    device const float4 *protein [[buffer(0)]],     // xyz / q
    device const float4 *params [[buffer(1)]],
    constant float4 *ligand [[buffer(2)]],          // sigma, sqrt(epsilon), q, unused
    device const float3 *positions [[buffer(3)]],
    constant uint2 &counts [[buffer(4)]],
    device float *features [[buffer(5)]],
    device const float4 *reaction [[buffer(6)]],
    uint index [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]])
{
    float4 a = ligand[index % counts.x];
    float3 p = positions[index];
    float4 energy = 0;
    float3 force = 0;
    float4 summary = 0;
    float3 field = 0;
    float4 response = 0;
    uint offset = (index / counts.x) * counts.y;
    float2 net = 0;
    for (uint j = lane; j < counts.x; j += 32u)
        net += float2(ligand[j].z, abs(ligand[j].z));
    for (uint j = lane; j < counts.y; j += 32u) {
        float4 b = protein[j];
        float3 v = p - b.xyz;
        float d2 = max(dot(v, v), .25f);
        float ir = rsqrt(d2);
        // Same coefficients as the pocket force field, converted to Å and kcal/mol.
        float coul = mlCoulomb * a.z * b.w * ir;
        energy.x += coul;
        float3 gradient = coul * ir * ir * v;
        field += gradient;
        float f = coul;
        float4 r = params[j];
        float4 movement = reaction[offset + j];
        float delta = dot(gradient, movement.xyz);
        float ratio = .5f * (a.x + r.x) * ir;
        float full6 = mlSixth(min(1.5f, ratio));
        float ljScale = (4.f * mlKcalPerKJ) * a.y * r.y;
        response += float4(ljScale * full6 * (full6 - 1.f), movement.w, delta, abs(delta));
        if (d2 < 64.f) {
            // Bound the *input* at severe clashes. The reference energy uses
            // the unmodified OpenMM potential at the relaxed geometry.
            float u6 = mlSixth(min(1.35f, ratio));
            float lj = ljScale * u6;
            energy.y -= lj;
            energy.z += lj * u6;
            energy.w += coul;
            f += 6.f * lj * (2.f * u6 - 1.f);
            summary.x += abs(coul);
            summary.y += abs(f * ir);
            summary.z += r.z * abs(f * ir);
        }
        force += f * ir * ir * v;
    }
    energy = simd_sum(energy);
    summary = simd_sum(summary);
    force = simd_sum(force);
    field = simd_sum(field);
    response = simd_sum(response);
    // Dimensionless initial force RMS relative to the 10 kJ/(mol nm)
    // minimizer tolerance. Rounding and tiny initial bond strains can
    // differ from the compensated solver close to the threshold.
    response.y = sqrt(response.y / float(counts.x + counts.y)) / mlKcalPerKJ;
    net = simd_sum(net);
    if (lane == 0) {
        device float4 *out = (device float4 *)(features + index * DRUS_ML1_FEATURES);
        out[20] = energy;
        out[21] = float4(summary.xyz, length(force));
        out[22] = float4(a.z, net, length(field));
        out[23] = response;
    }
}

// Input-major packed matrices. One SIMD group handles each ligand atom,
// with two consecutive hidden activations per lane. All lanes participate
// in the broadcasts, even for ligands smaller than one SIMD group.
kernel void drusML1PredictAtoms(
    device const float *features [[buffer(0)]],
    constant float *weights [[buffer(1)]],
    device float2 *predictions [[buffer(2)]],
    uint index [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]])
{
    constexpr uint n = DRUS_ML1_FEATURES, h = DRUS_ML1_HIDDEN;
    static_assert(n == 96 && h == 64, "Update the packed weight layout");
    constant float *mean = weights, *scale = weights + n;
    constant float2 *first = (constant float2 *)(weights + 2 * n);
    constant float2 *bias1 = first + n * 32;
    constant float2 *second = bias1 + 32;
    constant float2 *bias2 = second + h * 32;
    constant float2 *head = bias2 + 32;
    device const float *x = features + n * index;
    float2 hidden = bias1[lane];
    for (uint base = 0; base < n; base += 32) {
        uint j = base + lane;
        float raw = x[j];
        // Fast asinh can lose the small difference between sqrt(1+x*x)
        // and |x| for large negative interaction energies. Use odd symmetry.
        float v = j < 16 ? raw : copysign(asinh(abs(raw)), raw);
        float input = clamp((v - mean[j]) * scale[j], -6.f, 6.f);
        for (uint k = 0; k < 32; ++k)
            hidden += simd_broadcast(input, k) * first[(base + k) * 32 + lane];
    }
    hidden /= 1.f + exp(-hidden);
    float2 output = bias2[lane];
    for (uint k = 0; k < 32; ++k) {
        float2 pair = simd_broadcast(hidden, k);
        output += pair.x * second[64 * k + lane];
        output += pair.y * second[64 * k + 32 + lane];
    }
    output /= 1.f + exp(-output);
    float2 terms = simd_sum(float2(dot(output, head[lane]), dot(output, head[32 + lane])));
    if (lane == 0) {
        // See train.energy_terms. x[93] is identical for every atom of
        // a pose. Below the stopping threshold the rigid estimate suffices.
        // The channel with |projection| sets the scale of the learned residual.
        float2 learned = terms + head[64];
        float energy = x[80] + x[92];
        if (x[93] > 1.f) {
            float baseline = x[80] + (min(0.f, x[92]) + x[94]);
            energy = baseline + (.25f + .0625f * x[95]) * learned.x;
        }
        predictions[index] = float2(energy, learned.y);
    }
}

kernel void drusML1PredictPoses(
    device const float2 *atoms [[buffer(0)]],
    constant uint &count [[buffer(1)]],
    device float2 *scores [[buffer(2)]],
    uint pose [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]])
{
    float2 sum = 0;
    for (uint i = lane; i < count; i += 32) sum += atoms[pose * count + i];
    sum = simd_sum(sum);
    if (lane == 0) scores[pose] = float2(sum.x, sum.y * rsqrt(float(count)));
}
