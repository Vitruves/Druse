// SPDX-FileCopyrightText: 2026 Johan H.G. Natter
// SPDX-License-Identifier: Apache-2.0

// PIGNet2Compute.metal — Physics-Informed Graph Neural Network scoring on Metal GPU
//
// Setup embeds both molecules once. Encode transforms each pose's ligand.
// Project and Update alternate for the three interaction layers. A final
// projection splits both pair heads into their protein and ligand halves,
// then Score evaluates the physical potential across all pairs.
//
// Architecture: feat_dim=47, hidden=128, 3× GatedGAT + 3× InteractionNet + physics head
// Score output: sum(E_vdw + E_hbond + E_metal + E_hydrophobic) / rotor_penalty
//
// Reference: PIGNet2 (Phys.-Informed GNN, Moon et al. 2022)

#include <metal_stdlib>
#include <metal_simdgroup_matrix>
#include "ShaderTypes.h"
#include "SafeMath.h"
using namespace metal;

// ============================================================================
// Weight tensor indices (must match export_pignet2_weights.py EXPORT_WEIGHT_ORDER)
// ============================================================================

// Scalar physics coefficients
#define PW_HBOND_COEFF        0   // [1]
#define PW_HYDROPHOBIC_COEFF  1   // [1]
#define PW_ROTOR_COEFF        2   // [1]
#define PW_METAL_COEFF        3   // [1]
#define PW_IONIC_COEFF        4   // [1] (unused)

// Embedding
#define PW_EMBED_W            5   // [128, 47]

// Intra GatedGAT layer 0
#define PW_GAT0_W2            6   // [128, 128]
#define PW_GAT0_W1_W          7   // [128, 128]
#define PW_GAT0_W1_B          8   // [128]
#define PW_GAT0_GATE_W        9   // [1, 256]
#define PW_GAT0_GATE_B       10   // [1]

// Intra GatedGAT layer 1
#define PW_GAT1_W2           11
#define PW_GAT1_W1_W         12
#define PW_GAT1_W1_B         13
#define PW_GAT1_GATE_W       14
#define PW_GAT1_GATE_B       15

// Intra GatedGAT layer 2
#define PW_GAT2_W2           16
#define PW_GAT2_W1_W         17
#define PW_GAT2_W1_B         18
#define PW_GAT2_GATE_W       19
#define PW_GAT2_GATE_B       20

// Inter InteractionNet layer 0
#define PW_INT0_W1_W         21   // [128, 128]
#define PW_INT0_W1_B         22   // [128]
#define PW_INT0_W2_W         23   // [128, 128]
#define PW_INT0_W2_B         24   // [128]
#define PW_INT0_RNN_WIH      25   // [384, 128]  GRU weight_ih
#define PW_INT0_RNN_WHH      26   // [384, 128]  GRU weight_hh
#define PW_INT0_RNN_BIH      27   // [384]       GRU bias_ih
#define PW_INT0_RNN_BHH      28   // [384]       GRU bias_hh

// Inter InteractionNet layer 1
#define PW_INT1_W1_W         29
#define PW_INT1_W1_B         30
#define PW_INT1_W2_W         31
#define PW_INT1_W2_B         32
#define PW_INT1_RNN_WIH      33
#define PW_INT1_RNN_WHH      34
#define PW_INT1_RNN_BIH      35
#define PW_INT1_RNN_BHH      36

// Inter InteractionNet layer 2
#define PW_INT2_W1_W         37
#define PW_INT2_W1_B         38
#define PW_INT2_W2_W         39
#define PW_INT2_W2_B         40
#define PW_INT2_RNN_WIH      41
#define PW_INT2_RNN_WHH      42
#define PW_INT2_RNN_BIH      43
#define PW_INT2_RNN_BHH      44

// nn_vdw_epsilon: Linear(256,128) → ReLU → Linear(128,1) → Sigmoid
#define PW_EPS_L0_W          45   // [128, 256]
#define PW_EPS_L0_B          46   // [128]
#define PW_EPS_L2_W          47   // [1, 128]
#define PW_EPS_L2_B          48   // [1]

// nn_dvdw: Linear(256,128) → ReLU → Linear(128,1) → Tanh (dev_vdw_radii_coeff=0.0 in Morse)
#define PW_DVDW_L0_W         49   // [128, 256]
#define PW_DVDW_L0_B         50   // [128]
#define PW_DVDW_L2_W         51   // [1, 128]
#define PW_DVDW_L2_B         52   // [1]

// nn_vdw_width (Morse): Linear(256,128) → ReLU → Linear(128,1) → Sigmoid → scale [1.0, 2.0]
#define PW_WIDTH_L0_W        53   // [128, 256]
#define PW_WIDTH_L0_B        54   // [128]
#define PW_WIDTH_L2_W        55   // [1, 128]
#define PW_WIDTH_L2_B        56   // [1]

// nn_vdw_radius (Morse): Linear(256,128) → ReLU → Linear(128,1) → ReLU
#define PW_RAD_L0_W          57   // [128, 256]
#define PW_RAD_L0_B          58   // [128]
#define PW_RAD_L2_W          59   // [1, 128]
#define PW_RAD_L2_B          60   // [1]

// Atom aux flag bits
#define PIG_FLAG_METAL       0x1u
#define PIG_FLAG_H_DONOR     0x2u
#define PIG_FLAG_H_ACCEPTOR  0x4u
#define PIG_FLAG_HYDROPHOBIC 0x8u

// ============================================================================
// Helper: weight access
// ============================================================================

inline device const float* pigGetWeight(
    device const float *weights,
    constant ModelWeightEntry *entries,
    uint index)
{
    return weights + entries[index].offset;
}

// ============================================================================
// Helper: Linear layer (thread → thread)
// ============================================================================

inline void pigLinear(
    thread float *out,
    thread const float *in_ptr,
    device const float *W,
    device const float *b,
    uint outDim, uint inDim)
{
    for (uint i = 0; i < outDim; i++) {
        float sum = b ? b[i] : 0.0f;
        for (uint j = 0; j < inDim; j++) {
            sum += W[i * inDim + j] * in_ptr[j];
        }
        out[i] = sum;
    }
}

// ============================================================================
// Helpers: GatedGAT (PIGNet2 layers/gated_gat.py)
// ============================================================================
//
// Reference (PyG, add_self_loops=True, aggr="sum"):
//   Wx      = W1(x)
//   E_ij    = Wx_i^T W2 Wx_j + Wx_j^T W2 Wx_i            (symmetrized)
//   A_ij    = softmax_j(E_ij) over in-edges j->i plus the self-loop
//   x'_i    = relu(sum_j A_ij Wx_j)
//   z_i     = sigmoid(gate([x_i, x'_i]))
//   out_i   = z_i x_i + (1 - z_i) x'_i
//
// E_ij = Wx_j . u_i with u_i = (W2 + W2^T) Wx_i, so each atom needs one
// matvec for u_i and a single dot product per neighbour. Wx is computed once
// per atom per layer by the caller and shared by every neighbour that reads it.

// u = (W2 + W2^T) * Wx
inline void pigGATSymVec(thread float *u, thread const float *Wx, device const float *W2)
{
    constexpr uint D = PIG_DIM;
    for (uint d = 0; d < D; d++) {
        float sum = 0.0f;
        for (uint k = 0; k < D; k++) {
            sum += (W2[d * D + k] + W2[k * D + d]) * Wx[k];
        }
        u[d] = sum;
    }
}

// Streaming (online) softmax accumulation of one neighbour's Wx_j.
template <typename WxPtr>
inline void pigGATAccumulate(
    thread const float *u, WxPtr Wx_j,
    thread float &runMax, thread float &runSum, thread float *acc)
{
    constexpr uint D = PIG_DIM;
    float score = 0.0f;
    for (uint d = 0; d < D; d++) score += Wx_j[d] * u[d];
    if (score > runMax) {
        float rescale = exp(runMax - score);
        runSum *= rescale;
        for (uint d = 0; d < D; d++) acc[d] *= rescale;
        runMax = score;
    }
    float w = exp(score - runMax);
    runSum += w;
    for (uint d = 0; d < D; d++) acc[d] += w * Wx_j[d];
}

// x_prime = relu(acc / sum); out = z * x_self + (1 - z) * x_prime.
// `x_out` may alias `x_self` (element-wise update after z is known).
inline void pigGATFinish(
    thread float *x_out, thread const float *x_self,
    thread float *acc, float runSum,
    device const float *gate_w, device const float *gate_b)
{
    constexpr uint D = PIG_DIM;
    float inv_sum = 1.0f / max(runSum, 1e-30f);
    float z_val = gate_b[0];
    for (uint d = 0; d < D; d++) {
        acc[d] = max(acc[d] * inv_sum, 0.0f);
        z_val += gate_w[d] * x_self[d] + gate_w[D + d] * acc[d];
    }
    float z = 1.0f / (1.0f + exp(-z_val));
    for (uint d = 0; d < D; d++) {
        x_out[d] = z * x_self[d] + (1.0f - z) * acc[d];
    }
}

// ============================================================================
// Helper: Morse potential (PIGNet2-Morse variant)
// ============================================================================
//
// E = epsilon * min((1 - exp(-A*(D-R)))^2 - 1, PIG_VDW_CLAMP)
// With short-range variant: if D <= R, use short_range_A instead of A.
// As in PIGNet2 physics.morse_potential, the clamp applies to the unitless
// Morse term BEFORE scaling by the well depth epsilon.

inline float pigMorsePotential(float D, float R, float epsilon, float A) {
    float use_A = (D > R) ? A : PIG_SHORT_RANGE_A;
    float x = 1.0f - exp(-use_A * (D - R));
    return epsilon * min(x * x - 1.0f, PIG_VDW_CLAMP);
}

// ============================================================================
// Helper: Linear potential (H-bond, metal, hydrophobic)
// ============================================================================

inline float pigLinearPotential(float D, float R, float minima, float c1, float c2) {
    float e = (D - R - c2) / (c1 - c2);
    e = clamp(e, 0.0f, 1.0f);
    return e * minima;
}

// ============================================================================
// Helper: Quaternion rotation
// ============================================================================

inline float3 pigQuatRotate(float4 q, float3 v) {
    float3 u = q.xyz;
    float s = q.w;
    return 2.0f * dot(u, v) * u + (s * s - dot(u, u)) * v + 2.0f * s * cross(u, v);
}

// ============================================================================
// Helper: Apply torsions
// ============================================================================

inline void pigApplyTorsions(
    thread float3 *pos, uint nAtoms,
    device const DockPose &pose,
    constant TorsionEdge *edges,
    constant int32_t *movingIdx,
    uint nTorsions)
{
    for (uint t = 0; t < nTorsions; t++) {
        constant TorsionEdge &edge = edges[t];
        float angle = pose.torsions[t];
        if (abs(angle) < 1e-6f) continue;

        if (uint(edge.atom1) >= nAtoms || uint(edge.atom2) >= nAtoms) continue;
        float3 axisOrigin = pos[edge.atom1];
        float3 axisDir = pos[edge.atom2] - axisOrigin;
        if (dot(axisDir, axisDir) < 1e-12f) continue;
        axisDir = normalize(axisDir);
        float cosA = cos(angle), sinA = sin(angle);

        for (int32_t mi = 0; mi < edge.movingCount; mi++) {
            int32_t ai = movingIdx[edge.movingStart + mi];
            if (ai < 0 || uint(ai) >= nAtoms) continue;
            float3 rel = pos[ai] - axisOrigin;
            float d = dot(rel, axisDir);
            float3 proj = axisDir * d;
            float3 perp = rel - proj;
            float3 w = cross(axisDir, perp);
            pos[ai] = axisOrigin + proj + perp * cosA + w * sinA;
        }
    }
}


// ============================================================================
// Kernel 0: ONE-TIME Setup — embed protein AND ligand + 3× GatedGAT intra-conv
// ============================================================================
//
// Dispatched once as a SINGLE threadgroup. Both protein and ligand intra-GNN
// embeddings are pose-independent, so hoisting ligand Phase A here removes it
// from every pose evaluation in `pignet2Score`.
//
// Output setup buffer layout (all in floats):
//   [0 .. P*128)           : protein embeddings after 3x GatedGAT
//   [P*128 .. (P+L)*128)   : ligand embeddings after 3x GatedGAT

static inline void pigRunIntraGAT(
    constant float              *features,
    uint                         N,
    constant PIGNet2Edge        *edges,
    uint                         numEdges,
    device const float          *weights,
    constant ModelWeightEntry *weightEntries,
    device float                *outEmbed,
    device float                *scratchBuffer,
    uint                         tid,
    uint                         tgSize)
{
    constexpr uint D = PIG_DIM;

    device const float *embed_w = pigGetWeight(weights, weightEntries, PW_EMBED_W);
    for (uint a = tid; a < N; a += tgSize) {
        constant float *feat = features + a * PIG_FEAT_DIM;
        for (uint i = 0; i < D; i++) {
            float sum = 0.0f;
            for (uint j = 0; j < PIG_FEAT_DIM; j++) {
                sum += embed_w[i * PIG_FEAT_DIM + j] * feat[j];
            }
            outEmbed[a * D + i] = sum;
        }
    }

    uint gatWeightIdx[5 * 3] = {
        PW_GAT0_W2, PW_GAT0_W1_W, PW_GAT0_W1_B, PW_GAT0_GATE_W, PW_GAT0_GATE_B,
        PW_GAT1_W2, PW_GAT1_W1_W, PW_GAT1_W1_B, PW_GAT1_GATE_W, PW_GAT1_GATE_B,
        PW_GAT2_W2, PW_GAT2_W1_W, PW_GAT2_W1_B, PW_GAT2_GATE_W, PW_GAT2_GATE_B,
    };

    for (uint layer = 0; layer < PIG_N_GNN; layer++) {
        device const float *W2_ptr = pigGetWeight(weights, weightEntries, gatWeightIdx[layer * 5 + 0]);
        device const float *W1_w   = pigGetWeight(weights, weightEntries, gatWeightIdx[layer * 5 + 1]);
        device const float *W1_b   = pigGetWeight(weights, weightEntries, gatWeightIdx[layer * 5 + 2]);
        device const float *gate_w = pigGetWeight(weights, weightEntries, gatWeightIdx[layer * 5 + 3]);
        device const float *gate_b = pigGetWeight(weights, weightEntries, gatWeightIdx[layer * 5 + 4]);

        threadgroup_barrier(mem_flags::mem_device);

        for (uint a = tid; a < N; a += tgSize) {
            float x_a[PIG_DIM];
            for (uint d = 0; d < D; d++) x_a[d] = outEmbed[a * D + d];
            float wx[PIG_DIM];
            pigLinear(wx, x_a, W1_w, W1_b, D, D);
            for (uint d = 0; d < D; d++) scratchBuffer[a * D + d] = wx[d];
        }

        threadgroup_barrier(mem_flags::mem_device);

        for (uint a = tid; a < N; a += tgSize) {
            float x_self[PIG_DIM], Wx_self[PIG_DIM];
            for (uint d = 0; d < D; d++) {
                x_self[d] = outEmbed[a * D + d];
                Wx_self[d] = scratchBuffer[a * D + d];
            }
            float u[PIG_DIM];
            pigGATSymVec(u, Wx_self, W2_ptr);

            float acc[PIG_DIM];
            for (uint d = 0; d < D; d++) acc[d] = 0.0f;
            float runMax = -1e30f;
            float runSum = 0.0f;

            pigGATAccumulate(u, (thread const float *)Wx_self, runMax, runSum, acc);
            for (uint e = 0; e < numEdges; e++) {
                if (edges[e].dst == a && edges[e].src < N) {
                    pigGATAccumulate(u, (device const float *)(scratchBuffer + uint(edges[e].src) * D),
                                     runMax, runSum, acc);
                }
            }

            pigGATFinish(x_self, x_self, acc, runSum, gate_w, gate_b);
            for (uint d = 0; d < D; d++) outEmbed[a * D + d] = x_self[d];
        }
    }
}

kernel void pignet2Setup(
    constant float                 *protFeatures   [[buffer(0)]],   // [P, 47]
    device const float             *weights        [[buffer(1)]],
    constant ModelWeightEntry    *weightEntries  [[buffer(2)]],
    constant PIGNet2Params         &params         [[buffer(3)]],
    device float                   *setupBuffer    [[buffer(4)]],   // [P+L, 128] output
    constant PIGNet2Edge           *protEdges      [[buffer(5)]],   // protein intra edges
    device float                   *scratchBuffer  [[buffer(6)]],   // [max(P,L), 128] Wx scratch
    constant float                 *ligFeatures    [[buffer(7)]],   // [L, 47]
    constant PIGNet2Edge           *ligEdges       [[buffer(8)]],   // ligand intra edges
    uint                            tid            [[thread_position_in_grid]],
    uint                            tgSize         [[threads_per_threadgroup]])
{
    uint P = params.numProteinAtoms;
    uint L = params.numLigandAtoms;
    constexpr uint D = PIG_DIM;

    pigRunIntraGAT(protFeatures, P, protEdges, params.numProtIntraEdges,
                   weights, weightEntries, setupBuffer, scratchBuffer, tid, tgSize);

    threadgroup_barrier(mem_flags::mem_device);

    pigRunIntraGAT(ligFeatures, L, ligEdges, params.numLigIntraEdges,
                   weights, weightEntries, setupBuffer + P * D, scratchBuffer, tid, tgSize);
}


// ============================================================================
// Kernel 1: Per-Pose Ligand Position Transform
// ============================================================================

kernel void pignet2Encode(
    device DockPose                *poses          [[buffer(0)]],
    constant DockLigandAtom        *ligandAtoms    [[buffer(1)]],
    constant GAParams              &gaParams       [[buffer(2)]],
    constant TorsionEdge           *torsionEdges   [[buffer(3)]],
    constant int32_t               *movingIndices  [[buffer(4)]],
    constant PIGNet2Params         &pigParams      [[buffer(5)]],
    device float                   *intermediates  [[buffer(6)]],
    constant GridParams            &gridParams     [[buffer(7)]],
    uint                            tid            [[thread_position_in_grid]])
{
    if (tid >= gaParams.populationSize) return;

    uint L = pigParams.numLigandAtoms;
    uint nTorsions = min(gaParams.numTorsions, 32u);

    float3 ligPositions[PIG_MAX_LIG];
    device const DockPose &pose = poses[tid];
    for (uint a = 0; a < L; a++) {
        ligPositions[a] = pigQuatRotate(pose.rotation, ligandAtoms[a].position) + pose.translation;
    }
    pigApplyTorsions(ligPositions, L, pose, torsionEdges, movingIndices, nTorsions);

    device float *myPos = intermediates + tid * L * 3u;
    for (uint a = 0; a < L; a++) {
        myPos[a * 3 + 0] = ligPositions[a].x;
        myPos[a * 3 + 1] = ligPositions[a].y;
        myPos[a * 3 + 2] = ligPositions[a].z;
    }

    float3 gridMin = gridParams.origin;
    float3 gridMax = gridParams.origin + float3(gridParams.dims - 1u) * gridParams.spacing;
    float oopTotal = 0.0f;
    for (uint a = 0; a < L; a++) {
        float3 r = ligPositions[a];
        float3 belowMin = max(gridMin - r, float3(0.0f));
        float3 aboveMax = max(r - gridMax, float3(0.0f));
        float3 d = belowMin + aboveMax;
        oopTotal += dot(d, d);
    }
    poses[tid].clashPenalty = oopTotal * 10.0f;
}


// ============================================================================
// InteractionNet: one 32-lane SIMD group per eight atoms per pose
// ============================================================================

// Eight independent atoms share one SIMD-group matrix tile. The inputs are
// row-major. Linear weights are stored as [out, in], hence the transpose.
static_assert(PIG_DIM == 128u, "One SIMD group covers four channels per lane");
constant constexpr uint pigTile = 8u;
constant constexpr uint pigTileElements = pigTile * PIG_DIM;

inline void pigReadTile(device const float *source, uint rows,
                        threadgroup float *tile, uint lane)
{
    for (uint k = lane; k < pigTileElements; k += 32u)
        tile[k] = k < rows * PIG_DIM ? source[k] : 0.0f;
    simdgroup_barrier(mem_flags::mem_threadgroup);
}

inline void pigProjectTile(threadgroup const float *tile,
                           device const float *weight, uint stride,
                           threadgroup float *out)
{
    for (uint col = 0; col < PIG_DIM; col += 32u) {
        simdgroup_float8x8 acc[4];
        for (uint k = 0; k < 4; ++k)
            acc[k] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        for (uint j = 0; j < PIG_DIM; j += 8u) {
            simdgroup_float8x8 a;
            simdgroup_load(a, tile+j, PIG_DIM);
            for (uint k = 0; k < 4; ++k) {
                simdgroup_float8x8 w;
                simdgroup_load(w, weight+(col+k*8u)*stride+j, stride, ulong2(0), true);
                simdgroup_multiply_accumulate(acc[k], a, w, acc[k]);
            }
        }
        for (uint k = 0; k < 4; ++k)
            simdgroup_store(acc[k], out+col+k*8u, PIG_DIM);
    }
    simdgroup_barrier(mem_flags::mem_threadgroup);
}

// Calculate the six GRU projections together. The SIMD group only needs
// temporary storage for one output tile per gate, not six full embeddings.
inline void pigGRUTile(threadgroup const float *hidden, threadgroup const float *message,
                       device const float *wih, device const float *whh,
                       device const float *bih, device const float *bhh,
                       threadgroup float *gates, device float *out, uint rows, uint lane)
{
    constexpr uint D = PIG_DIM;
    for (uint col = 0; col < D; col += 8u) {
        simdgroup_float8x8 input[3], recurrent[3];
        for (uint gate = 0; gate < 3u; ++gate) {
            input[gate] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
            recurrent[gate] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        }
        for (uint k = 0; k < D; k += 8u) {
            simdgroup_float8x8 x, h;
            simdgroup_load(x, message+k, D);
            simdgroup_load(h, hidden+k, D);
            for (uint gate = 0; gate < 3u; ++gate) {
                const uint offset = (gate*D+col)*D+k;
                simdgroup_float8x8 wi, wh;
                simdgroup_load(wi, wih+offset, D, ulong2(0), true);
                simdgroup_load(wh, whh+offset, D, ulong2(0), true);
                simdgroup_multiply_accumulate(input[gate], x, wi, input[gate]);
                simdgroup_multiply_accumulate(recurrent[gate], h, wh, recurrent[gate]);
            }
        }
        for (uint gate = 0; gate < 3u; ++gate) {
            simdgroup_store(input[gate], gates+gate*64u, 8u);
            simdgroup_store(recurrent[gate], gates+(gate+3u)*64u, 8u);
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
        for (uint t = lane; t < rows*8u; t += 32u) {
            const uint d = col + t%8u;
            const uint idx = (t/8u)*D+d;
            const float r = 1.0f/(1.0f+exp(-((gates[t]+bih[d])+(gates[192u+t]+bhh[d]))));
            const float z = 1.0f/(1.0f+exp(-((gates[64u+t]+bih[D+d])+(gates[256u+t]+bhh[D+d]))));
            const float n = safeTanh(gates[128u+t]+bih[2*D+d] + r*(gates[320u+t]+bhh[2*D+d]));
            out[idx] = (1-z)*n + z*hidden[idx];
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
    }
}

// Each dispatch covers ceil((P+L)/8) SIMD groups per pose. Per-pose scratch
// contains the current hidden states and the W2 messages. In the last pass
// those same two slices become the two halves of the physics head.
kernel void pignet2Project(
    device const float *weights                  [[buffer(2)]],
    constant ModelWeightEntry *weightEntries    [[buffer(3)]],
    constant PIGNet2Params &params                [[buffer(4)]],
    device const float *setup                     [[buffer(6)]],
    device float *scratch                         [[buffer(10)]],
    constant uint &layer                          [[buffer(7)]],
    uint2 group [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]])
{
    constexpr uint D = PIG_DIM;
    const uint P = params.numProteinAtoms;
    const uint n = P + params.numLigandAtoms;
    const uint row = group.x * pigTile;
    threadgroup float tile[pigTileElements], out[pigTileElements];
    if (layer < PIG_N_GNN) {
        const uint rows = min(pigTile, n-row);
        device float *x = scratch + group.y*2*n*D + row*D;
        device float *proj = x+n*D;
        pigReadTile(layer == 0 ? setup+row*D : x, rows, tile, lane);
        const uint base = PW_INT0_W1_W + layer*8u;
        device const float *w = pigGetWeight(weights, weightEntries, base+2);
        device const float *b = pigGetWeight(weights, weightEntries, base+3);
        pigProjectTile(tile, w, D, out);
        for (uint k = lane; k < rows*D; k += 32u)
            proj[k] = out[k]+b[k%D];
    } else {
        // A tile can straddle the protein/ligand boundary. Padded
        // protein and ligand tiles are dispatched separately for this phase.
        const uint proteinTiles = (P + pigTile - 1) / pigTile;
        const bool protein = group.x < proteinTiles;
        const uint offset = protein ? row : P + (group.x - proteinTiles) * pigTile;
        const uint count = min(pigTile, (protein ? P : n)-offset);
        device float *src = scratch + group.y*2*n*D + offset*D;
        pigReadTile(src, count, tile, lane);
        for (uint head = 0; head < 2; ++head) {
            uint wIdx = head ? PW_WIDTH_L0_W : PW_EPS_L0_W;
            device const float *w = pigGetWeight(weights, weightEntries, wIdx);
            device const float *b = pigGetWeight(weights, weightEntries, wIdx+1);
            pigProjectTile(tile, w+(protein ? D : 0u), D*2u, out);
            device float *dest = src + head*n*D;
            for (uint k = lane; k < count*D; k += 32u)
                dest[k] = out[k]+(protein ? b[k%D] : 0.0f);
            simdgroup_barrier(mem_flags::mem_threadgroup);
        }
    }
}

inline float3 pigPosition(device const float *positions, uint i) {
    return float3(positions[3*i], positions[3*i+1], positions[3*i+2]);
}

kernel void pignet2Update(
    device const float *protPositions             [[buffer(1)]],
    device const float *weights                   [[buffer(2)]],
    constant ModelWeightEntry *weightEntries     [[buffer(3)]],
    constant PIGNet2Params &params                 [[buffer(4)]],
    device const float *intermediates              [[buffer(5)]],
    device const float *setup                      [[buffer(6)]],
    device float *scratch                          [[buffer(10)]],
    constant uint &layer                           [[buffer(7)]],
    uint2 group [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]])
{
    constexpr uint D = PIG_DIM;
    const uint P = params.numProteinAtoms;
    const uint L = params.numLigandAtoms;
    const uint n = P+L;
    const uint row = group.x*pigTile;
    const uint rows = min(pigTile, n-row);
    const uint base = PW_INT0_W1_W + layer*8u;
    device const float *w1 = pigGetWeight(weights, weightEntries, base);
    device const float *b1 = pigGetWeight(weights, weightEntries, base+1u);
    device float *x = scratch + group.y*2*n*D + row*D;
    device const float *messages = scratch + (layer == 0 ? 1u : 2*group.y+1u)*n*D;
    device const float *ligPositions = intermediates + group.y * L * 3u;
    threadgroup float hidden[pigTileElements], input[pigTileElements], gates[6u*64u];
    pigReadTile(layer == 0 ? setup+row*D : x, rows, hidden, lane);
    pigProjectTile(hidden, w1, D, input);

    // Enumerate neighbors in blocks of 32 using one bit per edge. There is
    // no edge-list truncation and the traversal order is deterministic.
    for (uint i = 0; i < rows; ++i) {
        const uint atom = row+i;
        const bool protein = atom < P;
        const float3 origin = protein ? pigPosition(protPositions,atom) : pigPosition(ligPositions,atom-P);
        const uint count = protein ? L : P;
        device const float *neighbors = protein ? ligPositions : protPositions;
        device const float *other = messages+(protein ? P : 0u)*D;
        float4 maximum = -INFINITY;
        bool found = false;
        for (uint start = 0; start < count; start += 32u) {
            const uint j = start+lane;
            const float3 delta = j < count ? pigPosition(neighbors,j)-origin : float3(0);
            const float d2 = dot(delta,delta);
            const bool hit = j < count && d2 >= PIG_INTERACT_MIN * PIG_INTERACT_MIN
                && d2 <= PIG_INTER_CUTOFF * PIG_INTER_CUTOFF;
            uint mask = simd_sum(hit ? 1u << lane : 0u);
            while (mask) {
                device const float *v = other+(start+ctz(mask))*D+lane;
                maximum = max(maximum, float4(v[0],v[32],v[64],v[96]));
                mask &= mask-1;
                found = true;
            }
        }
        for (uint k = 0; k < 4; ++k) {
            const uint d = lane + k*32u;
            input[i*D+d] = max((input[i*D+d]+b1[d])+(found ? maximum[k] : 0.0f), 0.0f);
        }
    }
    simdgroup_barrier(mem_flags::mem_threadgroup);
    pigGRUTile(hidden, input, pigGetWeight(weights, weightEntries, base+4),
               pigGetWeight(weights, weightEntries, base+5),
               pigGetWeight(weights, weightEntries, base+6),
               pigGetWeight(weights, weightEntries, base+7), gates, x, rows, lane);
}

// Each of up to eight SIMD groups processes a disjoint set of ligand rows.
// The first group also computes the clash penalty in the original order.
kernel void pignet2Score(
    device DockPose                *poses           [[buffer(0)]],
    constant float                 *protPositions   [[buffer(1)]],   // [P, 3]
    device const float             *weights         [[buffer(2)]],
    constant ModelWeightEntry    *weightEntries   [[buffer(3)]],
    constant PIGNet2Params         &params          [[buffer(4)]],
    device const float             *intermediates   [[buffer(5)]],   // per-pose lig positions
    constant PIGNet2AtomAux        *protAux         [[buffer(8)]],   // [P] protein atom aux
    constant PIGNet2AtomAux        *ligAux          [[buffer(9)]],   // [L] ligand atom aux
    device const float             *poseScratch     [[buffer(10)]],  // [batch, 2, P+L, D]
    uint                            tgIdx           [[threadgroup_position_in_grid]],
    uint                            lane            [[thread_index_in_simdgroup]],
    uint                            group           [[simdgroup_index_in_threadgroup]],
    uint                            groups          [[simdgroups_per_threadgroup]])
{
    uint poseIdx = tgIdx;

    uint P = params.numProteinAtoms;
    uint L = params.numLigandAtoms;
    constexpr uint D = PIG_DIM;

    device const float *prot_eps_proj = poseScratch + poseIdx*2u*(P+L)*D;
    device const float *prot_width_proj = prot_eps_proj+(P+L)*D;
    device const float *myLigPos = intermediates + poseIdx * L * 3u;
    device const float *hbond_coeff_ptr = pigGetWeight(weights, weightEntries, PW_HBOND_COEFF);
    device const float *hydro_coeff_ptr = pigGetWeight(weights, weightEntries, PW_HYDROPHOBIC_COEFF);
    device const float *rotor_coeff_ptr = pigGetWeight(weights, weightEntries, PW_ROTOR_COEFF);
    device const float *metal_coeff_ptr = pigGetWeight(weights, weightEntries, PW_METAL_COEFF);
    float hbond_coeff2 = hbond_coeff_ptr[0] * hbond_coeff_ptr[0];
    float hydro_coeff2 = hydro_coeff_ptr[0] * hydro_coeff_ptr[0];
    float rotor_coeff2 = rotor_coeff_ptr[0] * rotor_coeff_ptr[0];
    float metal_coeff2 = metal_coeff_ptr[0] * metal_coeff_ptr[0];

    static_assert(PIG_DEV_VDW_COEFF == 0.0f,
                  "pignet2Score assumes dev_vdw_radii_coeff == 0 (nn_dvdw head not evaluated)");
    static_assert(D == 128u, "pignet2Score cooperative dot assumes PIG_DIM == 128");

    device const float *eps_l2_w   = pigGetWeight(weights, weightEntries, PW_EPS_L2_W);
    device const float *eps_l2_b   = pigGetWeight(weights, weightEntries, PW_EPS_L2_B);
    device const float *width_l2_w = pigGetWeight(weights, weightEntries, PW_WIDTH_L2_W);
    device const float *width_l2_b = pigGetWeight(weights, weightEntries, PW_WIDTH_L2_B);
    const float eps_b0 = eps_l2_b[0];
    const float width_b0 = width_l2_b[0];

    // Preload the 128-element L2 weight vectors once into 4 registers per lane (coalesced).
    float ew0 = eps_l2_w[lane], ew1 = eps_l2_w[lane + 32u], ew2 = eps_l2_w[lane + 64u], ew3 = eps_l2_w[lane + 96u];
    float ww0 = width_l2_w[lane], ww1 = width_l2_w[lane + 32u], ww2 = width_l2_w[lane + 64u], ww3 = width_l2_w[lane + 96u];

    // Each SIMD group processes a disjoint set of ligand rows `la`. All 32 lanes cooperate on
    // each (la, pa) pair so `prot_eps_proj` / `prot_width_proj` reads are 100% coalesced (4B stride
    // instead of 512B stride), and protein clash is fused into the same pass with zero duplicate O(L*P).
    float group_vdw = 0.0f;
    float group_hbond = 0.0f;
    float group_metal = 0.0f;
    float group_hydro = 0.0f;
    float group_clash = 0.0f;

    for (uint la = group; la < L; la += groups) {
        device const float *lig_eps = prot_eps_proj + (P + la) * D;
        device const float *lig_width = prot_width_proj + (P + la) * D;
        float le0 = lig_eps[lane], le1 = lig_eps[lane + 32u], le2 = lig_eps[lane + 64u], le3 = lig_eps[lane + 96u];
        float lw0 = lig_width[lane], lw1 = lig_width[lane + 32u], lw2 = lig_width[lane + 64u], lw3 = lig_width[lane + 96u];

        float3 lpos = float3(myLigPos[la * 3u], myLigPos[la * 3u + 1u], myLigPos[la * 3u + 2u]);
        uint lig_flags = ligAux[la].flags;
        float lig_vdw = ligAux[la].vdwRadius;
        bool lig_metal = (lig_flags & PIG_FLAG_METAL) != 0u;
        bool lig_hbd   = (lig_flags & PIG_FLAG_H_DONOR) != 0u;
        bool lig_hba   = (lig_flags & PIG_FLAG_H_ACCEPTOR) != 0u;
        bool lig_hydro = (lig_flags & PIG_FLAG_HYDROPHOBIC) != 0u;

        for (uint pa = 0u; pa < P; pa++) {
            float3 ppos = float3(protPositions[pa * 3u], protPositions[pa * 3u + 1u], protPositions[pa * 3u + 2u]);
            float3 delta = lpos - ppos;
            float dist2 = dot(delta, delta);

            if (dist2 < 4.0f && lane == 0u) {
                float overlap = 2.0f - sqrt(max(dist2, 1e-8f));
                group_clash += 50.0f * overlap * overlap;
            }
            if (dist2 < (PIG_INTERACT_MIN * PIG_INTERACT_MIN)) continue;

            uint prot_flags = protAux[pa].flags;
            float prot_vdw  = protAux[pa].vdwRadius;
            bool prot_metal = (prot_flags & PIG_FLAG_METAL) != 0u;
            bool prot_hbd   = (prot_flags & PIG_FLAG_H_DONOR) != 0u;
            bool prot_hba   = (prot_flags & PIG_FLAG_H_ACCEPTOR) != 0u;
            bool prot_hydro = (prot_flags & PIG_FLAG_HYDROPHOBIC) != 0u;

            float R = lig_vdw + prot_vdw;
            float dist = sqrt(dist2);

            if (!lig_metal && !prot_metal) {
                device const float *pe = prot_eps_proj + pa * D;
                device const float *pw = prot_width_proj + pa * D;
                float eps_part = fma(ew0, max(le0 + pe[lane], 0.0f),
                                 fma(ew1, max(le1 + pe[lane + 32u], 0.0f),
                                 fma(ew2, max(le2 + pe[lane + 64u], 0.0f),
                                     ew3 * max(le3 + pe[lane + 96u], 0.0f))));
                float wid_part = fma(ww0, max(lw0 + pw[lane], 0.0f),
                                 fma(ww1, max(lw1 + pw[lane + 32u], 0.0f),
                                 fma(ww2, max(lw2 + pw[lane + 64u], 0.0f),
                                     ww3 * max(lw3 + pw[lane + 96u], 0.0f))));
                float eps_raw = eps_b0 + simd_sum(eps_part);
                float width_raw = width_b0 + simd_sum(wid_part);
                if (lane == 0u) {
                    float epsilon    = (1.0f / (1.0f + exp(-eps_raw)))   * (PIG_VDW_EPS_HI   - PIG_VDW_EPS_LO)   + PIG_VDW_EPS_LO;
                    float morseWidth = (1.0f / (1.0f + exp(-width_raw))) * (PIG_VDW_WIDTH_HI - PIG_VDW_WIDTH_LO) + PIG_VDW_WIDTH_LO;
                    group_vdw += pigMorsePotential(dist, R, epsilon, morseWidth);
                }
            }

            if (lane == 0u) {
                bool hbond_mask = ((lig_hbd && !lig_metal) && (prot_hba && !prot_metal))
                               || ((prot_hbd && !prot_metal) && (lig_hba && !lig_metal));
                if (hbond_mask) {
                    group_hbond += pigLinearPotential(dist, R, -hbond_coeff2, PIG_HBOND_C1, PIG_HBOND_C2);
                }

                bool metal_mask = (lig_metal && (prot_hba && !prot_metal))
                               || (prot_metal && (lig_hba && !lig_metal));
                if (metal_mask) {
                    group_metal += pigLinearPotential(dist, R, -metal_coeff2, PIG_METAL_C1, PIG_METAL_C2);
                }

                if (lig_hydro && prot_hydro) {
                    group_hydro += pigLinearPotential(dist, R, -hydro_coeff2, PIG_HYDRO_C1, PIG_HYDRO_C2);
                }
            }
        }
    }

    threadgroup float4 partial[8];
    threadgroup float partialClash[8];
    if (lane == 0u) {
        partial[group] = float4(group_vdw, group_hbond, group_metal, group_hydro);
        partialClash[group] = group_clash;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (group != 0u || lane != 0u) return;
    float4 energy = partial[0];
    float proteinClashPenalty = partialClash[0];
    for (uint g = 1; g < groups; ++g) {
        energy += partial[g];
        proteinClashPenalty += partialClash[g];
    }
    float E_vdw = energy.x;
    float E_hbond = energy.y;
    float E_metal = energy.z;
    float E_hydrophobic = energy.w;
    float penalty = 1.0f + rotor_coeff2 * float(params.numRotatableBonds);
    E_vdw /= penalty;
    E_hbond /= penalty;
    E_metal /= penalty;
    E_hydrophobic /= penalty;

    float total = E_vdw + E_hbond + E_metal + E_hydrophobic;
    float oopPenalty = poses[poseIdx].clashPenalty;
    float clashPenalty = oopPenalty + proteinClashPenalty;

    poses[poseIdx].energy = total + clashPenalty;
    poses[poseIdx].stericEnergy = E_vdw;
    poses[poseIdx].hydrophobicEnergy = E_hydrophobic;
    poses[poseIdx].hbondEnergy = E_hbond + E_metal;
    poses[poseIdx].torsionPenalty = penalty;
    poses[poseIdx].drusinaCorrection = E_metal;
    poses[poseIdx].clashPenalty = clashPenalty;
}
