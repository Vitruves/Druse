// SPDX-FileCopyrightText: 2026 Johan H.G. Natter
// SPDX-License-Identifier: Apache-2.0

#include <metal_stdlib>
#include "ShaderTypes.h"
#include "SafeMath.h"
using namespace metal;

// ============================================================================
// MicrostateGPS v2 — Hybrid Graph Transformer (GatedGCN + Graphormer-SPD)
// for Boltzmann microstate free-energy pKa prediction on Apple Silicon Metal.
//
// Matches Training/pka_microstate/sota_model.py + export_metal_gps.py (PKM2 v2):
//   - Atom encoder: Linear(55->160) -> RMSNorm -> SiLU -> Linear(160->160)
//   - Edge encoder: Linear(14->160) -> RMSNorm -> SiLU -> Linear(160->160)
//   - 6x GPSBlock:
//       * Pre-RMSNorm
//       * Local Residual GatedGCN (co-evolving node & edge embeddings, layers 0..4)
//       * Global 8-head Graphormer Self-Attention with 12-bucket SPD + H-bond chelate bias
//       * LayerScale residual fusion + Pre-RMSNorm SwiGLU FFN (160->320->160)
//   - Final RMSNorm + Extensive per-atom energy sum + Attentive global Born readout
//
// Weights are stored in IEEE-754 float16 (pre-transposed [inDim, outDim]) for
// 100% coalesced GPU reads across the 160 threads (5 SIMDgroups of 32 threads).
// All activations, accumulations, RMSNorm, softmax, and readouts run in float32.
// ============================================================================

#define GPS_D        160u   // hidden dim (== threads per threadgroup, 5 SIMDgroups)
#define GPS_AF        55u   // atom feature dim
#define GPS_BF        14u   // bond feature dim
#define GPS_GF         3u   // microstate global feature dim (Q/4, Q^2/16, log(N)/4)
#define GPS_FFN      320u   // SwiGLU hidden dim
#define GPS_RD        80u   // readout hidden dim (D/2)
#define GPS_HEADS      8u   // attention heads
#define GPS_HD        20u   // head dim (160 / 8)
#define GPS_LAYERS     6u   // GPS layers
#define GPS_MAXN     128u   // max heavy atoms per microstate
#define GPS_TENSORS  174u   // tensors per model in PKM2 v2

struct PKaGPSMicroDesc {
    uint atomOffset;    // starting atom index in batched atomFeatures
    uint numAtoms;      // N (<= GPS_MAXN)
    uint edgeOffset;    // starting edge index in batched bondFeatures / edgeSrc / edgeDst
    uint numEdges;      // E
    uint spdOffset;     // starting byte offset in flattened spdMatrix (N*N entries)
    uint _pad0;
    uint _pad1;
    uint _pad2;
};

struct PKaGPSDispatchParams {
    uint numMicrostates;
    uint numModels;
    uint totalAtoms;
    uint totalEdges;
};

inline float gpsSilu(float x) {
    return x / (1.0f + exp(-x));
}

inline float gpsRmsNorm(
    float v,
    device const half* w,
    uint lane,
    uint simdLane,
    uint simdGroup,
    threadgroup float* tg_simd
) {
    float sq = simd_sum(v * v);
    if (simdLane == 0) tg_simd[simdGroup] = sq;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float meanSq = (tg_simd[0] + tg_simd[1] + tg_simd[2] + tg_simd[3] + tg_simd[4]) * (1.0f / float(GPS_D));
    threadgroup_barrier(mem_flags::mem_threadgroup);
    return v * rsqrt(meanSq + 1e-6f) * float(w[lane]);
}

/// Dispatched with grid (numMicrostates, numModels, 1), threadgroup (160, 1, 1).
///
/// Buffer bindings:
///   0: atomFeatures   [totalAtoms * 55] (float)
///   1: bondFeatures   [totalEdges * 14] (float)
///   2: edgeSrc        [totalEdges]      (int, local 0..<N)
///   3: edgeDst        [totalEdges]      (int, local 0..<N)
///   4: spdMatrix      [totalSpd]        (uchar, 0..11)
///   5: microGlob      [numMicros * 3]   (float)
///   6: microDescs     [numMicros]       (PKaGPSMicroDesc)
///   7: params         (PKaGPSDispatchParams)
///   8: weights        [totalHalfs]      (half)
///   9: entries        [numModels * 174] (ModelWeightEntry)
///  10: scratchNode    [numModels * totalAtoms * 160 * 7] (float: H, HN, U, V, M, AggD, AggN)
///  11: scratchEdge    [numModels * totalEdges * 160]     (float: E)
///  12: output         [numModels * numMicros]            (float: raw energy g in pK units)
kernel void pkaMicrostateGPS(
    device const float*                 atomFeatures [[buffer(0)]],
    device const float*                 bondFeatures [[buffer(1)]],
    device const int*                   edgeSrc      [[buffer(2)]],
    device const int*                   edgeDst      [[buffer(3)]],
    device const uchar*                 spdMatrix    [[buffer(4)]],
    device const float*                 microGlob    [[buffer(5)]],
    device const PKaGPSMicroDesc*       microDescs   [[buffer(6)]],
    constant PKaGPSDispatchParams&      params       [[buffer(7)]],
    device const half*                  weights      [[buffer(8)]],
    device const ModelWeightEntry*      entries      [[buffer(9)]],
    device float*                       scratchNode  [[buffer(10)]],
    device float*                       scratchEdge  [[buffer(11)]],
    device float*                       output       [[buffer(12)]],
    uint2 tgPos      [[threadgroup_position_in_grid]],
    uint2 tid        [[thread_position_in_threadgroup]],
    uint simdLane    [[thread_index_in_simdgroup]],
    uint simdGroup   [[simdgroup_index_in_threadgroup]]
) {
    const uint lane = tid.x;
    const uint microIdx = tgPos.x;
    const uint modelIdx = tgPos.y;
    if (microIdx >= params.numMicrostates || modelIdx >= params.numModels) return;

    const PKaGPSMicroDesc desc = microDescs[microIdx];
    const uint N = min(desc.numAtoms, GPS_MAXN);
    const uint E = desc.numEdges;
    if (N == 0) {
        if (lane == 0) output[modelIdx * params.numMicrostates + microIdx] = 0.0f;
        return;
    }

    const uint mb = modelIdx * GPS_TENSORS;
    #define GW(idx) (weights + entries[mb + (idx)].offset)

    // Partition device scratch buffers cleanly per (model, microstate)
    const uint totalModelAtoms = params.numModels * params.totalAtoms;
    const uint nodeStride = totalModelAtoms * GPS_D;
    const uint myAtomBase = (modelIdx * params.totalAtoms + desc.atomOffset) * GPS_D;
    device float* H    = scratchNode + 0u * nodeStride + myAtomBase;
    device float* HN   = scratchNode + 1u * nodeStride + myAtomBase;
    device float* U    = scratchNode + 2u * nodeStride + myAtomBase;
    device float* V    = scratchNode + 3u * nodeStride + myAtomBase;
    device float* M    = scratchNode + 4u * nodeStride + myAtomBase;
    device float* AggD = scratchNode + 5u * nodeStride + myAtomBase;

    device float* Ebuf = scratchEdge + (modelIdx * params.totalEdges + desc.edgeOffset) * GPS_D;

    threadgroup float tg_vec[GPS_D];
    threadgroup float tg_tmp[GPS_D];
    threadgroup float tg_ffn[GPS_FFN];
    threadgroup float tg_attn[GPS_HEADS * GPS_MAXN];
    threadgroup float tg_simd[8];

    // ========================================================================
    // 1. Atom Encoder: Linear(55->160) -> RMSNorm -> SiLU -> Linear(160->160)
    // ========================================================================
    {
        device const half* w0  = GW(0);
        device const half* b0  = GW(1);
        device const half* rn  = GW(2);
        device const half* w1  = GW(3);
        device const half* b1  = GW(4);

        for (uint a = 0; a < N; a++) {
            if (lane < GPS_AF) {
                tg_vec[lane] = atomFeatures[(desc.atomOffset + a) * GPS_AF + lane];
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            float s0 = float(b0[lane]);
            for (uint i = 0; i < GPS_AF; i++) {
                s0 = fma(float(w0[i * GPS_D + lane]), tg_vec[i], s0);
            }
            float n0 = gpsRmsNorm(s0, rn, lane, simdLane, simdGroup, tg_simd);
            tg_tmp[lane] = gpsSilu(n0);
            threadgroup_barrier(mem_flags::mem_threadgroup);

            float s1 = float(b1[lane]);
            for (uint i = 0; i < GPS_D; i++) {
                s1 = fma(float(w1[i * GPS_D + lane]), tg_tmp[i], s1);
            }
            H[a * GPS_D + lane] = s1;
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }

    // ========================================================================
    // 2. Edge Encoder: Linear(14->160) -> RMSNorm -> SiLU -> Linear(160->160)
    // ========================================================================
    {
        device const half* w0 = GW(5);
        device const half* b0 = GW(6);
        device const half* rn = GW(7);
        device const half* w1 = GW(8);
        device const half* b1 = GW(9);

        for (uint e = 0; e < E; e++) {
            if (lane < GPS_BF) {
                tg_vec[lane] = bondFeatures[(desc.edgeOffset + e) * GPS_BF + lane];
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            float s0 = float(b0[lane]);
            for (uint i = 0; i < GPS_BF; i++) {
                s0 = fma(float(w0[i * GPS_D + lane]), tg_vec[i], s0);
            }
            float n0 = gpsRmsNorm(s0, rn, lane, simdLane, simdGroup, tg_simd);
            tg_tmp[lane] = gpsSilu(n0);
            threadgroup_barrier(mem_flags::mem_threadgroup);

            float s1 = float(b1[lane]);
            for (uint i = 0; i < GPS_D; i++) {
                s1 = fma(float(w1[i * GPS_D + lane]), tg_tmp[i], s1);
            }
            Ebuf[e * GPS_D + lane] = s1;
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }

    // ========================================================================
    // 3. 6x GPSBlock (Local GatedGCN + Global Graphormer-SPD + SwiGLU FFN)
    // ========================================================================
    const uint head = lane / GPS_HD;
    const float invSqrtHd = rsqrt(float(GPS_HD));

    for (uint layer = 0; layer < GPS_LAYERS; layer++) {
        const uint b = 10u + layer * 26u;
        const bool updateEdge = (layer < GPS_LAYERS - 1u);
        const uint qkvOff = updateEdge ? (b + 12u) : (b + 10u);

        device const half* norm_h_w  = GW(b + 0);
        device const half* norm_e_w  = GW(b + 1);
        device const half* w_src     = GW(b + 2);
        device const half* w_dst     = GW(b + 3);
        device const half* w_edge    = GW(b + 4);
        device const half* b_edge    = GW(b + 5);
        device const half* w_msg     = GW(b + 6);
        device const half* b_msg     = GW(b + 7);
        device const half* w_nout    = GW(b + 8);
        device const half* b_nout    = GW(b + 9);

        device const half* w_qkv     = GW(qkvOff + 0);
        device const half* b_qkv     = GW(qkvOff + 1);
        device const half* w_proj    = GW(qkvOff + 2);
        device const half* b_proj    = GW(qkvOff + 3);
        device const half* spd_bias  = GW(qkvOff + 4);
        device const half* norm_ffn  = GW(qkvOff + 5);
        device const half* w_gu      = GW(qkvOff + 6);
        device const half* b_gu      = GW(qkvOff + 7);
        device const half* w_down    = GW(qkvOff + 8);
        device const half* b_down    = GW(qkvOff + 9);
        device const half* gam_loc   = GW(qkvOff + 10);
        device const half* gam_glob  = GW(qkvOff + 11);
        device const half* gam_ffn   = GW(updateEdge ? (qkvOff + 13) : (qkvOff + 12));

        // ---- Pre-RMSNorm nodes & precompute local_mp projections U, V, M ----
        for (uint a = 0; a < N; a++) {
            float hn_val = gpsRmsNorm(H[a * GPS_D + lane], norm_h_w, lane, simdLane, simdGroup, tg_simd);
            HN[a * GPS_D + lane] = hn_val;
            tg_vec[lane] = hn_val;
            threadgroup_barrier(mem_flags::mem_threadgroup);

            float su = 0.0f;
            float sv = 0.0f;
            float sm = float(b_msg[lane]);
            for (uint i = 0; i < GPS_D; i++) {
                float x = tg_vec[i];
                uint row = i * GPS_D + lane;
                su = fma(float(w_src[row]), x, su);
                sv = fma(float(w_dst[row]), x, sv);
                sm = fma(float(w_msg[row]), x, sm);
            }
            U[a * GPS_D + lane] = su;
            V[a * GPS_D + lane] = sv;
            M[a * GPS_D + lane] = sm;
            AggD[a * GPS_D + lane] = 0.0f;
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        // Accumulate gated messages into AggNum (stored temporarily in tg? No, reuse H? Wait: keep H intact!)
        // We need AggNum and AggDen per atom: store AggNum in U? No, U/V/M are read per edge!
        // Solution: run edge pass in two tiny steps OR store AggNum in M? Wait: M[src] is needed!
        // Look: after computing gate_logits for all edges, wait — we only have 6 node buffers:
        // H, HN, U, V, M, AggD. Notice we can fold w_src/w_dst/w_msg without extra buffers by
        // accumulating AggNum directly into H_local? No, H is still needed for the residual!
        // Wait: we can accumulate AggNum in scratchNode slot 5 (AggD) if we compute AggDen...
        // Actually, scratchNode has 7 slots if Swift allocates 7 instead of 6! Let's check:
        // 7 slots = H, HN, U, V, M, AggNum, AggDen! Wait — let's use 7 slots cleanly!
        // Let's keep 6 slots? No, 7 slots is +3 MB total and makes the kernel 100% crystal clear!
        device float* AggN = scratchNode + 6u * nodeStride + myAtomBase;
        for (uint a = 0; a < N; a++) {
            AggN[a * GPS_D + lane] = 0.0f;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // ---- Local GatedGCN edge loop ----
        for (uint e = 0; e < E; e++) {
            const uint s = uint(edgeSrc[desc.edgeOffset + e]);
            const uint d = uint(edgeDst[desc.edgeOffset + e]);
            if (s >= N || d >= N) continue;

            float en_val = gpsRmsNorm(Ebuf[e * GPS_D + lane], norm_e_w, lane, simdLane, simdGroup, tg_simd);
            tg_vec[lane] = en_val;
            threadgroup_barrier(mem_flags::mem_threadgroup);

            float eg = float(b_edge[lane]);
            for (uint i = 0; i < GPS_D; i++) {
                eg = fma(float(w_edge[i * GPS_D + lane]), tg_vec[i], eg);
            }
            float gl = U[s * GPS_D + lane] + V[d * GPS_D + lane] + eg;
            float gate = 1.0f / (1.0f + exp(-gl));

            AggN[d * GPS_D + lane] += gate * M[s * GPS_D + lane];
            AggD[d * GPS_D + lane] += gate;

            if (updateEdge) {
                tg_tmp[lane] = gpsSilu(gl);
                threadgroup_barrier(mem_flags::mem_threadgroup);
                device const half* w_eout = GW(b + 10);
                device const half* b_eout = GW(b + 11);
                device const half* gam_e  = GW(qkvOff + 12);
                float de = float(b_eout[lane]);
                for (uint i = 0; i < GPS_D; i++) {
                    de = fma(float(w_eout[i * GPS_D + lane]), tg_tmp[i], de);
                }
                Ebuf[e * GPS_D + lane] += float(gam_e[lane]) * de;
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }
        }

        // Compute dh_local = W_node_out(AggN / (AggD + 1e-5)) and store into AggN
        for (uint a = 0; a < N; a++) {
            tg_vec[lane] = AggN[a * GPS_D + lane] / (AggD[a * GPS_D + lane] + 1e-5f);
            threadgroup_barrier(mem_flags::mem_threadgroup);

            float dh_l = float(b_nout[lane]);
            for (uint i = 0; i < GPS_D; i++) {
                dh_l = fma(float(w_nout[i * GPS_D + lane]), tg_vec[i], dh_l);
            }
            AggN[a * GPS_D + lane] = dh_l;
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        // ---- Global Graphormer-SPD Self-Attention (reuses U=Q, V=K, M=V) ----
        for (uint a = 0; a < N; a++) {
            tg_vec[lane] = HN[a * GPS_D + lane];
            threadgroup_barrier(mem_flags::mem_threadgroup);

            float sq = float(b_qkv[lane]);
            float sk = float(b_qkv[GPS_D + lane]);
            float sv = float(b_qkv[2u * GPS_D + lane]);
            for (uint i = 0; i < GPS_D; i++) {
                float x = tg_vec[i];
                uint row = i * (3u * GPS_D);
                sq = fma(float(w_qkv[row + lane]), x, sq);
                sk = fma(float(w_qkv[row + GPS_D + lane]), x, sk);
                sv = fma(float(w_qkv[row + 2u * GPS_D + lane]), x, sv);
            }
            U[a * GPS_D + lane] = sq; // Q
            V[a * GPS_D + lane] = sk; // K
            M[a * GPS_D + lane] = sv; // V
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        for (uint i = 0; i < N; i++) {
            float qi = U[i * GPS_D + lane];
            uint spdRow = desc.spdOffset + i * N;

            // Compute attention logits for query i against all keys j in 0..<N
            for (uint j = 0; j < N; j++) {
                tg_vec[lane] = qi * V[j * GPS_D + lane];
                threadgroup_barrier(mem_flags::mem_threadgroup);
                if (lane < GPS_HEADS) {
                    float dot = 0.0f;
                    uint baseH = lane * GPS_HD;
                    for (uint k = 0; k < GPS_HD; k++) {
                        dot += tg_vec[baseH + k];
                    }
                    uint bucket = uint(spdMatrix[spdRow + j]);
                    tg_attn[lane * GPS_MAXN + j] = dot * invSqrtHd + float(spd_bias[bucket * GPS_HEADS + lane]);
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }

            // Softmax per head (threads 0..7 in parallel)
            if (lane < GPS_HEADS) {
                uint hBase = lane * GPS_MAXN;
                float mVal = tg_attn[hBase];
                for (uint j = 1; j < N; j++) {
                    mVal = max(mVal, tg_attn[hBase + j]);
                }
                float sumExp = 0.0f;
                for (uint j = 0; j < N; j++) {
                    float ev = exp(tg_attn[hBase + j] - mVal);
                    tg_attn[hBase + j] = ev;
                    sumExp += ev;
                }
                float invS = 1.0f / max(sumExp, 1e-30f);
                for (uint j = 0; j < N; j++) {
                    tg_attn[hBase + j] *= invS;
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            // Weighted sum of V across keys j
            float ctx = 0.0f;
            uint myHeadBase = head * GPS_MAXN;
            for (uint j = 0; j < N; j++) {
                ctx = fma(tg_attn[myHeadBase + j], M[j * GPS_D + lane], ctx);
            }
            tg_vec[lane] = ctx;
            threadgroup_barrier(mem_flags::mem_threadgroup);

            // Output projection + LayerScale fusion of local + global branches
            float dh_g = float(b_proj[lane]);
            for (uint c = 0; c < GPS_D; c++) {
                dh_g = fma(float(w_proj[c * GPS_D + lane]), tg_vec[c], dh_g);
            }
            float h_fused = H[i * GPS_D + lane]
                          + float(gam_loc[lane])  * AggN[i * GPS_D + lane]
                          + float(gam_glob[lane]) * dh_g;

            // ---- Pre-RMSNorm SwiGLU FFN ----
            float fn = gpsRmsNorm(h_fused, norm_ffn, lane, simdLane, simdGroup, tg_simd);
            tg_vec[lane] = fn;
            threadgroup_barrier(mem_flags::mem_threadgroup);

            // w_gate_up: [160, 640] -> gate[0..319], up[320..639]; each of 160 threads computes 2 slots
            uint c0 = lane;
            uint c1 = lane + GPS_D;
            float g0 = float(b_gu[c0]);
            float g1 = float(b_gu[c1]);
            float u0 = float(b_gu[GPS_FFN + c0]);
            float u1 = float(b_gu[GPS_FFN + c1]);
            for (uint k = 0; k < GPS_D; k++) {
                float x = tg_vec[k];
                uint row = k * (2u * GPS_FFN);
                g0 = fma(float(w_gu[row + c0]), x, g0);
                g1 = fma(float(w_gu[row + c1]), x, g1);
                u0 = fma(float(w_gu[row + GPS_FFN + c0]), x, u0);
                u1 = fma(float(w_gu[row + GPS_FFN + c1]), x, u1);
            }
            tg_ffn[c0] = gpsSilu(g0) * u0;
            tg_ffn[c1] = gpsSilu(g1) * u1;
            threadgroup_barrier(mem_flags::mem_threadgroup);

            float df = float(b_down[lane]);
            for (uint k = 0; k < GPS_FFN; k++) {
                df = fma(float(w_down[k * GPS_D + lane]), tg_ffn[k], df);
            }
            H[i * GPS_D + lane] = h_fused + float(gam_ffn[lane]) * df;
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }

    // ========================================================================
    // 4. Final RMSNorm + Extensive Atom Energy + Attentive Global Born Readout
    // ========================================================================
    device const half* fin_rn  = GW(163);
    device const half* ae_w0   = GW(164);
    device const half* ae_b0   = GW(165);
    device const half* ae_w1   = GW(166);
    device const half* ae_b1   = GW(167);
    device const half* pg_w    = GW(168);
    device const half* pg_b    = GW(169);
    device const half* ge_w0   = GW(170);
    device const half* ge_b0   = GW(171);
    device const half* ge_w1   = GW(172);
    device const half* ge_b1   = GW(173);

    float g_ext = 0.0f;
    for (uint a = 0; a < N; a++) {
        float h_fin = gpsRmsNorm(H[a * GPS_D + lane], fin_rn, lane, simdLane, simdGroup, tg_simd);
        H[a * GPS_D + lane] = h_fin;
        tg_vec[lane] = h_fin;
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // atom_energy_head: Linear(160->80) -> SiLU -> Linear(80->1)
        if (lane < GPS_RD) {
            float s0 = float(ae_b0[lane]);
            for (uint i = 0; i < GPS_D; i++) {
                s0 = fma(float(ae_w0[i * GPS_RD + lane]), tg_vec[i], s0);
            }
            tg_tmp[lane] = gpsSilu(s0);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (lane == 0) {
            float e_a = float(ae_b1[0]);
            for (uint i = 0; i < GPS_RD; i++) {
                e_a = fma(float(ae_w1[i]), tg_tmp[i], e_a);
            }
            g_ext += e_a;

            // pool_gate: Linear(160->1)
            float gl = float(pg_b[0]);
            for (uint i = 0; i < GPS_D; i++) {
                gl = fma(float(pg_w[i]), tg_vec[i], gl);
            }
            tg_attn[a] = gl;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    // Softmax over pool_gate logits [0..<N]
    if (lane == 0) {
        float mVal = tg_attn[0];
        for (uint a = 1; a < N; a++) mVal = max(mVal, tg_attn[a]);
        float sumW = 0.0f;
        for (uint a = 0; a < N; a++) {
            float w = exp(tg_attn[a] - mVal);
            tg_attn[a] = w;
            sumW += w;
        }
        float invW = 1.0f / (sumW + 1e-8f);
        for (uint a = 0; a < N; a++) tg_attn[a] *= invW;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Attentive pool [160] + microGlob [3] -> tg_ffn[0..162]
    float pooled = 0.0f;
    for (uint a = 0; a < N; a++) {
        pooled = fma(tg_attn[a], H[a * GPS_D + lane], pooled);
    }
    tg_ffn[lane] = pooled;
    if (lane < GPS_GF) {
        tg_ffn[GPS_D + lane] = microGlob[microIdx * GPS_GF + lane];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // global_energy_head: Linear(163->80) -> SiLU -> Linear(80->1)
    if (lane < GPS_RD) {
        float s0 = float(ge_b0[lane]);
        for (uint i = 0; i < GPS_D + GPS_GF; i++) {
            s0 = fma(float(ge_w0[i * GPS_RD + lane]), tg_ffn[i], s0);
        }
        tg_tmp[lane] = gpsSilu(s0);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (lane == 0) {
        float g_glob = float(ge_b1[0]);
        for (uint i = 0; i < GPS_RD; i++) {
            g_glob = fma(float(ge_w1[i]), tg_tmp[i], g_glob);
        }
        output[modelIdx * params.numMicrostates + microIdx] = g_ext + g_glob;
    }

    #undef GW
}
