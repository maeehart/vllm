// k_moe.hip: gfx1201 fused decode MoE for Qwen4 (M=1..2, 256 experts, top-8).
//
// Two launches per layer, replacing router gate GEMM + topk_softmax + Triton
// fused_moe_kernel_gptq_awq (gate/up) + silu_and_mul + fused_moe_kernel_gptq_awq
// (down) + moe_sum:
//   1. k_moe_router_sh: bf16 gate linear 2048->256 for M rows (32 blocks x 8 warps,
//      one warp per output column; bf16 logits written to scratch).
//   2. k_moe_experts_sh: 64 blocks x 256 threads (512 warps).
//      - every block recomputes top-8 softmax (renormalized) from logits in
//        thread 0 and builds the union of distinct selected experts (<=16);
//      - phase G: warps split over (union expert, j=0..255) tasks, compute
//        gate row j and up row 256+j W4A16 (group 32 symmetric int4, nibble -
//        8 times bf16 scale rounded to bf16) for all tokens using that expert,
//        then silu_mul (gate/up rounded bf16; silu rounded bf16; times up ->
//        bf16) into act[token][slot][256] scratch;
//      - one sense-reversing grid barrier;
//      - phase D: warps split over the 2048 down columns; each column loops
//        the union experts, W4A16 down (K=256) for both tokens using it,
//        multiplies by the f32 topk weight, rounds to bf16, accumulates f32
//        over experts, final bf16.
// Reference semantics from vLLM fused_moe_kernel_gptq_awq (round weight to bf16
// before dot; accumulator f32; mul routed weight in f32; moe_sum f32 sum of
// bf16 expert outputs). Validated against refdump layer 4 shapes.
// Own run, gfx1201.

#include <torch/csrc/stable/accelerator.h>
#include <torch/csrc/stable/tensor.h>
#include <torch/headeronly/core/ScalarType.h>
#include <torch/headeronly/util/Exception.h>

#include <cuda_runtime.h>
#include <tuple>
#include <vector>

#include "core/cuda_compat.h"
#include "core/utils.hpp"
#include "ops_stable.h"
#include "torch_utils.h"

#include <hip/hip_runtime.h>
#include <cstdint>

#define MOE_NB 64
#define MOE_NT 512
#define MOE_NW 16
#define ROUTER_NW 8
#define MOE_HID 2048
#define MOE_NE 256
#define MOE_TOP 8
#define MOE_INTER 256
#define MOE_W13_ROWS 512
#define MOE_W13_BYTES 1024   // K=2048 int4
#define MOE_W13_SCALES 64    // K/32
#define MOE_W2_BYTES 128     // K=256 int4
#define MOE_W2_SCALES 8      // K/32

__device__ unsigned int g_moe_sh_arrive = 0;
__device__ unsigned int g_moe_sh_gen = 0;

__device__ __forceinline__ float sh_dot2_bf16(unsigned int a, unsigned int b, float acc) {
    asm("v_dot2_f32_bf16 %0, %1, %2, %0" : "+v"(acc) : "v"(a), "v"(b));
    return acc;
}
__device__ __forceinline__ float sh_hsum32(float v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) v += __shfl_down(v, off, 32);
    return v;
}
__device__ __forceinline__ float sh_bf16_to_f(unsigned short h) {
    union { unsigned int u; float f; } v;
    v.u = (unsigned int) h << 16;
    return v.f;
}
__device__ __forceinline__ unsigned short sh_f_to_bf16(float f) {
    union { unsigned int u; float f; } v;
    v.f = f;
    unsigned int r = v.u + 0x7fffu + ((v.u >> 16) & 1u);
    return (unsigned short) (r >> 16);
}
__device__ __forceinline__ unsigned int sh_pack_bf16_pair(unsigned short a, unsigned short b) {
    return (unsigned int) a | ((unsigned int) b << 16);
}
#define SH_DOT4(av, wv, acc) \
    acc = sh_dot2_bf16((av).x, (wv).x, acc); \
    acc = sh_dot2_bf16((av).y, (wv).y, acc); \
    acc = sh_dot2_bf16((av).z, (wv).z, acc); \
    acc = sh_dot2_bf16((av).w, (wv).w, acc);

// Dequantise one 4-byte packed word (8 nibbles = 8 consecutive K values) with
// one group-32 bf16 scale into 4 packed bf16 pairs.
__device__ __forceinline__ void sh_unpack8(unsigned int pw, float sc, uint4 & out) {
    unsigned int * o = (unsigned int *) &out;
    #pragma unroll
    for (int p = 0; p < 4; ++p) {
        unsigned int lo = (pw >> (8 * p)) & 0xFu;
        unsigned int hi = (pw >> (8 * p + 4)) & 0xFu;
        float f0 = ((float) lo - 8.0f) * sc;
        float f1 = ((float) hi - 8.0f) * sc;
        o[p] = sh_pack_bf16_pair(sh_f_to_bf16(f0), sh_f_to_bf16(f1));
    }
}

extern "C" __global__ void k_moe_router_sh(
        const unsigned short * __restrict__ x,        // [M][2048] bf16
        const unsigned short * __restrict__ w_gate,   // [256][2048] bf16
        unsigned short * __restrict__ logits,         // [M][256] bf16
        int M)
{
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    const int gwarp = blockIdx.x * ROUTER_NW + warp;
    if (gwarp >= MOE_NE) return;
    const int col = gwarp;
    const unsigned short * wrow = w_gate + (size_t) col * MOE_HID;
    float a0 = 0.f, a1 = 0.f;
    for (int k0 = 0; k0 < MOE_HID; k0 += 256) {
        const int kk = k0 + lane * 8;
        const uint4 wv = *(const uint4 *) (wrow + kk);
        const uint4 xv0 = *(const uint4 *) (x + kk);
        SH_DOT4(xv0, wv, a0);
        if (M > 1) {
            const uint4 xv1 = *(const uint4 *) (x + MOE_HID + kk);
            SH_DOT4(xv1, wv, a1);
        }
    }
    a0 = sh_hsum32(a0);
    a1 = sh_hsum32(a1);
    if (lane == 0) {
        logits[col] = sh_f_to_bf16(a0);
        if (M > 1) logits[MOE_NE + col] = sh_f_to_bf16(a1);
    }
}

extern "C" __global__ void k_moe_experts_sh(
        const unsigned short * __restrict__ x,        // [M][2048] bf16
        const unsigned short * __restrict__ logits,   // [M][256] bf16
        const uint8_t * __restrict__ w13,             // [256][512][1024] uint8
        const unsigned short * __restrict__ s13,      // [256][512][64] bf16
        const uint8_t * __restrict__ w2,              // [256][2048][128] uint8
        const unsigned short * __restrict__ s2,       // [256][2048][8] bf16
        unsigned short * __restrict__ act,            // [M*8][256] bf16 scratch
        unsigned short * __restrict__ out,            // [M][2048] bf16
        const unsigned short * __restrict__ s_gu,     // [512][2048] bf16 shared gate_up
        const unsigned short * __restrict__ s_down,   // [2048][256] bf16 shared down
        const unsigned short * __restrict__ s_gate,   // [2048] bf16 shared gate
        unsigned short * __restrict__ sh_act,         // [M][256] bf16 scratch
        unsigned short * __restrict__ sh_out,         // [M][2048] bf16 output
        int M)
{
    __shared__ int s_top_ids[2][8];
    __shared__ float s_top_w[2][8];
    __shared__ float s_top_v[2][8];
    __shared__ int s_uids[16];
    __shared__ int s_s0[16];
    __shared__ int s_s1[16];
    __shared__ float s_w0[16];
    __shared__ float s_w1[16];
    __shared__ int s_D;
    __shared__ unsigned int s_mygen;
    __shared__ float s_pg0[MOE_NW], s_pu0[MOE_NW], s_pg1[MOE_NW], s_pu1[MOE_NW];
    __shared__ unsigned short s_sig[2];

    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int gwarp = blockIdx.x * MOE_NW + warp;
    const int nwarp = gridDim.x * MOE_NW;
    if (tid == 0) s_mygen = *(volatile unsigned int *) &g_moe_sh_gen;

    // Top-8 per token entirely in warp 0: each lane owns 8 logits and a
    // warp max-reduction runs 8 selection rounds with shuffles only. This
    // removes 32 block-wide barriers (measured ~13 us in v5).
    if (warp == 0) {
        for (int t = 0; t < M; ++t) {
            float val[8];
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                val[j] = sh_bf16_to_f(logits[t * MOE_NE + lane * 8 + j]);
            }
            for (int k = 0; k < 8; ++k) {
                float bv = val[0];
                int bi = 0;
                #pragma unroll
                for (int j = 1; j < 8; ++j) {
                    if (val[j] > bv) { bv = val[j]; bi = j; }
                }
                int gidx = lane * 8 + bi;
                #pragma unroll
                for (int off = 16; off > 0; off >>= 1) {
                    const float ov = __shfl_down(bv, off, 32);
                    const int oi = __shfl_down(gidx, off, 32);
                    if (ov > bv || (ov == bv && oi < gidx)) { bv = ov; gidx = oi; }
                }
                const int win = __shfl_sync(0xffffffffffffffffULL, gidx, 0);
                const float wv = __shfl_sync(0xffffffffffffffffULL, bv, 0);
                if (lane == 0) {
                    s_top_ids[t][k] = win;
                    s_top_v[t][k] = wv;
                }
                const int local = win - lane * 8;
                if (local >= 0 && local < 8) val[local] = -1.0e38f;
            }
            if (lane == 0) {
                const float mx = s_top_v[t][0];
                float ex[8];
                float sum = 0.f;
                #pragma unroll
                for (int k = 0; k < 8; ++k) {
                    ex[k] = __expf(s_top_v[t][k] - mx);
                    sum += ex[k];
                }
                #pragma unroll
                for (int k = 0; k < 8; ++k) s_top_w[t][k] = ex[k] / sum;
            }
        }
    }
    __syncthreads();
    if (warp == 0) {
        if (lane < 8) {
            s_uids[lane] = s_top_ids[0][lane];
            s_s0[lane] = lane;
            s_s1[lane] = -1;
            s_w0[lane] = s_top_w[0][lane];
            s_w1[lane] = 0.f;
        }
        if (M > 1) {
            const int e1 = (lane < 8) ? s_top_ids[1][lane] : -1;
            int match = -1;
            if (lane < 8) {
                #pragma unroll
                for (int m = 0; m < 8; ++m) {
                    if (s_uids[m] == e1) { match = m; break; }
                }
            }
            const int um = ((lane < 8) && match < 0) ? 1 : 0;
            int pos = 0, total = 0;
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                const int mj = __shfl_sync(0xffffffffffffffffULL, um, j);
                if (j < lane) pos += mj;
                total += mj;
            }
            if (lane < 8) {
                if (match >= 0) {
                    s_s1[match] = lane;
                    s_w1[match] = s_top_w[1][lane];
                } else {
                    const int u = 8 + pos;
                    s_uids[u] = e1;
                    s_s0[u] = -1;
                    s_w0[u] = 0.f;
                    s_s1[u] = lane;
                    s_w1[u] = s_top_w[1][lane];
                }
            }
            if (lane == 0) s_D = 8 + total;
        } else {
            if (lane == 0) s_D = 8;
        }
    }
    __syncthreads();
    const int D = s_D;

    // ---- shared expert phase S1: gate/up + silu_mul, 4 warps per j ----
    {
        const int j_s = blockIdx.x * (MOE_NW / 4) + (warp >> 2);
        const int slice = warp & 3;
        const unsigned short * wg_s = s_gu + (size_t) j_s * MOE_HID;
        const unsigned short * wu_s = s_gu + (size_t) (MOE_INTER + j_s) * MOE_HID;
        const int k0 = slice * 512 + lane * 8;
        uint4 wg0 = *(const uint4 *) (wg_s + k0);
        uint4 wg1 = *(const uint4 *) (wg_s + k0 + 256);
        uint4 wu0 = *(const uint4 *) (wu_s + k0);
        uint4 wu1 = *(const uint4 *) (wu_s + k0 + 256);
        uint4 x0a = *(const uint4 *) (x + k0);
        uint4 x0b = *(const uint4 *) (x + k0 + 256);
        float g0 = 0.f, u0 = 0.f, g1 = 0.f, u1 = 0.f;
        SH_DOT4(x0a, wg0, g0); SH_DOT4(x0b, wg1, g0);
        SH_DOT4(x0a, wu0, u0); SH_DOT4(x0b, wu1, u0);
        if (M > 1) {
            uint4 x1a = *(const uint4 *) (x + MOE_HID + k0);
            uint4 x1b = *(const uint4 *) (x + MOE_HID + k0 + 256);
            SH_DOT4(x1a, wg0, g1); SH_DOT4(x1b, wg1, g1);
            SH_DOT4(x1a, wu0, u1); SH_DOT4(x1b, wu1, u1);
        }
        g0 = sh_hsum32(g0); u0 = sh_hsum32(u0);
        g1 = sh_hsum32(g1); u1 = sh_hsum32(u1);
        if (lane == 0) {
            s_pg0[warp] = g0; s_pu0[warp] = u0;
            s_pg1[warp] = g1; s_pu1[warp] = u1;
        }
        if (warp == 0) {
            float gg0 = 0.f, gg1 = 0.f;
            for (int kk = 0; kk < MOE_HID; kk += 256) {
                const uint4 wv = *(const uint4 *) (s_gate + kk + lane * 8);
                const uint4 xv0 = *(const uint4 *) (x + kk + lane * 8);
                SH_DOT4(xv0, wv, gg0);
                if (M > 1) {
                    const uint4 xv1 = *(const uint4 *) (x + MOE_HID + kk + lane * 8);
                    SH_DOT4(xv1, wv, gg1);
                }
            }
            gg0 = sh_hsum32(gg0);
            gg1 = sh_hsum32(gg1);
            if (lane == 0) {
                const float gf = sh_bf16_to_f(sh_f_to_bf16(gg0));
                s_sig[0] = sh_f_to_bf16(1.f / (1.f + __expf(-gf)));
                if (M > 1) {
                    const float gf1 = sh_bf16_to_f(sh_f_to_bf16(gg1));
                    s_sig[1] = sh_f_to_bf16(1.f / (1.f + __expf(-gf1)));
                }
            }
        }
    }
    __syncthreads();
    {
        const int j_s = blockIdx.x * (MOE_NW / 4) + (warp >> 2);
        const int slice = warp & 3;
        if (slice == 0 && lane == 0) {
            const int wb = warp;
            const float g0 = s_pg0[wb] + s_pg0[wb + 1] + s_pg0[wb + 2] + s_pg0[wb + 3];
            const float u0 = s_pu0[wb] + s_pu0[wb + 1] + s_pu0[wb + 2] + s_pu0[wb + 3];
            const float gf0 = sh_bf16_to_f(sh_f_to_bf16(g0));
            const float uf0 = sh_bf16_to_f(sh_f_to_bf16(u0));
            const float gs0 = sh_bf16_to_f(sh_f_to_bf16(gf0 / (1.f + __expf(-gf0))));
            sh_act[j_s] = sh_f_to_bf16(gs0 * uf0);
            if (M > 1) {
                const float g1 = s_pg1[wb] + s_pg1[wb + 1] + s_pg1[wb + 2] + s_pg1[wb + 3];
                const float u1 = s_pu1[wb] + s_pu1[wb + 1] + s_pu1[wb + 2] + s_pu1[wb + 3];
                const float gf1 = sh_bf16_to_f(sh_f_to_bf16(g1));
                const float uf1 = sh_bf16_to_f(sh_f_to_bf16(u1));
                const float gs1 = sh_bf16_to_f(sh_f_to_bf16(gf1 / (1.f + __expf(-gf1))));
                sh_act[MOE_INTER + j_s] = sh_f_to_bf16(gs1 * uf1);
            }
        }
    }

    // ---- phase G: W4A16 gate/up + silu_mul, one task per (token, slot, j) ----
    // 16 (M=2) or 8 (M=1) token-slot pairs x 256 j = 4096/2048 equal-cost
    // tasks, so every warp gets exactly 4 or 2 tasks (no dual-token task
    // imbalance; overlapping experts read their weights twice, ~1.6% extra).
    const int ntasks = M * MOE_TOP * MOE_INTER;
    for (int task = gwarp; task < ntasks; task += nwarp) {
        const int ts = task >> 8;
        const int j = task & 255;
        const int t = ts >> 3;
        const int slot = ts & 7;
        const int e = s_top_ids[t][slot];
        const uint8_t * wg = w13 + ((size_t) e * MOE_W13_ROWS + j) * MOE_W13_BYTES;
        const uint8_t * wu = w13 + ((size_t) e * MOE_W13_ROWS + (MOE_INTER + j)) * MOE_W13_BYTES;
        const unsigned short * sg = s13 + ((size_t) e * MOE_W13_ROWS + j) * MOE_W13_SCALES;
        const unsigned short * su = s13 + ((size_t) e * MOE_W13_ROWS + (MOE_INTER + j)) * MOE_W13_SCALES;
        unsigned int pg8[8], pu8[8];
        unsigned short sg8[8], su8[8];
        #pragma unroll
        for (int c = 0; c < 8; ++c) {
            const int boff = c * 128 + lane * 4;
            const int gidx = c * 8 + (lane >> 2);
            pg8[c] = *(const unsigned int *) (wg + boff);
            pu8[c] = *(const unsigned int *) (wu + boff);
            sg8[c] = sg[gidx];
            su8[c] = su[gidx];
        }
        const unsigned short * xt = x + (size_t) t * MOE_HID;
        float g = 0.f, u = 0.f;
        #pragma unroll
        for (int c = 0; c < 8; ++c) {
            const int k0 = c * 256;
            uint4 wgp, wup;
            sh_unpack8(pg8[c], sh_bf16_to_f(sg8[c]), wgp);
            sh_unpack8(pu8[c], sh_bf16_to_f(su8[c]), wup);
            const uint4 xv = *(const uint4 *) (xt + k0 + lane * 8);
            SH_DOT4(xv, wgp, g);
            SH_DOT4(xv, wup, u);
        }
        g = sh_hsum32(g);
        u = sh_hsum32(u);
        if (lane == 0) {
            const float gf = sh_bf16_to_f(sh_f_to_bf16(g));
            const float uf = sh_bf16_to_f(sh_f_to_bf16(u));
            const float gs = sh_bf16_to_f(sh_f_to_bf16(gf * (1.f / (1.f + __expf(-gf)))));
            act[(t * 8 + slot) * MOE_INTER + j] = sh_f_to_bf16(gs * uf);
        }
    }

    // ---- grid barrier (sense-reversing, graph safe) ----
    __syncthreads();
    if (tid == 0) {
        __threadfence();
        if (atomicAdd(&g_moe_sh_arrive, 1u) == gridDim.x - 1) {
            atomicExch(&g_moe_sh_arrive, 0u);
            __threadfence();
            atomicAdd(&g_moe_sh_gen, 1u);
        } else {
            while (*(volatile unsigned int *) &g_moe_sh_gen == s_mygen) {
                __builtin_amdgcn_s_sleep(32);
            }
            __threadfence();
        }
    }
    __syncthreads();

    // ---- phase D: W4A16 down + f32 routing weight + bf16 round + f32 sum ----
    // Each of the 512 warps owns 4 contiguous output columns (512*4=2048).
    // For each union expert it loads all 4 packed rows + scales together and
    // reuses the two token activation rows across the 4 columns.
    const int colbase = gwarp * 2;
    if (colbase < MOE_HID) {
        const uint4 sa0 = *(const uint4 *) (sh_act + lane * 8);
        uint4 sa1;
        if (M > 1) sa1 = *(const uint4 *) (sh_act + MOE_INTER + lane * 8);
        float acc0[2], acc1[2];
        #pragma unroll
        for (int c = 0; c < 2; ++c) { acc0[c] = 0.f; acc1[c] = 0.f; }
        for (int u = 0; u < D; ++u) {
            const int e = s_uids[u];
            const int s0 = s_s0[u];
            const int s1 = s_s1[u];
            unsigned int pw[2];
            float sc[2];
            #pragma unroll
            for (int c = 0; c < 2; ++c) {
                const int col = colbase + c;
                const uint8_t * wrow = w2 + ((size_t) e * MOE_HID + col) * MOE_W2_BYTES;
                const unsigned short * srow = s2 + ((size_t) e * MOE_HID + col) * MOE_W2_SCALES;
                pw[c] = *(const unsigned int *) (wrow + lane * 4);
                sc[c] = sh_bf16_to_f(srow[lane >> 2]);
            }
            uint4 av0, av1;
            if (s0 >= 0) av0 = *(const uint4 *) (act + s0 * MOE_INTER + lane * 8);
            if (s1 >= 0) av1 = *(const uint4 *) (act + (8 + s1) * MOE_INTER + lane * 8);
            float d0[2], d1[2];
            #pragma unroll
            for (int c = 0; c < 2; ++c) {
                uint4 wp;
                sh_unpack8(pw[c], sc[c], wp);
                d0[c] = 0.f; d1[c] = 0.f;
                if (s0 >= 0) SH_DOT4(av0, wp, d0[c]);
                if (s1 >= 0) SH_DOT4(av1, wp, d1[c]);
            }
            #pragma unroll
            for (int c = 0; c < 2; ++c) {
                d0[c] = sh_hsum32(d0[c]);
                d1[c] = sh_hsum32(d1[c]);
            }
            if (lane == 0) {
                #pragma unroll
                for (int c = 0; c < 2; ++c) {
                    if (s0 >= 0) acc0[c] += sh_bf16_to_f(sh_f_to_bf16(d0[c] * s_w0[u]));
                    if (s1 >= 0) acc1[c] += sh_bf16_to_f(sh_f_to_bf16(d1[c] * s_w1[u]));
                }
            }
        }
        if (lane == 0) {
            #pragma unroll
            for (int c = 0; c < 2; ++c) {
                const int col = colbase + c;
                out[col] = sh_f_to_bf16(acc0[c]);
                if (M > 1) out[MOE_HID + col] = sh_f_to_bf16(acc1[c]);
            }
        }
        const float sig0 = sh_bf16_to_f(s_sig[0]);
        const float sig1 = (M > 1) ? sh_bf16_to_f(s_sig[1]) : 1.f;
        #pragma unroll
        for (int c = 0; c < 2; ++c) {
            const int col = colbase + c;
            const uint4 wv = *(const uint4 *) (s_down + (size_t) col * MOE_INTER + lane * 8);
            float d0 = 0.f, d1 = 0.f;
            SH_DOT4(sa0, wv, d0);
            if (M > 1) SH_DOT4(sa1, wv, d1);
            d0 = sh_hsum32(d0);
            d1 = sh_hsum32(d1);
            if (lane == 0) {
                sh_out[col] = sh_f_to_bf16(sh_bf16_to_f(sh_f_to_bf16(d0)) * sig0);
                if (M > 1) sh_out[MOE_HID + col] = sh_f_to_bf16(sh_bf16_to_f(sh_f_to_bf16(d1)) * sig1);
            }
        }
    }
}

extern "C" void moe_decode_shared_launch(
        const void * x, const void * w_gate,
        const void * w13, const void * s13,
        const void * w2, const void * s2,
        const void * s_gu, const void * s_down, const void * s_gate,
        void * logits, void * act, void * out,
        void * sh_act, void * sh_out,
        int M, void * stream) {
    k_moe_router_sh<<<32, 256, 0, (hipStream_t) stream>>>(
        (const unsigned short *) x, (const unsigned short *) w_gate,
        (unsigned short *) logits, M);
    k_moe_experts_sh<<<MOE_NB, MOE_NT, 0, (hipStream_t) stream>>>(
        (const unsigned short *) x, (const unsigned short *) logits,
        (const uint8_t *) w13, (const unsigned short *) s13,
        (const uint8_t *) w2, (const unsigned short *) s2,
        (unsigned short *) act, (unsigned short *) out,
        (const unsigned short *) s_gu, (const unsigned short *) s_down,
        (const unsigned short *) s_gate,
        (unsigned short *) sh_act, (unsigned short *) sh_out, M);
}


std::tuple<torch::stable::Tensor, torch::stable::Tensor> moe_decode_shared_bf16(
    const torch::stable::Tensor& x, const torch::stable::Tensor& w_gate,
    const torch::stable::Tensor& w13, const torch::stable::Tensor& s13,
    const torch::stable::Tensor& w2, const torch::stable::Tensor& s2,
    const torch::stable::Tensor& s_gu, const torch::stable::Tensor& s_down,
    const torch::stable::Tensor& s_gate) {
  using torch::headeronly::ScalarType;
  STD_TORCH_CHECK(x.is_cuda() && x.dim() == 2 && x.size(1) == 2048 &&
                      x.is_contiguous() &&
                      x.scalar_type() == ScalarType::BFloat16,
                  "moe_decode_shared_bf16 x must be contiguous bf16 [M,2048]");
  STD_TORCH_CHECK(w_gate.is_contiguous() && w_gate.dim() == 2 &&
                      w_gate.size(0) == 256 && w_gate.size(1) == 2048 &&
                      w_gate.scalar_type() == ScalarType::BFloat16,
                  "moe_decode_shared_bf16 w_gate must be bf16 [256,2048]");
  STD_TORCH_CHECK(w13.is_contiguous() && w13.dim() == 3 &&
                      w13.size(0) == 256 && w13.size(1) == 512 &&
                      w13.size(2) == 1024 &&
                      w13.scalar_type() == ScalarType::UInt8,
                  "moe_decode_shared_bf16 w13 must be uint8 [256,512,1024]");
  STD_TORCH_CHECK(s13.is_contiguous() && s13.dim() == 3 &&
                      s13.size(0) == 256 && s13.size(1) == 512 &&
                      s13.size(2) == 64 &&
                      s13.scalar_type() == ScalarType::BFloat16,
                  "moe_decode_shared_bf16 s13 must be bf16 [256,512,64]");
  STD_TORCH_CHECK(w2.is_contiguous() && w2.dim() == 3 && w2.size(0) == 256 &&
                      w2.size(1) == 2048 && w2.size(2) == 128 &&
                      w2.scalar_type() == ScalarType::UInt8,
                  "moe_decode_shared_bf16 w2 must be uint8 [256,2048,128]");
  STD_TORCH_CHECK(s2.is_contiguous() && s2.dim() == 3 && s2.size(0) == 256 &&
                      s2.size(1) == 2048 && s2.size(2) == 8 &&
                      s2.scalar_type() == ScalarType::BFloat16,
                  "moe_decode_shared_bf16 s2 must be bf16 [256,2048,8]");
  STD_TORCH_CHECK(s_gu.is_contiguous() && s_gu.dim() == 2 &&
                      s_gu.size(0) == 512 && s_gu.size(1) == 2048 &&
                      s_gu.scalar_type() == ScalarType::BFloat16,
                  "moe_decode_shared_bf16 s_gu must be bf16 [512,2048]");
  STD_TORCH_CHECK(s_down.is_contiguous() && s_down.dim() == 2 &&
                      s_down.size(0) == 2048 && s_down.size(1) == 256 &&
                      s_down.scalar_type() == ScalarType::BFloat16,
                  "moe_decode_shared_bf16 s_down must be bf16 [2048,256]");
  STD_TORCH_CHECK(s_gate.is_contiguous() && s_gate.numel() == 2048 &&
                      s_gate.scalar_type() == ScalarType::BFloat16,
                  "moe_decode_shared_bf16 s_gate must be bf16 [2048]");
  const int M = static_cast<int>(x.size(0));
  STD_TORCH_CHECK(M >= 1 && M <= 2, "moe_decode_shared_bf16 covers M 1..2");
  auto opts_dev = x.device();
  auto logits = torch::stable::empty({M, 256}, x.scalar_type(),
                                     std::nullopt, opts_dev);
  auto act = torch::stable::empty({M * 8, 256}, x.scalar_type(),
                                  std::nullopt, opts_dev);
  auto out = torch::stable::empty({M, 2048}, x.scalar_type(),
                                  std::nullopt, opts_dev);
  auto sh_act = torch::stable::empty({M, 256}, x.scalar_type(),
                                     std::nullopt, opts_dev);
  auto sh_out = torch::stable::empty({M, 2048}, x.scalar_type(),
                                     std::nullopt, opts_dev);
  const torch::stable::accelerator::DeviceGuard device_guard(
      x.get_device_index());
  const cudaStream_t stream = get_current_cuda_stream(x.get_device_index());
  moe_decode_shared_launch(
      x.const_data_ptr(), w_gate.const_data_ptr(), w13.const_data_ptr(),
      s13.const_data_ptr(), w2.const_data_ptr(), s2.const_data_ptr(),
      s_gu.const_data_ptr(), s_down.const_data_ptr(), s_gate.const_data_ptr(),
      logits.mutable_data_ptr(), act.mutable_data_ptr(), out.mutable_data_ptr(),
      sh_act.mutable_data_ptr(), sh_out.mutable_data_ptr(), M,
      static_cast<void*>(stream));
  return {out, sh_out};
}
