// k_hc_block3: Qwen4 hyperconnection combine_and_mix (decode M<=2) as three
// small launches with no software grid barrier. Replaces k_hc_block_bf16
// (43 us: phase0 duplication 8.8 us, down 18.9 us with only 34/64 blocks
// active, barrier 4 us, up 11.8 us from bench_hc_prof).
//
//   1. k_hc3_norm (M*4 blocks x 256 threads): one block per (row, stream) task;
//      256 threads cover 2048 elements (8 each), write out_hidden and xn
//      (grouped rmsnorm with w_norm) to global scratch.
//   2. k_hc3_down (64 blocks x 256): 272 columns split-K in halves (544 half
//      tasks over 512 warps; cols 0..255 in pass 1, 256..271 in blocks 0..3
//      pass 2); paired warps in the same block reduce through shared memory,
//      epilogue silu(+inject) writes lowrank[M,256] and inj_out[M,4].
//   3. k_hc3_up (64 blocks x 256): 2048 gate-mix columns, 4 streams per j with
//      all 4 weight rows preloaded, lr rows loaded once per warp; writes
//      block_input[M,2048].
// Same rounding as the verified k_hc_block_bf16. Own run, gfx1201.
#include <torch/csrc/stable/accelerator.h>
#include <torch/csrc/stable/tensor.h>
#include <torch/headeronly/core/ScalarType.h>
#include <torch/headeronly/util/Exception.h>

#include <cuda_runtime.h>
#include <tuple>

#include "core/cuda_compat.h"
#include "core/utils.hpp"
#include "ops_stable.h"
#include "torch_utils.h"

#include <hip/hip_runtime.h>

#define NW 8
#define NT (NW * 32)
#define HCD 8192
#define HCS 2048
#define HCL 256
#define HCINJ 4
#define HCIN 272

__device__ __forceinline__ float dot2_bf16(unsigned int a, unsigned int b, float acc) {
    asm("v_dot2_f32_bf16 %0, %1, %2, %0" : "+v"(acc) : "v"(a), "v"(b));
    return acc;
}
__device__ __forceinline__ float hsum32(float v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) v += __shfl_down(v, off, 32);
    return v;
}
__device__ __forceinline__ float bf16_to_f(unsigned short h) {
    union { unsigned int u; float f; } v;
    v.u = (unsigned int) h << 16;
    return v.f;
}
__device__ __forceinline__ unsigned short f_to_bf16(float f) {
    union { unsigned int u; float f; } v;
    v.f = f;
    unsigned int r = v.u + 0x7fffu + ((v.u >> 16) & 1u);
    return (unsigned short) (r >> 16);
}
#define DOT4(av, wv, acc) \
    acc = dot2_bf16((unsigned) (av).x, (unsigned) (wv).x, acc); \
    acc = dot2_bf16((unsigned) (av).y, (unsigned) (wv).y, acc); \
    acc = dot2_bf16((unsigned) (av).z, (unsigned) (wv).z, acc); \
    acc = dot2_bf16((unsigned) (av).w, (unsigned) (wv).w, acc);

extern "C" __global__ void k_hc3_norm(
        const unsigned short * __restrict__ residual, int res_stride,
        const unsigned short * __restrict__ block_output, int blk_stride,
        const unsigned short * __restrict__ injection, int inj_stride,
        const unsigned short * __restrict__ w_norm,
        unsigned short * __restrict__ out_hidden,
        unsigned short * __restrict__ xn,
        int M, int hc_count, float eps)
{
    const int b = blockIdx.x;
    if (b >= M * 4) return;
    const int row = b >> 2;
    const int s = b & 3;
    const int base = s * HCS;
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    __shared__ unsigned short s_buf[HCS];
    __shared__ float s_wsum[NW];
    __shared__ float s_inj;
    __shared__ float s_rrms;

    if (tid == 0) {
        const float inj = bf16_to_f(injection[row * inj_stride + s]) / (float) hc_count;
        s_inj = 2.f * (1.f / (1.f + __expf(-inj)));
    }
    __syncthreads();
    const float injv = s_inj;
    const int k = tid * 8;
    const uint4 rv = *(const uint4 *) (residual + (size_t) row * res_stride + base + k);
    const uint4 bv = *(const uint4 *) (block_output + (size_t) row * blk_stride + k);
    const unsigned short * rr = (const unsigned short *) &rv;
    const unsigned short * bb = (const unsigned short *) &bv;
    uint4 ov;
    unsigned short * oo = (unsigned short *) &ov;
    float sumsq = 0.f;
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
        const float r = bf16_to_f(rr[j]);
        const float bl = bf16_to_f(bb[j]);
        const unsigned short o = f_to_bf16(r + bl * injv);
        oo[j] = o;
        s_buf[k + j] = o;
        const float of = bf16_to_f(o);
        sumsq += of * of;
    }
    *(uint4 *) (out_hidden + (size_t) row * HCD + base + k) = ov;
    sumsq = hsum32(sumsq);
    if (lane == 0) s_wsum[warp] = sumsq;
    __syncthreads();
    if (tid == 0) {
        float tot = 0.f;
        #pragma unroll
        for (int w = 0; w < NW; ++w) tot += s_wsum[w];
        s_rrms = rsqrtf(tot / (float) HCS + eps);
    }
    __syncthreads();
    const float rrms = s_rrms;
    const uint4 wv = *(const uint4 *) (w_norm + base + k);
    const unsigned short * ww = (const unsigned short *) &wv;
    uint4 xo;
    unsigned short * xp = (unsigned short *) &xo;
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
        const float of = bf16_to_f(s_buf[k + j]);
        const float w = bf16_to_f(ww[j]);
        float y = of * rrms;
        y += y * w;
        xp[j] = f_to_bf16(y);
    }
    *(uint4 *) (xn + (size_t) row * HCD + base + k) = xo;
}

__device__ __forceinline__ void hc_down_dot(
        const unsigned short * __restrict__ xn,
        const unsigned short * __restrict__ w_down,
        int col, int kstart, int nchunks, int M, int lane, float & a0, float & a1) {
    const unsigned short * wrow = w_down + (size_t) col * HCD;
    a0 = 0.f; a1 = 0.f;
    int c = 0;
    for (; c + 4 <= nchunks; c += 4) {
        const int k0 = kstart + c * 256 + lane * 8;
        uint4 wv[4], x0[4], x1[4];
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int kk = k0 + i * 256;
            wv[i] = *(const uint4 *) (wrow + kk);
            x0[i] = *(const uint4 *) (xn + kk);
            if (M > 1) x1[i] = *(const uint4 *) (xn + HCD + kk);
        }
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            DOT4(x0[i], wv[i], a0);
            if (M > 1) DOT4(x1[i], wv[i], a1);
        }
    }
    for (; c < nchunks; ++c) {
        const int kk = kstart + c * 256 + lane * 8;
        const uint4 wv = *(const uint4 *) (wrow + kk);
        const uint4 xv0 = *(const uint4 *) (xn + kk);
        DOT4(xv0, wv, a0);
        if (M > 1) {
            const uint4 xv1 = *(const uint4 *) (xn + HCD + kk);
            DOT4(xv1, wv, a1);
        }
    }
}

__device__ __forceinline__ void hc_down_epilogue(
        int col, float s0, float s1, int M,
        unsigned short * __restrict__ lowrank,
        unsigned short * __restrict__ inj_out) {
    if (col < HCL) {
        const float x0 = bf16_to_f(f_to_bf16(s0)) * 0.25f;
        lowrank[col] = f_to_bf16(x0 / (1.f + __expf(-x0)));
        if (M > 1) {
            const float x1 = bf16_to_f(f_to_bf16(s1)) * 0.25f;
            lowrank[HCL + col] = f_to_bf16(x1 / (1.f + __expf(-x1)));
        }
    } else if (col < HCL + HCINJ) {
        inj_out[col - HCL] = f_to_bf16(s0);
        if (M > 1) inj_out[HCINJ + col - HCL] = f_to_bf16(s1);
    }
}

extern "C" __global__ void k_hc3_down(
        const unsigned short * __restrict__ xn,
        const unsigned short * __restrict__ w_down,
        unsigned short * __restrict__ lowrank,
        unsigned short * __restrict__ inj_out,
        int M)
{
    __shared__ float s_p0[NW], s_p1[NW];
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int gwarp = blockIdx.x * NW + warp;

    // pass 1: columns 0..255, two warps per column (K halves = 16 chunks)
    {
        const int col = gwarp >> 1;
        const int half = gwarp & 1;
        float a0, a1;
        hc_down_dot(xn, w_down, col, half * 4096, 16, M, lane, a0, a1);
        a0 = hsum32(a0);
        a1 = hsum32(a1);
        if (lane == 0) { s_p0[warp] = a0; s_p1[warp] = a1; }
        __syncthreads();
        if ((warp & 1) == 0 && lane == 0) {
            hc_down_epilogue(col, s_p0[warp] + s_p0[warp + 1],
                             s_p1[warp] + s_p1[warp + 1], M, lowrank, inj_out);
        }
        __syncthreads();
    }

    // pass 2: columns 256..271: one column per block on blocks 0..15, all
    // 8 warps split K into 8 slices of 4 chunks (1024 each).
    if (blockIdx.x < 16) {
        const int col = 256 + blockIdx.x;
        float a0, a1;
        hc_down_dot(xn, w_down, col, warp * 1024, 4, M, lane, a0, a1);
        a0 = hsum32(a0);
        a1 = hsum32(a1);
        if (lane == 0) { s_p0[warp] = a0; s_p1[warp] = a1; }
        __syncthreads();
        if (tid == 0) {
            float t0 = 0.f, t1 = 0.f;
            #pragma unroll
            for (int w = 0; w < NW; ++w) { t0 += s_p0[w]; t1 += s_p1[w]; }
            hc_down_epilogue(col, t0, t1, M, lowrank, inj_out);
        }
    }
}

extern "C" __global__ void k_hc3_up(
        const unsigned short * __restrict__ xn,
        const unsigned short * __restrict__ lowrank,
        const unsigned short * __restrict__ w_up,
        unsigned short * __restrict__ block_input,
        int M)
{
    const int lane = threadIdx.x & 31;
    const int gwarp = blockIdx.x * 16 + (threadIdx.x >> 5);
    const int nwarp = gridDim.x * 16;
    const uint4 lr0 = *(const uint4 *) (lowrank + lane * 8);
    uint4 lr1 = lr0;
    if (M > 1) lr1 = *(const uint4 *) (lowrank + HCL + lane * 8);
    for (int j = gwarp; j < HCS; j += nwarp) {
        uint4 wv[4];
        #pragma unroll
        for (int s = 0; s < 4; ++s) {
            const int col = s * HCS + j;
            wv[s] = *(const uint4 *) (w_up + (size_t) col * HCL + lane * 8);
        }
        float a0[4], a1[4];
        #pragma unroll
        for (int s = 0; s < 4; ++s) {
            a0[s] = 0.f;
            DOT4(lr0, wv[s], a0[s]);
            if (M > 1) {
                a1[s] = 0.f;
                DOT4(lr1, wv[s], a1[s]);
            }
        }
        #pragma unroll
        for (int s = 0; s < 4; ++s) {
            a0[s] = hsum32(a0[s]);
            if (M > 1) a1[s] = hsum32(a1[s]);
        }
        if (lane == 0) {
            float acc = 0.f;
            float acc1 = 0.f;
            #pragma unroll
            for (int s = 0; s < 4; ++s) {
                const float gf = bf16_to_f(f_to_bf16(a0[s]));
                acc += (1.f / (1.f + __expf(-gf))) * bf16_to_f(xn[s * HCS + j]);
                if (M > 1) {
                    const float gf1 = bf16_to_f(f_to_bf16(a1[s]));
                    acc1 += (1.f / (1.f + __expf(-gf1))) * bf16_to_f(xn[HCD + s * HCS + j]);
                }
            }
            block_input[j] = f_to_bf16(acc * 0.25f);
            if (M > 1) block_input[HCS + j] = f_to_bf16(acc1 * 0.25f);
        }
    }
}

extern "C" void hc_block3_launch(
        const void * residual, int res_stride,
        const void * block_output, int blk_stride,
        const void * injection, int inj_stride,
        const void * w_norm, const void * w_down, const void * w_up,
        void * out_hidden, void * block_input, void * inj_out,
        void * lowrank, void * xn,
        int M, int hc_count, float eps, void * stream) {
    hipStream_t st = (hipStream_t) stream;
    k_hc3_norm<<<M * 4, NT, 0, st>>>(
        (const unsigned short *) residual, res_stride,
        (const unsigned short *) block_output, blk_stride,
        (const unsigned short *) injection, inj_stride,
        (const unsigned short *) w_norm,
        (unsigned short *) out_hidden, (unsigned short *) xn,
        M, hc_count, eps);
    k_hc3_down<<<64, NT, 0, st>>>(
        (const unsigned short *) xn, (const unsigned short *) w_down,
        (unsigned short *) lowrank, (unsigned short *) inj_out, M);
    k_hc3_up<<<64, 512, 0, st>>>(
        (const unsigned short *) xn, (const unsigned short *) lowrank,
        (const unsigned short *) w_up, (unsigned short *) block_input, M);
}


std::tuple<torch::stable::Tensor, torch::stable::Tensor, torch::stable::Tensor>
hc_block3_bf16(const torch::stable::Tensor& residual,
               const torch::stable::Tensor& block_output,
               const torch::stable::Tensor& injection,
               const torch::stable::Tensor& w_norm,
               const torch::stable::Tensor& w_down,
               const torch::stable::Tensor& w_up, int64_t hc_count, double eps) {
  STD_TORCH_CHECK(residual.is_cuda() && residual.dim() == 2 &&
                      residual.size(1) == HCD && residual.is_contiguous() &&
                      residual.scalar_type() ==
                          torch::headeronly::ScalarType::BFloat16,
                  "hc_block3 residual must be contiguous bf16 [M,8192]");
  STD_TORCH_CHECK(block_output.dim() == 2 && block_output.size(1) == HCS &&
                      block_output.is_contiguous() &&
                      block_output.scalar_type() ==
                          torch::headeronly::ScalarType::BFloat16,
                  "hc_block3 block_output must be contiguous bf16 [M,2048]");
  STD_TORCH_CHECK(injection.dim() == 2 && injection.size(1) == HCINJ &&
                      injection.scalar_type() ==
                          torch::headeronly::ScalarType::BFloat16,
                  "hc_block3 injection must be bf16 [M,4]");
  STD_TORCH_CHECK(residual.scalar_type() == block_output.scalar_type() &&
                      residual.scalar_type() == injection.scalar_type() &&
                      residual.scalar_type() == w_norm.scalar_type() &&
                      residual.scalar_type() == w_down.scalar_type() &&
                      residual.scalar_type() == w_up.scalar_type(),
                  "hc_block3 tensors must share bf16 dtype");
  STD_TORCH_CHECK(w_norm.numel() == HCD && w_norm.is_contiguous(),
                  "hc_block3 w_norm must be contiguous [8192]");
  STD_TORCH_CHECK(w_down.dim() == 2 && w_down.size(0) == HCIN &&
                      w_down.size(1) == HCD && w_down.is_contiguous(),
                  "hc_block3 w_down must be contiguous [272,8192]");
  STD_TORCH_CHECK(w_up.dim() == 2 && w_up.size(0) == HCD &&
                      w_up.size(1) == HCL && w_up.is_contiguous(),
                  "hc_block3 w_up must be contiguous [8192,256]");
  STD_TORCH_CHECK(hc_count == 4, "hc_block3 expects hc_count=4");
  const int M = static_cast<int>(residual.size(0));
  STD_TORCH_CHECK(M >= 1 && M <= 2, "hc_block3 covers M 1..2");
  STD_TORCH_CHECK(block_output.size(0) == M && injection.size(0) == M,
                  "hc_block3 batch mismatch");

  auto out_hidden = torch::stable::empty({M, HCD}, residual.scalar_type(),
                                         std::nullopt, residual.device());
  auto block_input = torch::stable::empty({M, HCS}, residual.scalar_type(),
                                          std::nullopt, residual.device());
  auto inj_out = torch::stable::empty({M, HCINJ}, residual.scalar_type(),
                                      std::nullopt, residual.device());
  auto lowrank = torch::stable::empty({M, HCL}, residual.scalar_type(),
                                      std::nullopt, residual.device());
  auto xn = torch::stable::empty({M, HCD}, residual.scalar_type(),
                                 std::nullopt, residual.device());
  const torch::stable::accelerator::DeviceGuard device_guard(
      residual.get_device_index());
  const cudaStream_t stream = get_current_cuda_stream(residual.get_device_index());
  hc_block3_launch(
      residual.const_data_ptr(), static_cast<int>(residual.stride(0)),
      block_output.const_data_ptr(), static_cast<int>(block_output.stride(0)),
      injection.const_data_ptr(), static_cast<int>(injection.stride(0)),
      w_norm.const_data_ptr(), w_down.const_data_ptr(), w_up.const_data_ptr(),
      out_hidden.mutable_data_ptr(), block_input.mutable_data_ptr(),
      inj_out.mutable_data_ptr(), lowrank.mutable_data_ptr(), xn.mutable_data_ptr(),
      M, static_cast<int>(hc_count), static_cast<float>(eps),
      static_cast<void*>(stream));
  return {out_hidden, block_input, inj_out};
}
