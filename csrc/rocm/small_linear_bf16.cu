// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project
//
// Persistent bf16 small-M linear for K=2048 on gfx1201 (RDNA4).
// One warp owns one output column and reads 4 K-chunks (1024 elements) of the
// weight row and both activation rows before the dot products.

#include <torch/csrc/stable/accelerator.h>
#include <torch/csrc/stable/tensor.h>
#include <torch/headeronly/core/ScalarType.h>
#include <torch/headeronly/util/Exception.h>

#include <cuda_runtime.h>
#include <hip/hip_runtime.h>

#include "core/cuda_compat.h"
#include "core/utils.hpp"
#include "ops_stable.h"
#include "torch_utils.h"

#define SMALL_LINEAR_K 2048
#define SMALL_LINEAR_NW 8
#define SMALL_LINEAR_NT 256

namespace {

__device__ __forceinline__ float dot2_bf16(unsigned int a, unsigned int b, float acc) {
  asm("v_dot2_f32_bf16 %0, %1, %2, %0" : "+v"(acc) : "v"(a), "v"(b));
  return acc;
}

__device__ __forceinline__ float hsum32(float v) {
#pragma unroll
  for (int off = 16; off > 0; off >>= 1) v += __shfl_down(v, off, 32);
  return v;
}

__device__ __forceinline__ unsigned short f_to_bf16(float f) {
  union {
    unsigned int u;
    float f;
  } v;
  v.f = f;
  unsigned int r = v.u + 0x7fffu + ((v.u >> 16) & 1u);
  return (unsigned short)(r >> 16);
}

#define SMALL_LINEAR_DOT4(av, wv, acc) \
  acc = dot2_bf16((av).x, (wv).x, acc); \
  acc = dot2_bf16((av).y, (wv).y, acc); \
  acc = dot2_bf16((av).z, (wv).z, acc); \
  acc = dot2_bf16((av).w, (wv).w, acc);

__global__ void k_small_linear_bf16(
    const unsigned short* __restrict__ x,
    const unsigned short* __restrict__ w,
    unsigned short* __restrict__ out, int M, int N) {
  const int lane = threadIdx.x & 31;
  const int gwarp = blockIdx.x * SMALL_LINEAR_NW + (threadIdx.x >> 5);
  const int nwarp = gridDim.x * SMALL_LINEAR_NW;
  for (int col = gwarp; col < N; col += nwarp) {
    const unsigned short* wrow = w + (size_t)col * SMALL_LINEAR_K;
    float a0 = 0.f, a1 = 0.f;
    for (int k0 = 0; k0 < SMALL_LINEAR_K; k0 += 1024) {
      uint4 wv[4], x0[4], x1[4];
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        const int kk = k0 + i * 256 + lane * 8;
        wv[i] = *(const uint4*)(wrow + kk);
        x0[i] = *(const uint4*)(x + kk);
        if (M > 1) x1[i] = *(const uint4*)(x + SMALL_LINEAR_K + kk);
      }
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        SMALL_LINEAR_DOT4(x0[i], wv[i], a0);
        if (M > 1) SMALL_LINEAR_DOT4(x1[i], wv[i], a1);
      }
    }
    a0 = hsum32(a0);
    a1 = hsum32(a1);
    if (lane == 0) {
      out[col] = f_to_bf16(a0);
      if (M > 1) out[(size_t)N + col] = f_to_bf16(a1);
    }
  }
}

#undef SMALL_LINEAR_DOT4

}  // namespace

torch::stable::Tensor small_linear_bf16(const torch::stable::Tensor& x,
                                        const torch::stable::Tensor& w) {
  STD_TORCH_CHECK(x.is_cuda() && w.is_cuda(),
                  "small_linear_bf16 inputs must be CUDA tensors");
  STD_TORCH_CHECK(x.scalar_type() == torch::headeronly::ScalarType::BFloat16 &&
                      w.scalar_type() == torch::headeronly::ScalarType::BFloat16,
                  "small_linear_bf16 is bf16 only");
  STD_TORCH_CHECK(x.dim() == 2 && w.dim() == 2,
                  "small_linear_bf16 expects 2D activations and weights");
  STD_TORCH_CHECK(x.is_contiguous() && w.is_contiguous(),
                  "small_linear_bf16 expects contiguous operands");
  STD_TORCH_CHECK(x.device() == w.device(),
                  "small_linear_bf16 operands must be on the same device");
  const int M = static_cast<int>(x.size(0));
  const int K = static_cast<int>(x.size(1));
  const int N = static_cast<int>(w.size(0));
  STD_TORCH_CHECK(K == SMALL_LINEAR_K && w.size(1) == SMALL_LINEAR_K,
                  "small_linear_bf16 expects K=2048");
  STD_TORCH_CHECK(M >= 1 && M <= 2, "small_linear_bf16 covers M 1..2");

  auto out = torch::stable::empty({M, N}, x.scalar_type(), std::nullopt,
                                  x.device());
  const torch::stable::accelerator::DeviceGuard device_guard(
      x.get_device_index());
  const cudaStream_t stream = get_current_cuda_stream(x.get_device_index());
  k_small_linear_bf16<<<64, SMALL_LINEAR_NT, 0, stream>>>(
      reinterpret_cast<const unsigned short*>(x.const_data_ptr()),
      reinterpret_cast<const unsigned short*>(w.const_data_ptr()),
      reinterpret_cast<unsigned short*>(out.mutable_data_ptr()), M, N);
  return out;
}
