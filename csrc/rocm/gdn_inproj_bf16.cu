// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project
//
// One persistent decode launch for Qwen4 GDN in_proj_qkvz [6144, 2048] and
// in_proj_ba [32, 2048] on gfx1201, M=1..2 bf16. 512 warps cover 6176 columns.

#include <torch/csrc/stable/accelerator.h>
#include <torch/csrc/stable/tensor.h>
#include <torch/headeronly/core/ScalarType.h>
#include <torch/headeronly/util/Exception.h>

#include <cuda_runtime.h>
#include <hip/hip_runtime.h>

#include <tuple>

#include "core/cuda_compat.h"
#include "core/utils.hpp"
#include "ops_stable.h"
#include "torch_utils.h"

#define GDN_NW 8
#define GDN_NT 256
#define GDN_K 2048
#define GDN_NQKVZ 6144
#define GDN_NBA 32
#define GDN_NTOT (GDN_NQKVZ + GDN_NBA)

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

#define GDN_DOT4(av, wv, acc) \
  acc = dot2_bf16((av).x, (wv).x, acc); \
  acc = dot2_bf16((av).y, (wv).y, acc); \
  acc = dot2_bf16((av).z, (wv).z, acc); \
  acc = dot2_bf16((av).w, (wv).w, acc);

__global__ void k_gdn_inproj_bf16(
    const unsigned short* __restrict__ x,
    const unsigned short* __restrict__ w_qkvz,
    const unsigned short* __restrict__ w_ba,
    unsigned short* __restrict__ qkvz,
    unsigned short* __restrict__ ba, int M) {
  const int lane = threadIdx.x & 31;
  const int gwarp = blockIdx.x * GDN_NW + (threadIdx.x >> 5);
  const int nwarp = gridDim.x * GDN_NW;
  for (int col = gwarp; col < GDN_NTOT; col += nwarp) {
    const int is_ba = col >= GDN_NQKVZ;
    const int c = is_ba ? col - GDN_NQKVZ : col;
    const unsigned short* wrow = (is_ba ? w_ba : w_qkvz) + (size_t)c * GDN_K;
    float acc0 = 0.f, acc1 = 0.f;
    for (int k0 = 0; k0 < GDN_K; k0 += 1024) {
      uint4 wv[4], x0[4], x1[4];
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        const int kk = k0 + i * 256 + lane * 8;
        wv[i] = *(const uint4*)(wrow + kk);
        x0[i] = *(const uint4*)(x + kk);
        if (M > 1) x1[i] = *(const uint4*)(x + GDN_K + kk);
      }
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        GDN_DOT4(x0[i], wv[i], acc0);
        if (M > 1) GDN_DOT4(x1[i], wv[i], acc1);
      }
    }
    const float s0 = hsum32(acc0);
    const float s1 = hsum32(acc1);
    if (lane == 0) {
      if (is_ba) {
        ba[c] = f_to_bf16(s0);
        if (M > 1) ba[GDN_NBA + c] = f_to_bf16(s1);
      } else {
        qkvz[c] = f_to_bf16(s0);
        if (M > 1) qkvz[GDN_NQKVZ + c] = f_to_bf16(s1);
      }
    }
  }
}

#undef GDN_DOT4

}  // namespace

std::tuple<torch::stable::Tensor, torch::stable::Tensor> gdn_inproj_bf16(
    const torch::stable::Tensor& x, const torch::stable::Tensor& w_qkvz,
    const torch::stable::Tensor& w_ba) {
  STD_TORCH_CHECK(x.is_cuda() && w_qkvz.is_cuda() && w_ba.is_cuda(),
                  "gdn_inproj_bf16 inputs must be CUDA tensors");
  STD_TORCH_CHECK(x.scalar_type() == torch::headeronly::ScalarType::BFloat16 &&
                      w_qkvz.scalar_type() == torch::headeronly::ScalarType::BFloat16 &&
                      w_ba.scalar_type() == torch::headeronly::ScalarType::BFloat16,
                  "gdn_inproj_bf16 is bf16 only");
  STD_TORCH_CHECK(x.dim() == 2 && x.size(1) == GDN_K && x.is_contiguous(),
                  "gdn_inproj_bf16 x must be contiguous [M,2048]");
  STD_TORCH_CHECK(w_qkvz.dim() == 2 && w_qkvz.size(0) == GDN_NQKVZ &&
                      w_qkvz.size(1) == GDN_K && w_qkvz.is_contiguous(),
                  "gdn_inproj_bf16 w_qkvz must be contiguous [6144,2048]");
  STD_TORCH_CHECK(w_ba.dim() == 2 && w_ba.size(0) == GDN_NBA &&
                      w_ba.size(1) == GDN_K && w_ba.is_contiguous(),
                  "gdn_inproj_bf16 w_ba must be contiguous [32,2048]");
  STD_TORCH_CHECK(x.device() == w_qkvz.device() && x.device() == w_ba.device(),
                  "gdn_inproj_bf16 operands must be on the same device");
  const int M = static_cast<int>(x.size(0));
  STD_TORCH_CHECK(M >= 1 && M <= 2, "gdn_inproj_bf16 covers M 1..2");

  auto qkvz = torch::stable::empty({M, GDN_NQKVZ}, x.scalar_type(),
                                    std::nullopt, x.device());
  auto ba = torch::stable::empty({M, GDN_NBA}, x.scalar_type(), std::nullopt,
                                 x.device());
  const torch::stable::accelerator::DeviceGuard device_guard(
      x.get_device_index());
  const cudaStream_t stream = get_current_cuda_stream(x.get_device_index());
  k_gdn_inproj_bf16<<<64, GDN_NT, 0, stream>>>(
      reinterpret_cast<const unsigned short*>(x.const_data_ptr()),
      reinterpret_cast<const unsigned short*>(w_qkvz.const_data_ptr()),
      reinterpret_cast<const unsigned short*>(w_ba.const_data_ptr()),
      reinterpret_cast<unsigned short*>(qkvz.mutable_data_ptr()),
      reinterpret_cast<unsigned short*>(ba.mutable_data_ptr()), M);
  return {qkvz, ba};
}
