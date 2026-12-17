# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Small-M bf16 linear for gfx1201 with K=2048."""

import torch
import torch.nn.functional as F


@torch.library.custom_op("vllm::rocm_small_linear_k2048", mutates_args=())
def rocm_small_linear_k2048(x: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
    # Runs eagerly outside torch.compile, so the dynamic M branch is safe.
    if (
        1 <= x.shape[0] <= 2
        and x.dim() == 2
        and x.dtype == torch.bfloat16
        and w.dtype == torch.bfloat16
        and x.is_contiguous()
        and w.is_contiguous()
        and x.shape[1] == 2048
        and w.shape[1] == 2048
    ):
        return torch.ops._rocm_C.small_linear_bf16(x, w)
    return F.linear(x, w)


@rocm_small_linear_k2048.register_fake
def _(x: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
    return torch.empty((x.shape[0], w.shape[0]), dtype=x.dtype, device=x.device)
