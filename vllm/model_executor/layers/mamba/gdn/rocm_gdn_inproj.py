# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Fused decode in_proj_qkvz + in_proj_ba for gfx1201."""

import torch
import torch.nn.functional as F


@torch.library.custom_op("vllm::rocm_gdn_inproj", mutates_args=())
def rocm_gdn_inproj(
    x: torch.Tensor, w_qkvz: torch.Tensor, w_ba: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    # Runs eagerly outside torch.compile, so the dynamic M branch is safe.
    if (
        1 <= x.shape[0] <= 2
        and x.dim() == 2
        and x.dtype == torch.bfloat16
        and w_qkvz.dtype == torch.bfloat16
        and w_ba.dtype == torch.bfloat16
        and x.is_contiguous()
        and w_qkvz.is_contiguous()
        and w_ba.is_contiguous()
        and x.shape[1] == 2048
        and w_qkvz.shape == (6144, 2048)
        and w_ba.shape == (32, 2048)
    ):
        return torch.ops._rocm_C.gdn_inproj_bf16(x, w_qkvz, w_ba)
    return F.linear(x, w_qkvz), F.linear(x, w_ba)


@rocm_gdn_inproj.register_fake
def _(
    x: torch.Tensor, w_qkvz: torch.Tensor, w_ba: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    return (
        torch.empty((x.shape[0], w_qkvz.shape[0]), dtype=x.dtype, device=x.device),
        torch.empty((x.shape[0], w_ba.shape[0]), dtype=x.dtype, device=x.device),
    )
