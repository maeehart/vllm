# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""gfx1201 three-launch hyperconnection combine_and_mix helper."""

import torch
import torch.nn.functional as F


def _ref(residual, block_output, injection, w_norm, w_down, w_up, hc_count, eps):
    from vllm.models.qwen4_exp.amd.ops.hc import (
        hc_combine_norm,
        hc_gate_mix,
        hc_silu,
    )

    hidden_states, xn = hc_combine_norm(
        residual, block_output, injection, w_norm, eps, hc_count
    )
    down = F.linear(xn, w_down)
    lowrank, inj, _ = down.split([256, hc_count, 12], dim=-1)
    lowrank = hc_silu(lowrank, hc_count)
    gate = F.linear(lowrank, w_up)
    block_input = hc_gate_mix(xn, gate, hc_count)
    return hidden_states, block_input, inj.contiguous()


@torch.library.custom_op("vllm::rocm_hc_block3", mutates_args=())
def rocm_hc_block3(
    residual: torch.Tensor,
    block_output: torch.Tensor,
    injection: torch.Tensor,
    w_norm: torch.Tensor,
    w_down: torch.Tensor,
    w_up: torch.Tensor,
    hc_count: int,
    eps: float,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    if (
        1 <= residual.shape[0] <= 2
        and residual.dim() == 2
        and residual.shape[1] == 8192
        and residual.dtype == torch.bfloat16
        and block_output.dtype == torch.bfloat16
        and injection.dtype == torch.bfloat16
        and w_norm.dtype == torch.bfloat16
        and w_down.dtype == torch.bfloat16
        and w_up.dtype == torch.bfloat16
        and residual.stride(1) == 1
        and block_output.stride(1) == 1
        and injection.stride(1) == 1
        and w_norm.numel() == 8192
        and w_down.shape == (272, 8192)
        and w_up.shape == (8192, 256)
        and w_norm.is_contiguous()
        and w_down.is_contiguous()
        and w_up.is_contiguous()
        and hc_count == 4
    ):
        return torch.ops._rocm_C.hc_block3_bf16(
            residual, block_output, injection, w_norm, w_down, w_up, hc_count, eps
        )
    return _ref(residual, block_output, injection, w_norm, w_down, w_up, hc_count, eps)


@rocm_hc_block3.register_fake
def _(
    residual: torch.Tensor,
    block_output: torch.Tensor,
    injection: torch.Tensor,
    w_norm: torch.Tensor,
    w_down: torch.Tensor,
    w_up: torch.Tensor,
    hc_count: int,
    eps: float,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    m = residual.shape[0]
    return (
        torch.empty((m, 8192), dtype=residual.dtype, device=residual.device),
        torch.empty((m, 2048), dtype=residual.dtype, device=residual.device),
        torch.empty((m, 4), dtype=residual.dtype, device=residual.device),
    )
