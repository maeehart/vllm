# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Fused gfx1201 decode MoE + shared expert custom op."""

import torch


@torch.library.custom_op("vllm::rocm_moe_decode_shared", mutates_args=())
def rocm_moe_decode_shared(
    x: torch.Tensor,
    w_gate: torch.Tensor,
    w13: torch.Tensor,
    s13: torch.Tensor,
    w2: torch.Tensor,
    s2: torch.Tensor,
    s_gu: torch.Tensor,
    s_down: torch.Tensor,
    s_gate: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    # Runs eagerly outside torch.compile, so the dynamic M branch is safe.
    if (
        1 <= x.shape[0] <= 2
        and x.dim() == 2
        and x.shape[1] == 2048
        and x.dtype == torch.bfloat16
        and x.is_contiguous()
        and w_gate.shape == (256, 2048)
        and w13.shape == (256, 512, 1024)
        and s13.shape == (256, 512, 64)
        and w2.shape == (256, 2048, 128)
        and s2.shape == (256, 2048, 8)
        and s_gu.shape == (512, 2048)
        and s_down.shape == (2048, 256)
        and s_gate.shape == (1, 2048)
        and w_gate.dtype == torch.bfloat16
        and w13.dtype == torch.uint8
        and s13.dtype == torch.bfloat16
        and w2.dtype == torch.uint8
        and s2.dtype == torch.bfloat16
        and s_gu.dtype == torch.bfloat16
        and s_down.dtype == torch.bfloat16
        and s_gate.dtype == torch.bfloat16
        and all(
            t.is_contiguous()
            for t in (x, w_gate, w13, s13, w2, s2, s_gu, s_down, s_gate)
        )
    ):
        return torch.ops._rocm_C.moe_decode_shared_bf16(
            x, w_gate, w13, s13, w2, s2, s_gu, s_down, s_gate
        )
    # Caller must provide the reference fallback; this op is only called when
    # the static shape and runner checks pass, and M is checked above.
    raise RuntimeError("rocm_moe_decode_shared received unsupported shapes")


@rocm_moe_decode_shared.register_fake
def _(
    x: torch.Tensor,
    w_gate: torch.Tensor,
    w13: torch.Tensor,
    s13: torch.Tensor,
    w2: torch.Tensor,
    s2: torch.Tensor,
    s_gu: torch.Tensor,
    s_down: torch.Tensor,
    s_gate: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    m = x.shape[0]
    return (
        torch.empty((m, 2048), dtype=x.dtype, device=x.device),
        torch.empty((m, 2048), dtype=x.dtype, device=x.device),
    )


def maybe_rocm_moe_impl(runner, hidden_states, shared_experts_input):
    if hidden_states is None or hidden_states.dim() != 2:
        return None
    if hidden_states.shape[1] != 2048 or hidden_states.dtype != torch.bfloat16:
        return None
    if not hidden_states.is_contiguous():
        return None
    gate = getattr(runner, "gate", None)
    if gate is None or getattr(runner, "_fse_fuse_gate", False):
        return None
    if getattr(runner, "routed_output_transform", None) is not None:
        return None
    if getattr(runner, "routed_scaling_factor", 1.0) != 1.0:
        return None
    if getattr(runner, "do_naive_dispatch_combine", False):
        return None
    re_ = runner.routed_experts
    if getattr(re_, "expert_map", None) is not None:
        return None
    if getattr(re_, "apply_router_weight_on_input", False):
        return None
    if getattr(re_, "top_k", 0) != 8 or getattr(re_, "global_num_experts", 0) != 256:
        return None
    w_gate = gate.weight
    w13 = getattr(re_, "w13_weight_packed", None)
    s13 = getattr(re_, "w13_weight_scale", None)
    w2 = getattr(re_, "w2_weight_packed", None)
    s2 = getattr(re_, "w2_weight_scale", None)
    if w13 is None or s13 is None or w2 is None or s2 is None:
        return None
    if tuple(w_gate.shape) != (256, 2048) or w_gate.dtype != torch.bfloat16:
        return None
    if (
        tuple(w13.shape) != (256, 512, 1024)
        or w13.dtype != torch.uint8
        or tuple(s13.shape) != (256, 512, 64)
        or s13.dtype != torch.bfloat16
        or tuple(w2.shape) != (256, 2048, 128)
        or w2.dtype != torch.uint8
        or tuple(s2.shape) != (256, 2048, 8)
        or s2.dtype != torch.bfloat16
    ):
        return None
    if not (
        w_gate.is_contiguous()
        and w13.is_contiguous()
        and s13.is_contiguous()
        and w2.is_contiguous()
        and s2.is_contiguous()
    ):
        return None
    se = getattr(runner, "_shared_experts", None)
    if se is None or shared_experts_input is None:
        return None
    lyr = se._layer
    w_sgu = lyr.gate_up_proj.weight
    w_sdn = lyr.down_proj.weight
    w_sg = lyr.expert_gate.weight
    if not (
        tuple(w_sgu.shape) == (512, 2048)
        and w_sgu.dtype == torch.bfloat16
        and tuple(w_sdn.shape) == (2048, 256)
        and w_sdn.dtype == torch.bfloat16
        and tuple(w_sg.shape) == (1, 2048)
        and w_sg.dtype == torch.bfloat16
        and w_sgu.is_contiguous()
        and w_sdn.is_contiguous()
        and w_sg.is_contiguous()
        and getattr(lyr.gate_up_proj, "bias", None) is None
        and getattr(lyr.down_proj, "bias", None) is None
        and getattr(lyr.expert_gate, "bias", None) is None
    ):
        return None
    if not (
        1 <= hidden_states.shape[0] <= 2
        and getattr(w_sdn, "device", hidden_states.device) == hidden_states.device
    ):
        return None
    from vllm.platforms.rocm import on_rdna4

    if not on_rdna4():
        return None
    out, sh_out = rocm_moe_decode_shared(
        hidden_states,
        w_gate,
        w13,
        s13,
        w2,
        s2,
        w_sgu,
        w_sdn,
        w_sg,
    )
    return (sh_out, out)
