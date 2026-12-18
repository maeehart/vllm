# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""HyperConnection (Gated Residual) utilities for the AMD model variant.

Implements the HyperConnection residual scheme proposed in
"HyperConnections" (https://arxiv.org/abs/2409.19606). This AMD variant
delays each HC combine to the following HC mix boundary. HC glue kernels,
including fused combine+RMSNorm, live in `ops/hc.py`; projections remain
standard vLLM Linear modules.

Hidden states between layers have shape `[..., HC*HS]` with HS inner
(HC outer, HS inner — checkpoint-native layout).

Typical usage inside a transformer decoder layer::

    self.attn_hc = GatedResidual(hc_config)

    hidden_states, block_input, injection = self.attn_hc.mix(hidden_states)
    attention_output = attention(block_input)
    hidden_states, block_input, injection = self.mlp_hc.combine_and_mix(
        hidden_states, attention_output, injection
    )
"""

import torch
from torch import nn

import vllm.envs as envs
from vllm._aiter_ops import rocm_aiter_ops
from vllm.config import get_current_vllm_config
from vllm.logger import init_logger
from vllm.model_executor.layers.linear import (
    MergedColumnParallelLinear,
    ReplicatedLinear,
)
from vllm.model_executor.layers.utils import rocm_unquantized_gemm_impl
from vllm.model_executor.models.utils import maybe_prefix
from vllm.utils.torch_utils import direct_register_custom_op

from ..common.hyperconnection import (
    GroupedGemmaRMSNorm,
    HyperConnectionConfig,
)
from .ops.hc import (
    grouped_gemma_rmsnorm,
    hc_combine,
    hc_combine_norm,
    hc_gate_mix,
    hc_silu,
)

logger = init_logger(__name__)


def _hc_two_stage_combine_and_mix(
    residual: torch.Tensor,
    block_output: torch.Tensor,
    injection: torch.Tensor,
    norm_weight: torch.Tensor,
    w_down_inject: torch.Tensor,
    w_down_inject_folded: torch.Tensor,
    w_up: torch.Tensor,
    eps: float,
    hc_count: int,
    hc_lowrank: int,
    max_tokens: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    if 1 <= residual.shape[0] <= max_tokens:
        return rocm_aiter_ops.hc_two_stage_combine_and_mix(
            residual=residual,
            block_output=block_output,
            injection=injection,
            norm_weight=norm_weight,
            w_down_inject_folded=w_down_inject_folded,
            w_up=w_up,
            hc_count=hc_count,
            hc_lowrank=hc_lowrank,
            eps=eps,
        )

    out, xn = hc_combine_norm(
        residual, block_output, injection, norm_weight, eps, hc_count
    )
    down = rocm_unquantized_gemm_impl(xn, w_down_inject)
    lowrank = hc_silu(down[:, :hc_lowrank], hc_count)
    gate = rocm_unquantized_gemm_impl(lowrank, w_up)
    block_input = hc_gate_mix(xn, gate, hc_count)
    return out, block_input, down[:, hc_lowrank : hc_lowrank + hc_count]


def _hc_two_stage_combine_and_mix_fake(
    residual: torch.Tensor,
    block_output: torch.Tensor,
    injection: torch.Tensor,
    norm_weight: torch.Tensor,
    w_down_inject: torch.Tensor,
    w_down_inject_folded: torch.Tensor,
    w_up: torch.Tensor,
    eps: float,
    hc_count: int,
    hc_lowrank: int,
    max_tokens: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    # Both paths return the injection as a column slice of the down output,
    # and Inductor checks the real strides against these.
    n, dim = residual.shape
    down = residual.new_empty((n, w_down_inject.shape[0]))
    return (
        residual.new_empty(residual.shape),
        residual.new_empty((n, dim // hc_count)),
        down[:, hc_lowrank : hc_lowrank + hc_count],
    )


direct_register_custom_op(
    op_name="qwen4_exp_hc_two_stage_combine_and_mix",
    op_func=_hc_two_stage_combine_and_mix,
    fake_impl=_hc_two_stage_combine_and_mix_fake,
)


# Steps of at most this many rows run the fused site (hc_fused_flydsl.MAX_M).
_FUSED_MAX_ROWS = 128


def _on_gfx950_rocm() -> bool:
    """True on ROCm gfx950, the only target the fused site's kernels build for."""
    from vllm.platforms import current_platform

    if not current_platform.is_rocm():
        return False
    from vllm.platforms.rocm import on_gfx950

    return on_gfx950()


def _fused_hc_enabled() -> bool:
    """The fused decode-sized HC site of sglang#48648: gfx950 with AITER's
    FlyDSL, opt-in with VLLM_QWEN4_FUSED_HC=1 while it is screened."""
    import os

    if os.environ.get("VLLM_QWEN4_FUSED_HC", "0") != "1":
        return False
    return _on_gfx950_rocm()


# GatedResidual modules that may take the fused path, by site id. The custom
# op below receives the id, because a module cannot be an op argument.
_FUSED_SITES: list["GatedResidual"] = []

# Op modes: 0 = mix, 1 = combine_and_mix, 2 = combine.
_MIX, _COMBINE_AND_MIX, _COMBINE = 0, 1, 2


def _hc_site(
    hidden_states: torch.Tensor,
    prev_block_output: torch.Tensor,
    prev_injection: torch.Tensor,
    site: int,
    mode: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Run one HC call, choosing the fused or the unfused kernels from the row
    count when the step runs. vLLM compiles one graph for every batch size
    and traces it with the largest dummy batch, so a Python check on the rows
    in the traced code would fix the unfused branch for every step. Inside
    this op the check runs at run time (and once per captured CUDA graph).

    Injection logits cross the op boundary as FP32 in both branches, so the
    op has one output type. `prev_*` are empty tensors for `mode` 0."""
    return _FUSED_SITES[site]._site_eager(
        hidden_states, prev_block_output, prev_injection, mode
    )


def _hc_site_fake(hidden_states, prev_block_output, prev_injection, site, mode):
    n, dim = hidden_states.shape
    if mode == _COMBINE:
        return (
            hidden_states.new_empty((n, dim)),
            hidden_states.new_empty((n, 0)),
            hidden_states.new_empty((n, 0)),
        )
    hc = _FUSED_SITES[site].hc_count
    return (
        hidden_states.new_empty((n, 0 if mode == _MIX else dim)),
        hidden_states.new_empty((n, dim // hc)),
        hidden_states.new_empty((n, hc), dtype=torch.float32),
    )


_HC_SITE_OP_REGISTERED = [False]


def _register_hc_site_op() -> None:
    if _HC_SITE_OP_REGISTERED[0]:
        return
    from vllm.utils.torch_utils import direct_register_custom_op

    direct_register_custom_op(
        op_name="qwen4_exp_hc_site", op_func=_hc_site, fake_impl=_hc_site_fake
    )
    _HC_SITE_OP_REGISTERED[0] = True


_FUSED_LOGGED = [False]


def _log_fused_once(rows: int) -> None:
    """One server-log line when the fused kernels first run."""
    if not _FUSED_LOGGED[0]:
        logger.info("Qwen4Exp HC: fused site kernels running (rows=%d)", rows)
        _FUSED_LOGGED[0] = True


# ---------------------------------------------------------------------------
# Gated-residual variant
# ---------------------------------------------------------------------------
class GatedResidual(nn.Module):
    """Gated HyperConnection with learnable low-rank mixing and injection.

    `combine_and_mix()` runs the pre pipeline (grouped GemmaRMSNorm -> merged
    low-rank down+inject GEMM -> silu -> up GEMM -> sigmoid -> gated mean
    over the HC streams). When passed a pending block output and an injection,
    it fuses their residual combine with the RMSNorm. Final mixers use
    `use_combine=False` and do not produce a new injection.

    Weights: the norm owns the grouped GemmaRMSNorm affine; the projections
    are vLLM Linear modules (merged replicated linear for down+inject), so
    GEMM dispatch (e.g. the low-latency skinny GEMM) applies through the
    standard quant_method mechanism.
    """

    w_down_inject_folded: torch.Tensor

    def __init__(
        self,
        config: HyperConnectionConfig,
        use_combine: bool = True,
        prefix: str = "",
    ) -> None:
        super().__init__()
        self.config = config
        self.hc_lowrank = config.hc_lowrank
        self.hc_count = config.hc_count
        self.hidden_size = config.hidden_size
        self.use_combine = use_combine

        norm_size = (
            self.hyper_hidden_size if config.hc_per_branch_norm else config.hidden_size
        )
        group_size = config.hidden_size if config.hc_per_branch_norm else None
        # Normalize each H-sized HC stream independently while retaining a
        # separate affine weight for every element of the HC*H layout.
        self.hc_norm = GroupedGemmaRMSNorm(
            norm_size,
            eps=config.rms_norm_eps,
            group_size=group_size,
            dtype=config.params_dtype,
        )

        # -- vLLM Linear weights --------------------------------------------
        # The merged skinny-GEMM shape is physically padded to 16 rows for
        # alignment and efficient backend dispatch.
        self.pad_size = (-(self.hc_lowrank + self.hc_count)) % 16 if use_combine else 0
        if use_combine:
            self.input_mix_weight_down_block_inject = MergedColumnParallelLinear(
                self.hyper_hidden_size,
                [self.hc_lowrank, self.hc_count],
                padding_size=self.pad_size,
                bias=False,
                params_dtype=config.params_dtype,
                quant_config=None,
                prefix=maybe_prefix(prefix, "input_mix_weight_down_block_inject"),
                return_bias=False,
                disable_tp=True,
            )
        else:
            self.input_mix_weight_down = ReplicatedLinear(
                self.hyper_hidden_size,
                self.hc_lowrank,
                bias=False,
                params_dtype=config.params_dtype,
                quant_config=None,
                prefix=maybe_prefix(prefix, "input_mix_weight_down"),
                return_bias=False,
            )
        self.input_mix_weight_up = ReplicatedLinear(
            self.hc_lowrank,
            self.hyper_hidden_size,
            bias=False,
            params_dtype=config.params_dtype,
            quant_config=None,
            prefix=maybe_prefix(prefix, "input_mix_weight_up"),
            return_bias=False,
        )

        # The two-stage skinny decode kernels need the norm affine folded into
        # the down+inject weight; process_weights_after_loading fills it.
        # Under VLLM_BATCH_INVARIANT this stays off, because the token-count
        # dispatch in the op would make outputs depend on batch size. The
        # kernels take only bf16 weights and activations.
        model_config = get_current_vllm_config().model_config
        act_dtype = config.params_dtype if model_config is None else model_config.dtype
        self.hc_two_stage_max_tokens = 0
        if (
            use_combine
            and not envs.VLLM_BATCH_INVARIANT
            and config.params_dtype == act_dtype == torch.bfloat16
            and rocm_aiter_ops.is_hc_two_stage_enabled()
        ):
            down_rows = self.hc_lowrank + self.hc_count + self.pad_size
            self.hc_two_stage_max_tokens = rocm_aiter_ops.hc_two_stage_max_tokens(
                self.hyper_hidden_size, down_rows, self.hc_count, self.hc_lowrank
            )
            if self.hc_two_stage_max_tokens:
                self.register_buffer(
                    "w_down_inject_folded",
                    torch.empty(
                        down_rows, self.hyper_hidden_size, dtype=config.params_dtype
                    ),
                    persistent=False,
                )
                logger.info_once(
                    "Using AITER FlyDSL two-stage HC combine_and_mix for <= %d tokens.",
                    self.hc_two_stage_max_tokens,
                )
            else:
                logger.warning_once(
                    "AITER FlyDSL two-stage HC combine_and_mix does not support "
                    "hidden size %d with hc_count %d and hc_lowrank %d; using "
                    "the Triton kernels.",
                    self.hyper_hidden_size,
                    self.hc_count,
                    self.hc_lowrank,
                )

        # Packed copies of the weights for the fused decode-sized site, built
        # in process_weights_after_loading.
        self._fused_weights = None
        enabled = _fused_hc_enabled()
        logger.info_once("Qwen4Exp HC: VLLM_QWEN4_FUSED_HC gate %s", enabled)
        self._fused_ok = (
            enabled and self.hc_count == 4 and bool(config.hc_per_branch_norm)
        )
        if self._fused_ok:
            _register_hc_site_op()
            self._site_id = len(_FUSED_SITES)
            _FUSED_SITES.append(self)

    # hc_norm.weight requires grad, so outside no_grad the fold would keep its
    # fp32 intermediates alive through the buffer's autograd graph.
    @torch.no_grad()
    def process_weights_after_loading(self) -> None:
        if self.hc_two_stage_max_tokens:
            w_down_inject = self.input_mix_weight_down_block_inject.weight
            assert isinstance(w_down_inject, torch.Tensor)
            self.w_down_inject_folded.copy_(
                rocm_aiter_ops.hc_fold_norm_weight(
                    w_down_inject, self.hc_norm.weight, self.hc_count
                )
            )
        self._pack_fused_weights()

    def _pack_fused_weights(self) -> None:
        """Pack the fused site's weights once the checkpoint is loaded:
        (1 + norm) folded into the down and inject rows, MFMA operand layout.
        A no-op when the fused site is off."""
        if not self._fused_ok:
            return
        from .ops import hc_fused_flydsl as fused

        logger.info_once(
            "Qwen4Exp HC: fused decode-sized sites (sglang#48648) on, up to %d rows",
            _FUSED_MAX_ROWS,
        )

        if self.use_combine:
            merged = self.input_mix_weight_down_block_inject.weight
            down = merged[: self.hc_lowrank]
            inject = merged[self.hc_lowrank : self.hc_lowrank + self.hc_count]
        else:
            down = self.input_mix_weight_down.weight
            inject = None
        self._fused_weights = fused.HcFusedWeights(
            down=down,
            up=self.input_mix_weight_up.weight,
            inject=inject,
            norm_weight=self.hc_norm.weight,
            eps=self.config.rms_norm_eps,
        )

    def mix(
        self, hidden_states: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
        if self._fused_ok:
            empty = hidden_states.new_empty((0,))
            _, block_input, injection = torch.ops.vllm.qwen4_exp_hc_site(
                hidden_states, empty, empty, self._site_id, _MIX
            )
            return hidden_states, block_input, (injection if self.use_combine else None)
        return self._mix_unfused(hidden_states)

    def combine_and_mix(
        self,
        hidden_states: torch.Tensor,
        prev_block_output: torch.Tensor,
        prev_injection: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
        """Consume a pending combine, then prepare the next block input.

        `hidden_states` is the multi-stream state from before the pending
        block's mix. Its combine with `block_output` is fused with this
        module's input RMSNorm.
        """
        if self._fused_ok:
            combined, block_input, injection = torch.ops.vllm.qwen4_exp_hc_site(
                hidden_states,
                prev_block_output,
                prev_injection,
                self._site_id,
                _COMBINE_AND_MIX,
            )
            return combined, block_input, (injection if self.use_combine else None)
        return self._combine_and_mix_unfused(
            hidden_states, prev_block_output, prev_injection
        )

    def combine(
        self,
        hidden_states: torch.Tensor,
        block_output: torch.Tensor,
        injection: torch.Tensor,
    ) -> torch.Tensor:
        if self._fused_ok:
            return torch.ops.vllm.qwen4_exp_hc_site(
                hidden_states, block_output, injection, self._site_id, _COMBINE
            )[0]
        return hc_combine(hidden_states, block_output, injection, self.hc_count)

    def _site_eager(
        self,
        hidden_states: torch.Tensor,
        prev_block_output: torch.Tensor,
        prev_injection: torch.Tensor,
        mode: int,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """The body of the `qwen4_exp_hc_site` op, run eagerly. Steps of at
        most `_FUSED_MAX_ROWS` rows take the fused kernels, larger steps the
        unfused ones. A combine_and_mix that the AITER two-stage kernel serves
        (at most `hc_two_stage_max_tokens` rows) keeps that kernel. The fused
        and unfused combines accept any FP32 injection logits, so the paths
        never need to agree on which site ran fused."""
        from .ops import hc_fused_flydsl as fused

        if self._fused_weights is None:
            self._pack_fused_weights()
        hidden_states = hidden_states.contiguous()
        rows = hidden_states.shape[0]
        use_fused = (
            rows <= _FUSED_MAX_ROWS
            and not (mode == _COMBINE_AND_MIX and rows <= self.hc_two_stage_max_tokens)
            and fused.hc_fused_supported(hidden_states, self._fused_weights)
        )
        if mode == _COMBINE:
            if use_fused:
                out = fused.hc_apply_inject(
                    hidden_states.contiguous(),
                    prev_block_output.contiguous(),
                    prev_injection.float().contiguous(),
                )[0]
            else:
                # The custom op hands prev_injection over as FP32; the unfused
                # combine path must see the activation dtype (as the original
                # unfused path does) so the AITER two-stage kernel's BF16
                # validation and the Triton combine agree.
                out = hc_combine(
                    hidden_states,
                    prev_block_output,
                    prev_injection.to(hidden_states.dtype),
                    self.hc_count,
                )
            return out, out.new_empty((rows, 0)), out.new_empty((rows, 0))
        if use_fused:
            _log_fused_once(rows)
            sumsq = None
            if mode == _COMBINE_AND_MIX:
                hidden_states, sumsq = fused.hc_apply_inject(
                    hidden_states.contiguous(),
                    prev_block_output.contiguous(),
                    prev_injection.float().contiguous(),
                )
            block_input, injection = fused.hc_fused_mix(
                hidden_states, self._fused_weights, sumsq
            )
        elif mode == _COMBINE_AND_MIX:
            hidden_states, block_input, injection = self._combine_and_mix_unfused(
                hidden_states,
                prev_block_output,
                prev_injection.to(hidden_states.dtype),
            )
        else:
            hidden_states, block_input, injection = self._mix_unfused(hidden_states)
        if injection is None:
            injection = hidden_states.new_zeros(
                (rows, self.hc_count), dtype=torch.float32
            )
        # An op output may not alias an input, and mix() returns its own
        # input as the residual, so mode 0 returns an empty placeholder.
        if mode == _MIX:
            hidden_states = hidden_states.new_empty((rows, 0))
        return hidden_states, block_input, injection.float().contiguous()

    def _mix_unfused(
        self, hidden_states: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
        xn = grouped_gemma_rmsnorm(
            hidden_states,
            self.hc_norm.weight,
            self.config.rms_norm_eps,
            self.hc_count,
        )

        if self.use_combine:
            # produce injection logits for combine
            split_sizes = [self.hc_lowrank, self.hc_count, self.pad_size]
            down_and_injection = self.input_mix_weight_down_block_inject(xn)
            lowrank, injection, _ = down_and_injection.split(split_sizes, dim=-1)
        else:
            lowrank = self.input_mix_weight_down(xn)
            injection = None

        lowrank = hc_silu(lowrank, self.hc_count)
        gate = self.input_mix_weight_up(lowrank)  # [M, D]
        block_input = hc_gate_mix(xn, gate, self.hc_count)

        return hidden_states, block_input, injection

    def _combine_and_mix_unfused(
        self,
        hidden_states: torch.Tensor,
        prev_block_output: torch.Tensor,
        prev_injection: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
        if (
            self.hc_two_stage_max_tokens
            # LoRA wraps the projections after __init__, and the op reads their
            # weights directly, which would skip the adapter's delta.
            and isinstance(self.input_mix_weight_up, ReplicatedLinear)
            and isinstance(
                self.input_mix_weight_down_block_inject, MergedColumnParallelLinear
            )
        ):
            return _hc_two_stage_combine_and_mix(
                hidden_states,
                prev_block_output,
                prev_injection,
                self.hc_norm.weight,
                self.input_mix_weight_down_block_inject.weight,
                self.w_down_inject_folded,
                self.input_mix_weight_up.weight,
                self.config.rms_norm_eps,
                self.hc_count,
                self.hc_lowrank,
                self.hc_two_stage_max_tokens,
            )

        hidden_states, xn = hc_combine_norm(
            hidden_states,
            prev_block_output,
            prev_injection,
            self.hc_norm.weight,
            self.config.rms_norm_eps,
            self.hc_count,
        )

        if self.use_combine:
            # produce injection logits for combine
            split_sizes = [self.hc_lowrank, self.hc_count, self.pad_size]
            down_and_injection = self.input_mix_weight_down_block_inject(xn)
            lowrank, injection, _ = down_and_injection.split(split_sizes, dim=-1)
        else:
            lowrank = self.input_mix_weight_down(xn)
            injection = None

        lowrank = hc_silu(lowrank, self.hc_count)
        gate = self.input_mix_weight_up(lowrank)  # [M, D]
        block_input = hc_gate_mix(xn, gate, self.hc_count)

        return hidden_states, block_input, injection

    @property
    def hyper_hidden_size(self) -> int:
        return self.hc_count * self.hidden_size


__all__ = [
    "GatedResidual",
    "GroupedGemmaRMSNorm",
    "HyperConnectionConfig",
]
