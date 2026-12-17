# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Tests for the gfx1201 small-M bf16 K=2048 linear."""

import pytest
import torch
import torch.nn.functional as F

from vllm.model_executor.layers.rocm_small_linear import rocm_small_linear_k2048
from vllm.platforms import current_platform


def _gfx1201() -> bool:
    if not current_platform.is_rocm() or not torch.cuda.is_available():
        return False
    try:
        arch = getattr(torch.cuda.get_device_properties(0), "gcnArchName", "")
        return "gfx1201" in str(arch)
    except Exception:  # noqa: BLE001
        return False


pytestmark = pytest.mark.skipif(not _gfx1201(), reason="needs a gfx1201 (RDNA4) GPU")


@pytest.mark.parametrize("m", [1, 2])
@pytest.mark.parametrize("n", [32, 640, 2048, 4608])
def test_matches_f_linear(m: int, n: int) -> None:
    torch.manual_seed(7)
    dev = torch.device("cuda")
    x = torch.randn((m, 2048), dtype=torch.bfloat16, device=dev)
    w = torch.randn((n, 2048), dtype=torch.bfloat16, device=dev)
    got = rocm_small_linear_k2048(x, w)
    ref = F.linear(x, w)
    assert got.shape == ref.shape and got.dtype == ref.dtype
    assert torch.isfinite(got).all()
    # Both paths use f32 accumulation and one bf16 round; allow one bf16 ULP.
    torch.testing.assert_close(got, ref, rtol=8e-3, atol=8e-3)


def test_prefill_falls_back() -> None:
    dev = torch.device("cuda")
    x = torch.randn((4, 2048), dtype=torch.bfloat16, device=dev)
    w = torch.randn((32, 2048), dtype=torch.bfloat16, device=dev)
    torch.testing.assert_close(
        rocm_small_linear_k2048(x, w), F.linear(x, w), rtol=0, atol=0
    )
