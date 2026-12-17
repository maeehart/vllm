# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Tests for the gfx1201 GDN fused in_proj_qkvz + in_proj_ba op."""

import pytest
import torch
import torch.nn.functional as F

from vllm.model_executor.layers.mamba.gdn.rocm_gdn_inproj import rocm_gdn_inproj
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
def test_matches_f_linear(m: int) -> None:
    torch.manual_seed(7)
    dev = torch.device("cuda")
    x = torch.randn((m, 2048), dtype=torch.bfloat16, device=dev)
    wq = torch.randn((6144, 2048), dtype=torch.bfloat16, device=dev)
    wb = torch.randn((32, 2048), dtype=torch.bfloat16, device=dev)
    qkvz, ba = rocm_gdn_inproj(x, wq, wb)
    torch.testing.assert_close(qkvz, F.linear(x, wq), rtol=8e-3, atol=8e-3)
    torch.testing.assert_close(ba, F.linear(x, wb), rtol=8e-3, atol=8e-3)


def test_prefill_falls_back() -> None:
    dev = torch.device("cuda")
    x = torch.randn((4, 2048), dtype=torch.bfloat16, device=dev)
    wq = torch.randn((6144, 2048), dtype=torch.bfloat16, device=dev)
    wb = torch.randn((32, 2048), dtype=torch.bfloat16, device=dev)
    qkvz, ba = rocm_gdn_inproj(x, wq, wb)
    ref_q, ref_b = F.linear(x, wq), F.linear(x, wb)
    torch.testing.assert_close(qkvz, ref_q, rtol=0, atol=0)
    torch.testing.assert_close(ba, ref_b, rtol=0, atol=0)
