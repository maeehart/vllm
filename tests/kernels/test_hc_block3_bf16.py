# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Tests for the gfx1201 three-launch hyperconnection block."""

import pytest
import torch

from vllm.models.qwen4_exp.amd.rocm_hc_block import _ref, rocm_hc_block3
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
def test_matches_reference(m: int) -> None:
    torch.manual_seed(7)
    dev = torch.device("cuda")
    res = torch.randn((m, 8192), dtype=torch.bfloat16, device=dev)
    out = torch.randn((m, 2048), dtype=torch.bfloat16, device=dev)
    inj = torch.randn((m, 4), dtype=torch.bfloat16, device=dev)
    wn = torch.randn((8192,), dtype=torch.bfloat16, device=dev)
    wd = torch.randn((272, 8192), dtype=torch.bfloat16, device=dev)
    wu = torch.randn((8192, 256), dtype=torch.bfloat16, device=dev)
    got = rocm_hc_block3(res, out, inj, wn, wd, wu, 4, 1e-6)
    ref = _ref(res, out, inj, wn, wd, wu, 4, 1e-6)
    for g, r in zip(got, ref):
        assert g.shape == r.shape and g.dtype == r.dtype
        assert torch.isfinite(g).all()
        torch.testing.assert_close(g, r, rtol=8e-3, atol=8e-3)
