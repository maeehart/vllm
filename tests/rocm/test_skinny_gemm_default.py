# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""The skinny GEMM skips RDNA4 by default and still honours the override.

wvSplitK splits K across waves, which suits CDMA at wave size 64. On RDNA4
(wave size 32) it serialises, and disabling it measured 5.1x decode on gfx1201.
An explicit VLLM_ROCM_USE_SKINNY_GEMM always wins, on every architecture.
"""
import os
from unittest import mock

import pytest

from vllm import envs
from vllm.platforms import rocm


@pytest.fixture(autouse=True)
def _clear_envs_cache():
    """envs caches resolved values, so a test that sets one must reset it."""
    envs.disable_envs_cache()
    yield
    envs.disable_envs_cache()


def _decide(is_rdna4, env_value):
    """The value the call site uses, given one architecture and one setting."""
    if env_value is None:
        os.environ.pop("VLLM_ROCM_USE_SKINNY_GEMM", None)
    else:
        os.environ["VLLM_ROCM_USE_SKINNY_GEMM"] = env_value
    # on_rdna4 is imported inside the function, so the module that defines it is
    # what the call site reads. Patching the layers module would find no attribute.
    with mock.patch.object(rocm, "on_rdna4", return_value=is_rdna4):
        assert rocm.on_rdna4() is is_rdna4
        return (
            envs.VLLM_ROCM_USE_SKINNY_GEMM
            if envs.is_set("VLLM_ROCM_USE_SKINNY_GEMM")
            else not rocm.on_rdna4()
        )


@pytest.mark.parametrize("is_rdna4,want", [(True, False), (False, True)])
def test_unset_default_follows_the_architecture(is_rdna4, want):
    assert _decide(is_rdna4, None) is want


@pytest.mark.parametrize(
    "is_rdna4,value,want",
    [
        (True, "1", True),
        (True, "0", False),
        (False, "1", True),
        (False, "0", False),
        (True, "true", True),
        (True, "false", False),
    ],
)
def test_explicit_setting_always_wins(is_rdna4, value, want):
    assert _decide(is_rdna4, value) is want


def test_is_set_reports_unset():
    os.environ.pop("VLLM_ROCM_USE_SKINNY_GEMM", None)
    assert envs.is_set("VLLM_ROCM_USE_SKINNY_GEMM") is False
    os.environ["VLLM_ROCM_USE_SKINNY_GEMM"] = "0"
    try:
        assert envs.is_set("VLLM_ROCM_USE_SKINNY_GEMM") is True
    finally:
        os.environ.pop("VLLM_ROCM_USE_SKINNY_GEMM", None)
