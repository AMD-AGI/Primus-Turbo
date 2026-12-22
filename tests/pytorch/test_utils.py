###############################################################################
# Copyright (c) 2025, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

import os

import pytest
import torch

from primus_turbo.pytorch.core.low_precision import is_fp8_dtype
from primus_turbo.pytorch.kernels.attention.attention_impl import (
    FlashAttnDenseDispatcher,
    FlashAttnVarlenDispatcher,
    resolve_flash_attn_backend,
)

# The checkout these tests belong to.
_REPO_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def child_process_env(env=None):
    """``env`` (default ``os.environ``) for a test's child Python process, with the checkout first on
    ``PYTHONPATH`` and the existing entries after it: the children run the checkout's ``primus_turbo``
    and ``tests``, the code the tests belong to, as the test process does (``tests/conftest.py``
    checks that it does and that the checkout is built)."""
    env = dict(os.environ if env is None else env)
    paths = [_REPO_ROOT, *(env.get("PYTHONPATH") or "").split(os.pathsep)]
    env["PYTHONPATH"] = os.pathsep.join(dict.fromkeys(p for p in paths if p))
    return env


def is_ROCM():
    return torch.cuda.is_available() and torch.version.hip


# TODO: Need to check again whether these values are reasonable.
def get_tolerances(dtype):
    if dtype == torch.float32:
        return dict(rtol=1e-4, atol=1e-4)
    elif dtype == torch.float16:
        return dict(rtol=1e-2, atol=1e-2)
    elif dtype == torch.bfloat16:
        return dict(rtol=1e-2, atol=1e-2)
    elif is_fp8_dtype(dtype):
        return dict(rtol=1e-1, atol=1e-1)
    elif dtype == torch.float4_e2m1fn_x2:
        return dict(rtol=0.5, atol=0.5)
    else:
        raise ValueError(f"Unsupported dtype: {dtype}")


###################################################################


# Relative Error
# Note: x is ref
def relative_error(x: torch.Tensor, y: torch.Tensor):
    x, y = x.float(), y.float()
    return (torch.norm(x - y) / torch.norm(x)).detach().item()


# MSE Error
def mean_squared_error(x: torch.Tensor, y: torch.Tensor):
    x, y = x.float(), y.float()
    return torch.mean((x - y) ** 2).item()


# Max Abs Error
def max_abs_error(x: torch.Tensor, y: torch.Tensor):
    x, y = x.float(), y.float()
    return torch.max(torch.abs(x - y)).item()


# Cosine Similarity
def cosine_similarity(x: torch.Tensor, y: torch.Tensor):
    x, y = x.flatten().float(), y.flatten().float()
    return torch.nn.functional.cosine_similarity(x, y, dim=0).item()


# Symmetric Similarity
def symmetric_similarity_diff(x, y):
    x, y = x.double(), y.double()
    denominator = (x * x + y * y).sum()
    sim = 2 * (x * y).sum() / denominator
    return 1 - sim


# SNR
# Note: x is ref
def compute_snr(x: torch.Tensor, y: torch.Tensor):
    x, y = x.float(), y.float()
    signal_power = torch.norm(x).pow(2)
    noise_power = torch.norm(x - y).pow(2)
    return 10 * torch.log10(signal_power / (noise_power + 1e-12)).detach().item()


def pinned_backend_takes(backend, varlen=False, **kwargs) -> bool:
    """Whether a pinned backend implements these inputs (True when nothing is pinned).

    A False also asserts the resolver refuses them outright: a backend the caller pinned must
    never be swapped for another one behind their back. So the combos this returns False for
    stay covered -- by that refusal -- instead of dropping out of the run as skips.
    """
    if backend is None:
        return True
    dispatcher = FlashAttnVarlenDispatcher if varlen else FlashAttnDenseDispatcher
    if dispatcher._backends[backend].impl.can_handle(**kwargs):
        return True
    with pytest.raises(ValueError, match="cannot handle the given inputs"):
        resolve_flash_attn_backend(varlen=varlen, user_backend=backend, **kwargs)
    return False
