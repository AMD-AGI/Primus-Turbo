###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""zero_gemm_wgrad (dw = a^T @ b on the Zero* HIP GEMM, split over K, gfx950) against fp32 torch: every
split count of a few shapes, the default split, strided operands (slices of wider activations), and
bitwise determinism of the split-K sum.

    pytest tests/pytorch/ops/test_zero_gemm_wgrad.py
"""

import pytest
import torch

from primus_turbo.pytorch.core.utils import is_gfx950
from primus_turbo.pytorch.kernels.zero.runtime import module as _module
from primus_turbo.pytorch.ops.zero_gemm import default_wgrad_split, zero_gemm_wgrad

pytestmark = pytest.mark.skipif(
    not (torch.cuda.is_available() and is_gfx950() and _module("gemm") is not None),
    reason="zero_gemm_wgrad needs a build with Zero on a gfx950 GPU",
)


def _rel_err(out, a, b):
    ref = a.float().t() @ b.float()
    return ((out.float() - ref).abs().max() / ref.abs().max()).item()


@pytest.mark.parametrize(
    "K, M, N",
    [(64, 256, 256), (128, 256, 512), (1024, 512, 256), (2048, 768, 1536), (4096, 1536, 512)],
)
def test_wgrad_splits(K, M, N):
    gen = torch.Generator(device="cuda").manual_seed(K + M + N)
    a = torch.randn(K, M, device="cuda", generator=gen).bfloat16()
    b = torch.randn(K, N, device="cuda", generator=gen).bfloat16()
    steps = K // 64
    for split in sorted({1, 2, 3, 7, steps, default_wgrad_split(M, N, K)}):
        if split > steps:
            continue
        for _ in range(3):  # the split-K counters must come back to zero after every launch
            err = _rel_err(zero_gemm_wgrad(a, b, split_k=split), a, b)
            assert err < 1e-2, f"split={split}: rel err {err:.3g}"


def test_wgrad_strided_and_deterministic():
    gen = torch.Generator(device="cuda").manual_seed(7)
    wide = torch.randn(2048, 1024, device="cuda", generator=gen).bfloat16()
    a = wide[:, 256:768]  # rows 1024 elements apart
    b = torch.randn(2048, 512, device="cuda", generator=gen).bfloat16()
    out = torch.empty(512, 512, device="cuda", dtype=torch.bfloat16)
    first = zero_gemm_wgrad(a, b, split_k=5).clone()
    assert _rel_err(first, a, b) < 1e-2
    for _ in range(4):
        assert torch.equal(zero_gemm_wgrad(a, b, out=out, split_k=5), first)


def test_wgrad_segments():
    """a as segments in separate buffers (zero_a2a_gemm's exchanged operand): their columns side by side."""
    gen = torch.Generator(device="cuda").manual_seed(11)
    K, W, N = 1024, 512, 768
    own = torch.randn(4 * K, W, device="cuda", generator=gen).bfloat16()
    bank = torch.randn(4 * K, W, device="cuda", generator=gen).bfloat16()
    segs = [(own if s == 2 else bank)[s * K : (s + 1) * K] for s in range(4)]
    b = torch.randn(K, N, device="cuda", generator=gen).bfloat16()
    full = torch.cat(segs, dim=1)
    for split in (1, 3):
        assert _rel_err(zero_gemm_wgrad(segs, b, split_k=split), full, b) < 1e-2
