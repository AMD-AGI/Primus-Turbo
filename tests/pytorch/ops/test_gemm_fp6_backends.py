###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""The MXFP6 GEMM backends agree bit for bit (gfx950).

Every backend reads AITER's blobs and accumulates one fp32 chain over K in K128 order, so the native FlyDSL GEMM
(FLYDSL) must return AITER's bits, with and without the out buffer; with a bias, to AITER's bias epilogue where this
aiter has one (the second-pass bias of an aiter without it rounds twice and is not expected to agree). The operands
are the packers' own output for random bf16 inputs, at the shapes of the MXFP6 proposal's set: Flux-class and
AutoModel-class forward, dgrad and wgrad GEMMs, and the K sizes that are not a multiple of 512.
"""

import pytest
import torch

from primus_turbo.pytorch.core.backend import (
    BackendType,
    GlobalBackendManager,
    PrecisionType,
    dispatch_report,
    reset_dispatch_report,
)
from primus_turbo.pytorch.core.low_precision import ScalingGranularity
from primus_turbo.pytorch.kernels.gemm.gemm_fp6_impl import (
    aiter_has_a6w6_bias_epilogue,
    gemm_fp6_impl,
    gemm_fp6_out_impl,
)
from primus_turbo.pytorch.kernels.quantization.quantization_fp6_impl import (
    check_mxfp6_support,
    quantize_mxfp6_row,
)

MX = ScalingGranularity.MX_BLOCKWISE.value

# (M, N, K): forward / dgrad / wgrad of a 12B-class transformer layer (hidden 3072, FFN 12288, tokens 16384), the
# deep-K wgrads, an N that is not a multiple of 512, and K of 1024 ... 3328 (not a multiple of 512).
SHAPES = [
    (16384, 12288, 3072),
    (16384, 3072, 12288),
    (16384, 3072, 3072),
    (16384, 9216, 3072),
    (3072, 3072, 16384),
    (9216, 3072, 16384),
    (8192, 3072, 4352),
    (16384, 3072, 1024),
    (16384, 3072, 2304),
    (16384, 3072, 3328),
    (256, 256, 256),
    (512, 768, 1024),
]


@pytest.fixture(autouse=True)
def _reset_backend():
    yield
    GlobalBackendManager.reset()


def _skip_if_unsupported():
    supported, reason = check_mxfp6_support()
    if not supported:
        pytest.skip(reason)


def _blobs(m, n, k):
    gen = torch.Generator(device="cuda").manual_seed(m + 3 * n + 7 * k)
    a = torch.randn((m, k), dtype=torch.bfloat16, device="cuda", generator=gen)
    b = torch.randn((n, k), dtype=torch.bfloat16, device="cuda", generator=gen)
    return (*quantize_mxfp6_row(a), *quantize_mxfp6_row(b)), torch.randn(
        n, dtype=torch.bfloat16, device="cuda", generator=gen
    )


def _run(backend, blobs, m, n, k, bias=None, out=None):
    GlobalBackendManager.set_gemm_backend(backend, PrecisionType.FP6)
    if out is not None:
        gemm_fp6_out_impl(*blobs, out, m, n, k, MX, bias)
        return out
    return gemm_fp6_impl(*blobs, m, n, k, torch.bfloat16, MX, bias)


@pytest.mark.parametrize("m,n,k", SHAPES)
def test_flydsl_is_bit_identical_to_aiter(m, n, k):
    _skip_if_unsupported()
    blobs, _ = _blobs(m, n, k)
    expected = _run(BackendType.AITER, blobs, m, n, k)
    reset_dispatch_report()
    got = _run(BackendType.FLYDSL, blobs, m, n, k)
    assert {(r["backend"], r["source"]) for r in dispatch_report()} == {("FLYDSL", "user")}
    assert torch.equal(got.view(torch.int16), expected.view(torch.int16))
    out = torch.full((m, n), float("nan"), dtype=torch.bfloat16, device="cuda")
    _run(BackendType.FLYDSL, blobs, m, n, k, out=out)
    assert torch.equal(out.view(torch.int16), expected.view(torch.int16))


@pytest.mark.parametrize("m,n,k", SHAPES[:4] + SHAPES[-2:])
def test_flydsl_bias_epilogue_is_bit_identical_to_aiter_where_aiter_has_one(m, n, k):
    _skip_if_unsupported()
    blobs, bias = _blobs(m, n, k)
    if not aiter_has_a6w6_bias_epilogue("gemm_a6w6"):
        pytest.skip("this aiter has no A6W6 bias epilogue: its bias is a second pass that rounds twice")
    expected = _run(BackendType.AITER, blobs, m, n, k, bias)
    got = _run(BackendType.FLYDSL, blobs, m, n, k, bias)
    assert torch.equal(got.view(torch.int16), expected.view(torch.int16))


def test_autotune_race_gives_the_untuned_bits(monkeypatch):
    """FLYDSL and AITER are both raced; with or without a bias the tuned result equals the untuned one."""
    _skip_if_unsupported()
    m, n, k = 2048, 3072, 3072
    blobs, bias = _blobs(m, n, k)
    for b in (None, bias):
        untuned = _run(BackendType.FLYDSL, blobs, m, n, k, b)
        GlobalBackendManager.reset()
        GlobalBackendManager.set_auto_tune(True)
        try:
            tuned = gemm_fp6_impl(*blobs, m, n, k, torch.bfloat16, MX, b)
        finally:
            GlobalBackendManager.set_auto_tune(False)
        assert torch.equal(tuned.view(torch.int16), untuned.view(torch.int16))
