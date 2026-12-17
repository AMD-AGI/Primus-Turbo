###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""The MXFP6 GEMM backends agree bit for bit (gfx950).

Every backend reads AITER's blobs and accumulates one fp32 chain over K in K128 order, so the native FlyDSL GEMM
(FLYDSL) and the hybrid kernels (FLYDSL_HYBRID: the aiter-layout entry) must return AITER's bits, and each other's,
with and without the out buffer; with a bias, AITER's bits where this aiter has a
bias epilogue (not yet observed on a real aiter; rounding once is assumed there), else the exact contract each of the
two keeps (the second-pass bias
of an aiter without an epilogue rounds twice, so the bits differ by design). The operands
are the packers' own output for random bf16 inputs, at a set of transformer-layer shapes: Flux-class and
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
    mxfp6_pack_layout,
    quantize_mxfp6_col,
    quantize_mxfp6_dual,
    quantize_mxfp6_fused_dual,
    quantize_mxfp6_row,
    tag_mxfp6_pack,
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


FLYDSL_BACKENDS = [BackendType.FLYDSL, BackendType.FLYDSL_HYBRID]


@pytest.mark.parametrize("backend", FLYDSL_BACKENDS, ids=lambda b: b.name)
@pytest.mark.parametrize("m,n,k", SHAPES)
def test_flydsl_backends_are_bit_identical_to_aiter(m, n, k, backend):
    _skip_if_unsupported()
    blobs, _ = _blobs(m, n, k)
    expected = _run(BackendType.AITER, blobs, m, n, k)
    reset_dispatch_report()
    got = _run(backend, blobs, m, n, k)
    assert {(r["backend"], r["source"]) for r in dispatch_report()} == {(backend.name, "user")}
    assert torch.equal(got.view(torch.int16), expected.view(torch.int16))
    out = torch.full((m, n), float("nan"), dtype=torch.bfloat16, device="cuda")
    _run(backend, blobs, m, n, k, out=out)
    assert torch.equal(out.view(torch.int16), expected.view(torch.int16))


@pytest.mark.parametrize("into_out", [False, True], ids=["alloc", "out"])
@pytest.mark.parametrize("m,n,k", SHAPES)
def test_hybrid_and_native_agree_bit_for_bit_with_a_bias(m, n, k, into_out):
    """Both FlyDSL backends add the bias to the fp32 accumulator and round once: the same bits, whatever the
    installed aiter does. This is what lets autotune race them on AITER's layout."""
    _skip_if_unsupported()
    blobs, bias = _blobs(m, n, k)

    def run(backend):
        out = torch.full((m, n), float("nan"), dtype=torch.bfloat16, device="cuda") if into_out else None
        return _run(backend, blobs, m, n, k, bias, out)

    native, hybrid = run(BackendType.FLYDSL), run(BackendType.FLYDSL_HYBRID)
    assert torch.equal(native.view(torch.int16), hybrid.view(torch.int16))


def _bf16_half_ulp(x):
    """Half the bf16 spacing at each element of ``x`` (float64), i.e. the most round-to-nearest into bf16 can move a
    value that lands on ``x``; at zero, half the smallest subnormal."""
    exponent = torch.frexp(x)[1].to(torch.float64)  # |x| in [2^(e-1), 2^e)
    return torch.where(x == 0, 2.0**-134, torch.exp2(torch.clamp(exponent - 9, min=-134)))


@pytest.mark.parametrize("backend", FLYDSL_BACKENDS, ids=lambda b: b.name)
@pytest.mark.parametrize("m,n,k", SHAPES[:4] + SHAPES[-2:])
@pytest.mark.parametrize("into_out", [False, True], ids=["alloc", "out"])
def test_flydsl_bias_matches_aiters_contract(m, n, k, into_out, backend):
    """With a bias a FlyDSL backend adds it in its store epilogue: ``bf16(acc + bias)``, one rounding. Where this aiter has a
    bias epilogue it rounds once too and the two agree bit for bit. An aiter without one makes the AITER backend add
    the bias in a second pass, ``bf16(bf16(acc) + bias)``: those differ wherever the first rounding moves the sum
    across a bf16 boundary (and, where the bias cancels the product, by many steps of a small result). So against
    that aiter each backend is held to its own exact contract in terms of the bias-free output ``plain`` (bit-identical
    across backends, checked first): AITER returns exactly ``bf16(plain + bias)``, and a FlyDSL backend lies within half a bf16
    step of ``plain`` plus half a step of its own result of ``plain + bias``."""
    _skip_if_unsupported()
    blobs, bias = _blobs(m, n, k)
    entry = "gemm_a6w6_asm" if into_out else "gemm_a6w6"

    def run(backend, b):
        out = torch.full((m, n), float("nan"), dtype=torch.bfloat16, device="cuda") if into_out else None
        return _run(backend, blobs, m, n, k, b, out)

    plain = run(backend, None)
    assert torch.equal(plain.view(torch.int16), run(BackendType.AITER, None).view(torch.int16))
    ref, got = run(BackendType.AITER, bias), run(backend, bias)
    if aiter_has_a6w6_bias_epilogue(entry):
        assert torch.equal(got.view(torch.int16), ref.view(torch.int16))
        return
    assert torch.equal(ref, (plain.float() + bias.float()).to(torch.bfloat16))
    exact = plain.double() + bias.double()
    bound = _bf16_half_ulp(plain.double()) + _bf16_half_ulp(got.double())
    assert ((got.double() - exact).abs() - bound).max().item() <= 0


def test_autotune_race_gives_the_untuned_bits(monkeypatch):
    """Autotune races the FlyDSL backends only (AITER is ``autotune=False``, and the hybrid joins the race where the
    call opted into it, here by ``default_backend``); with or without a bias the tuned result equals the untuned one,
    and so does the process-wide switch's alone, which tunes the native kernel."""
    _skip_if_unsupported()
    m, n, k = 2048, 3072, 3072
    blobs, bias = _blobs(m, n, k)
    for b in (None, bias):
        untuned = _run(BackendType.FLYDSL_HYBRID, blobs, m, n, k, b)
        GlobalBackendManager.reset()
        GlobalBackendManager.set_auto_tune(True)
        try:
            for default_backend in (BackendType.FLYDSL_HYBRID.value, None):
                tuned = gemm_fp6_impl(*blobs, m, n, k, torch.bfloat16, MX, b, "aiter", default_backend)
                assert torch.equal(tuned.view(torch.int16), untuned.view(torch.int16))
        finally:
            GlobalBackendManager.set_auto_tune(False)


def test_packers_tag_their_blobs_and_the_tag_reaches_the_gemm_custom_op():
    """Every packer records the pack layout on the blobs it returns; the record survives the ``gemm_fp6_impl`` custom
    op boundary in eager mode, so a blob packed for another layout raises there instead of being misread."""
    _skip_if_unsupported()
    x = torch.randn((256, 256), dtype=torch.bfloat16, device="cuda")
    row, row_s, col, col_s = quantize_mxfp6_dual(x)
    packs = (
        *quantize_mxfp6_row(x),
        *quantize_mxfp6_col(x),
        row,
        row_s,
        col,
        col_s,
        *quantize_mxfp6_fused_dual(x)[:4],
    )
    assert all(mxfp6_pack_layout(t) == "aiter" for t in packs)
    gemm_fp6_impl(row, row_s, row, row_s, 256, 256, 256, torch.bfloat16, MX)  # an aiter-tagged pair runs
    tag_mxfp6_pack("ts_a", row)
    with pytest.raises(ValueError, match="packed as 'ts_a'"):
        gemm_fp6_impl(row, row_s, row, row_s, 256, 256, 256, torch.bfloat16, MX)
