###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""SwiGLU-with-probs kernels that also return the abs-max partials of what they store
(``swiglu_fwd_with_probs_amax`` / ``swiglu_bwd_with_probs_amax``): the stored values are bitwise the masked
kernels' own, the partials' max is the abs-max of the stored rows, and a tensorwise FP8 cast given the partials
gives the bytes and the scale of the cast that reads the tensor."""

import pytest
import torch

from primus_turbo.pytorch.core.low_precision import float8_e4m3, float8_e5m2
from primus_turbo.pytorch.kernels.activation.swiglu_impl import (
    AMAX_PARTIALS_MAX,
    swiglu_bwd_with_probs,
    swiglu_bwd_with_probs_amax,
    swiglu_fwd_with_probs,
    swiglu_fwd_with_probs_amax,
)
from primus_turbo.pytorch.kernels.quantization.quantization_impl import (
    quantize_fp8_tensorwise_pad_impl,
)

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")


def _inputs(counts, ffn, pad_rows=0, interleave=False, seed=0):
    """Rows the mask skips hold values a thousand times larger, so counting them would show in the amax."""
    torch.manual_seed(seed)
    rows = sum(counts) + pad_rows
    x = torch.randn(rows, 2 * ffn, device="cuda", dtype=torch.bfloat16)
    probs = torch.rand(rows, device="cuda", dtype=torch.float32)
    row_mask = torch.zeros(rows, device="cuda", dtype=torch.int64)
    kept = torch.randperm(rows, device="cuda")[: sum(counts)] if interleave else torch.arange(sum(counts))
    row_mask[kept] = 1
    x[row_mask == 0] *= 1000
    return x, probs, row_mask


@pytest.mark.parametrize("ffn", [2880, 14336])
@pytest.mark.parametrize("clamp", [None, 7.0])
@pytest.mark.parametrize(
    "counts, pad_rows, interleave",
    [
        ([700, 0, 333, 1024], 0, False),
        ([1, 2, 3, 4], 0, False),
        ([300, 211], 77, False),
        ([300, 211], 77, True),
    ],
)
def test_amax_kernels_store_the_same_values(ffn, clamp, counts, pad_rows, interleave):
    x, probs, row_mask = _inputs(counts, ffn, pad_rows, interleave)
    kept = row_mask.bool()

    ref = swiglu_fwd_with_probs(x, probs, row_mask, clamp)
    out, amax = swiglu_fwd_with_probs_amax(x, probs, row_mask, clamp)
    assert torch.equal(out[kept], ref[kept])
    assert amax.dtype == torch.float32 and 1 <= amax.numel() <= AMAX_PARTIALS_MAX
    assert bool((amax >= 0).all())
    assert amax.max() == ref[kept].abs().max().float()

    grad = torch.randn_like(ref)
    grad[~kept] *= 1000
    ref_gx, ref_gp = swiglu_bwd_with_probs(grad, x, probs, row_mask, clamp)
    gx, gp, gamax = swiglu_bwd_with_probs_amax(grad, x, probs, row_mask, clamp)
    assert torch.equal(gx[kept], ref_gx[kept])
    assert torch.equal(gp, ref_gp)
    assert gamax.max() == ref_gx[kept].abs().max().float()


def test_amax_entry_points_check_their_inputs():
    x, probs, row_mask = _inputs([64], 2880)
    with pytest.raises(ValueError):
        swiglu_fwd_with_probs_amax(x, probs, row_mask.int())
    with pytest.raises(ValueError):
        swiglu_fwd_with_probs_amax(x[:, :-1], probs, row_mask)
    with pytest.raises(ValueError):
        swiglu_bwd_with_probs_amax(torch.zeros(64, 2879, device="cuda", dtype=x.dtype), x, probs, row_mask)


@pytest.mark.parametrize("dtype", [float8_e4m3, float8_e5m2])
@pytest.mark.parametrize("k_align", [128, 1])
def test_cast_with_partials_is_the_cast_that_reads(dtype, k_align):
    """Every row kept (exact token counts, as the grouped GEMM experts run): the FP8 bytes and scale from
    the partials are bitwise those of the cast that reads the tensor."""
    x, probs, row_mask = _inputs([700, 0, 333, 1024], 2880)
    out, amax = swiglu_fwd_with_probs_amax(x, probs, row_mask)
    grad = torch.randn_like(out)
    gx, _, gamax = swiglu_bwd_with_probs_amax(grad, x, probs, row_mask)
    for t, partials in ((out, amax), (gx, gamax)):
        ref_data, ref_scale_inv = quantize_fp8_tensorwise_pad_impl(t, dtype, k_align=k_align)
        data, scale_inv = quantize_fp8_tensorwise_pad_impl(t, dtype, k_align=k_align, amax_partials=partials)
        assert torch.equal(scale_inv, ref_scale_inv)
        assert torch.equal(data.view(torch.uint8), ref_data.view(torch.uint8))


def test_all_rows_masked_gives_zero_partials():
    x, probs, row_mask = _inputs([0, 0], 2880, pad_rows=64)
    _, amax = swiglu_fwd_with_probs_amax(x, probs, row_mask)
    _, _, gamax = swiglu_bwd_with_probs_amax(
        torch.randn(64, 2880, device="cuda", dtype=x.dtype), x, probs, row_mask
    )
    assert torch.equal(amax, torch.zeros_like(amax)) and torch.equal(gamax, torch.zeros_like(gamax))


def test_no_rows():
    x, probs, row_mask = _inputs([], 2880)
    out, amax = swiglu_fwd_with_probs_amax(x, probs, row_mask)
    gx, gp, gamax = swiglu_bwd_with_probs_amax(torch.empty_like(out), x, probs, row_mask)
    assert out.shape == (0, 2880) and gx.shape == (0, 5760) and gp.shape == (0,)
    assert torch.equal(amax, torch.zeros_like(amax)) and torch.equal(gamax, torch.zeros_like(gamax))
