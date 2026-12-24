###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""Dual-cast MXFP8 quantize (``quantize_mxfp8_impl(..., with_trans=True)``, the FlyDSL dense kernel) on inputs of more
than 2^30 elements: one call on the whole tensor must give the same bytes as the same call on row slices of whole
128-row tiles, each below the limit, concatenated (MX blocks are 32 rows / 32 columns, so slices are independent).

Before the fix the kernel addressed its bf16 input with a 32-bit byte offset from the batch's first row, which wraps
at 2^31 bytes: every element from flat index 2^30 on was quantized from the wrong data, with no error raised."""

import pytest
import torch

from primus_turbo.pytorch.core.low_precision import (
    MXFP8_BLOCK_SIZE,
    ScalingRecipe,
    check_mxfp8_support,
)
from primus_turbo.pytorch.kernels.quantization.quantization_impl import (
    quantize_mxfp8_impl,
)

_ok, _why = check_mxfp8_support() if torch.cuda.is_available() else (False, "no GPU")
_GIB = 1 << 30
pytestmark = pytest.mark.skipif(not _ok, reason=f"needs MXFP8 support: {_why}")


def _free_gib():
    free, _ = torch.cuda.mem_get_info()
    return free / _GIB


def _dual(x, use_2d_block=False):
    recipe = ScalingRecipe(use_2d_block=use_2d_block)
    return quantize_mxfp8_impl(
        x,
        torch.float8_e4m3fn,
        None,
        MXFP8_BLOCK_SIZE,
        with_trans=True,
        scaling_recipe=recipe,
        scaling_recipe_for_trans=recipe,
    )


def _sliced(x, rows):
    parts = [_dual(x[s : s + rows]) for s in range(0, x.shape[0], rows)]
    return (
        torch.cat([p[0] for p in parts], 0),
        torch.cat([p[1] for p in parts], 0),
        torch.cat([p[2] for p in parts], 1),
        torch.cat([p[3] for p in parts], 1),
    )


def _assert_same_bytes(whole, ref):
    for name, a, b in zip(("row", "row scale", "col", "col scale"), whole, ref):
        assert a.shape == b.shape, f"{name}: {tuple(a.shape)} vs {tuple(b.shape)}"
        diff = (a.contiguous().view(torch.uint8) != b.contiguous().view(torch.uint8)).sum().item()
        assert diff == 0, f"{name}: {diff} bytes differ"


@pytest.mark.parametrize(
    "m, k",
    [
        (4096, 4096),  # small: the slice comparison itself
        (65536, 17408),  # 1.06 x 2^30 elements
        (69632, 20480),  # 1.33 x 2^30 elements
    ],
)
def test_dual_quant_matches_row_slices(m, k):
    if m * k >= _GIB and _free_gib() < 16:
        pytest.skip("needs about 16 GiB of free device memory")
    torch.manual_seed(0)
    x = torch.randn(m, k, device="cuda", dtype=torch.bfloat16)
    rows = max(128, ((1 << 29) // k) // 128 * 128)  # slices of whole 128-row tiles under 2^29 elements
    _assert_same_bytes(_dual(x), _sliced(x, rows))


def test_a_batch_with_a_2_31_element_output_is_refused():
    """The fp8 outputs keep 32-bit byte offsets per batch: a batch whose padded output reaches 2^31 elements raises
    instead of being written wrong."""
    from primus_turbo.common.flydsl.quantization.mxfp8_quant_flydsl import quant_mxfp8_raw

    if _free_gib() < 6:
        pytest.skip("needs about 6 GiB of free device memory")
    x = torch.empty(1 << 16, 1 << 15, device="cuda", dtype=torch.bfloat16)  # exactly 2^31 elements
    with pytest.raises(ValueError, match="2\\^31"):
        quant_mxfp8_raw(x, torch.float8_e4m3fn)
