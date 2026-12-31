###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""Dense HIP MXFP4 / MXFP8 quantizers on tensors of more than 2^31 elements.

The dense kernels addressed their input and outputs with 32-bit ``row * N + col`` products, which wrap once a
tensor reaches 2^31 elements (the input, 2 bytes per element) or 2^31 packed output bytes. The result was an
out-of-bounds access (a GPU memory fault) or, when the wrapped address was still mapped, a quantization of the
wrong data.

The kernels are called through the HIP ops directly, so the FlyDSL path is never taken. Each MX block is 32
elements along the contraction axis and every output row (column) depends on its own input row (column) only, so
a sampled slice of the full result must equal the same op on the sliced input, which is far below the limit:
rows of the row-wise outputs and columns of the column-wise outputs are compared byte for byte at the start, at
the first index past each 32-bit limit and at the end of the tensor."""

import pytest
import torch

from primus_turbo.pytorch.core.low_precision import (
    MXFP4_BLOCK_SIZE,
    MXFP4_PADDING_ALIGN_SIZE,
    MXFP8_BLOCK_SIZE,
    MXFP8_PADDING_ALIGN_SIZE,
    check_mxfp4_support,
)
from primus_turbo.pytorch.core.utils import is_gfx950

_GIB = 1 << 30
_LIMIT = 1 << 31
_SLICE = 256  # whole 128-row tiles, and a multiple of the 32-element MX block and the 16-row shuffle tile
_ok_fp4, _why_fp4 = check_mxfp4_support() if torch.cuda.is_available() else (False, "no GPU")
pytestmark = [
    pytest.mark.skipif(
        not (torch.cuda.is_available() and is_gfx950() and _ok_fp4), reason=f"needs gfx950: {_why_fp4}"
    ),
]

# (M, N): a [262080, 8960] BF16 activation has 2.35e9 elements, past 2^31 for the input offset only;
# 262080 x 17408 has 2.28e9 packed FP4 bytes per output, past 2^31 for the output offsets too.
_INPUT_SHAPE = (262080, 8960)
_OUTPUT_SHAPE = (262080, 17408)


def _ops():
    return torch.ops.primus_turbo_cpp_extension


def _mxfp4_dual(x, shuffle_row=False, shuffle_col=False):
    return _ops().quantize_mxfp4_dual(
        x,
        torch.float4_e2m1fn_x2,
        MXFP4_PADDING_ALIGN_SIZE,
        False,
        False,
        False,
        False,
        False,
        False,
        False,
        shuffle_row,
        False,
        shuffle_col,
        0,
    )


def _mxfp4_single(x, axis, shuffle=False):
    return _ops().quantize_mxfp4(
        x, torch.float4_e2m1fn_x2, axis, MXFP4_PADDING_ALIGN_SIZE, False, False, False, False, shuffle, 0
    )


def _mxfp8_dual(x, shuffle_row=False, shuffle_col=False):
    return _ops().quantize_mxfp8_dual(
        x, torch.float8_e4m3fn, MXFP8_PADDING_ALIGN_SIZE, False, False, False, shuffle_row, False, shuffle_col
    )


def _mxfp8_single(x, axis, shuffle=False):
    return _ops().quantize_mxfp8(
        x, torch.float8_e4m3fn, axis, MXFP8_PADDING_ALIGN_SIZE, False, False, shuffle
    )


def _bytes(t):
    return t.contiguous().view(torch.uint8)


def _sample_points(extent, limit_index):
    """Slice starts: both ends and the first index at which a 32-bit product wraps (``limit_index``)."""
    points = {0, extent - _SLICE}
    for idx in limit_index:
        points.add(min(max(idx // _SLICE * _SLICE, 0), extent - _SLICE))
    return sorted(points)


@pytest.fixture(autouse=True)
def _release_memory():
    yield
    torch.cuda.empty_cache()


def _make_input(m, n, out_bytes_per_elem):
    """``out_bytes_per_elem``: bytes of quantized output (both directions) per input element: 1 for the FP4
    dual (two outputs of half a byte), 2 for the FP8 dual. Adds the column-slice copies and some headroom."""
    needed = (m * n * (2 + out_bytes_per_elem) + 2 * m * n // 16 + 2 * m * _SLICE * 2) / _GIB + 2
    free, _ = torch.cuda.mem_get_info()
    if free / _GIB < needed:
        pytest.skip(f"needs about {needed:.0f} GiB of free device memory")
    gen = torch.Generator(device="cuda").manual_seed(0)
    return torch.randn(m, n, device="cuda", dtype=torch.bfloat16, generator=gen)


def _check_rowwise(x, whole, small_op, elems_per_byte):
    """``whole`` = (data, scale) of the full row-wise quantization; compare sampled row slices."""
    m, n = x.shape
    data, scale = whole
    k_packed = n // elems_per_byte
    points = _sample_points(m, [_LIMIT // n, _LIMIT // k_packed, _LIMIT // (n // MXFP4_BLOCK_SIZE)])
    for r0 in points:
        ref_data, ref_scale = small_op(x[r0 : r0 + _SLICE])
        assert torch.equal(_bytes(data[r0 : r0 + _SLICE]), _bytes(ref_data)), f"row data differs at row {r0}"
        assert torch.equal(_bytes(scale[r0 : r0 + _SLICE]), _bytes(ref_scale)), (
            f"row scale differs at row {r0}"
        )


def _check_colwise(x, whole, small_op):
    """``whole`` = (data, scale) of the full column-wise quantization (one row per input column); compare
    sampled column slices against the op on the contiguous column slice of the input."""
    m, n = x.shape
    data, scale = whole
    m_packed = data.shape[1]  # the padded packed row stride the kernel uses (grouped padding included)
    points = _sample_points(n, [_LIMIT // m_packed, _LIMIT // m])
    for c0 in points:
        ref_data, ref_scale = small_op(x[:, c0 : c0 + _SLICE].contiguous())
        assert torch.equal(_bytes(data[c0 : c0 + _SLICE]), _bytes(ref_data)), f"col data differs at col {c0}"
        assert torch.equal(_bytes(scale[c0 : c0 + _SLICE]), _bytes(ref_scale)), (
            f"col scale differs at col {c0}"
        )


@pytest.mark.parametrize("shuffle", [False, True], ids=["plain", "shuffled"])
@pytest.mark.parametrize("shape", [_INPUT_SHAPE, _OUTPUT_SHAPE], ids=["in2e31", "out2e31"])
@pytest.mark.parametrize("kernel", ["dual", "single_row", "single_col"])
def test_mxfp4_hip_matches_slices(kernel, shape, shuffle):
    if shuffle and shape == _INPUT_SHAPE and kernel != "dual":
        pytest.skip("the output stays below 2^31 and the input offset is covered by the plain case")
    x = _make_input(*shape, 1)
    if kernel == "dual":
        row_data, row_scale, col_data, col_scale = _mxfp4_dual(x, shuffle, shuffle)
        _check_rowwise(
            x,
            (row_data, row_scale),
            lambda s: _mxfp4_dual(s, shuffle, shuffle)[:2],
            2,
        )
        _check_colwise(x, (col_data, col_scale), lambda s: _mxfp4_dual(s, shuffle, shuffle)[2:])
    elif kernel == "single_row":
        whole = _mxfp4_single(x, 1, shuffle)
        _check_rowwise(x, whole, lambda s: _mxfp4_single(s, 1, shuffle), 2)
    else:
        whole = _mxfp4_single(x, 0, shuffle)
        _check_colwise(x, whole, lambda s: _mxfp4_single(s, 0, shuffle))


@pytest.mark.parametrize("shuffle", [False, True], ids=["plain", "shuffled"])
@pytest.mark.parametrize("kernel", ["dual", "single_row", "single_col"])
def test_mxfp8_hip_matches_slices(kernel, shuffle):
    """The MXFP8 kernels already used 64-bit offsets for the input and the plain outputs; the shuffled-layout
    offset of ``compute_shuffled_index`` (shared with MXFP4) was 32-bit, and an FP8 output has one byte per
    element, so 2^31 elements are enough to wrap it."""
    x = _make_input(*_INPUT_SHAPE, 2)
    if kernel == "dual":
        row_data, row_scale, col_data, col_scale = _mxfp8_dual(x, shuffle, shuffle)
        _check_rowwise(x, (row_data, row_scale), lambda s: _mxfp8_dual(s, shuffle, shuffle)[:2], 1)
        _check_colwise(x, (col_data, col_scale), lambda s: _mxfp8_dual(s, shuffle, shuffle)[2:])
    elif kernel == "single_row":
        _check_rowwise(x, _mxfp8_single(x, 1, shuffle), lambda s: _mxfp8_single(s, 1, shuffle), 1)
    else:
        _check_colwise(x, _mxfp8_single(x, 0, shuffle), lambda s: _mxfp8_single(s, 0, shuffle))


_GROUP0 = (
    131072  # first group's rows: a multiple of the slice, so no sampled slice crosses the group boundary
)


def _lens(m):
    return torch.tensor([_GROUP0, m - _GROUP0], device="cuda", dtype=torch.int64)


def _offs(lens):
    return torch.cat([torch.zeros(1, device="cuda", dtype=torch.int64), lens.cumsum(0)])


def _grouped_mxfp8_single(x, lens, axis, shuffle):
    out = _ops().grouped_quantize_mxfp8(
        x, lens, _offs(lens), torch.float8_e4m3fn, axis, MXFP8_PADDING_ALIGN_SIZE, False, False, shuffle
    )
    return out[:2], out[3]


def _grouped_mxfp8_dual(x, lens, shuffle):
    out = _ops().grouped_quantize_mxfp8_dual(
        x, lens, _offs(lens), torch.float8_e4m3fn, False, False, False, shuffle, False, shuffle
    )
    return out[:4], out[5]


def _check_grouped_rowwise(x, data, scale, offs_padded, ref_fn):
    """Row ``r`` of group ``g`` lands at ``offs_padded[g] + r - group_offs[g]``; the reference is the one-group op
    on the row slice (its padded rows after the slice are ignored)."""
    m, n = x.shape
    starts = [0, _GROUP0]
    padded = offs_padded.tolist()
    for r0 in _sample_points(m, [_LIMIT // n, _LIMIT // (n // MXFP8_BLOCK_SIZE)]):
        g = 1 if r0 >= _GROUP0 else 0
        o = padded[g] + r0 - starts[g]
        ref_data, ref_scale = ref_fn(x[r0 : r0 + _SLICE])
        assert torch.equal(_bytes(data[o : o + _SLICE]), _bytes(ref_data[:_SLICE])), (
            f"row data differs at {r0}"
        )
        assert torch.equal(_bytes(scale[o : o + _SLICE]), _bytes(ref_scale[:_SLICE])), (
            f"row scale differs at {r0}"
        )


@pytest.mark.parametrize("shuffle", [False, True], ids=["plain", "shuffled"])
@pytest.mark.parametrize("kernel", ["dual", "single_row", "single_col"])
def test_grouped_mxfp8_hip_matches_slices(kernel, shuffle):
    """Grouped MXFP8 (two groups, 2.35e9 elements in all): the shuffled outputs go through
    ``compute_shuffled_index`` too. A row slice is the one-group op on the slice; a column slice is the same
    two-group op on the column slice."""
    x = _make_input(*_INPUT_SHAPE, 2)
    lens = _lens(x.shape[0])

    def one(s):
        return torch.tensor([s.shape[0]], device="cuda", dtype=torch.int64)

    if kernel == "dual":
        (row_data, row_scale, col_data, col_scale), offs_pad = _grouped_mxfp8_dual(x, lens, shuffle)
        _check_grouped_rowwise(
            x, row_data, row_scale, offs_pad, lambda s: _grouped_mxfp8_dual(s, one(s), shuffle)[0][:2]
        )
        _check_colwise(x, (col_data, col_scale), lambda s: _grouped_mxfp8_dual(s, lens, shuffle)[0][2:])
    elif kernel == "single_row":
        (data, scale), offs_pad = _grouped_mxfp8_single(x, lens, 1, shuffle)
        _check_grouped_rowwise(
            x, data, scale, offs_pad, lambda s: _grouped_mxfp8_single(s, one(s), 1, shuffle)[0]
        )
    else:
        whole, _ = _grouped_mxfp8_single(x, lens, 0, shuffle)
        _check_colwise(x, whole, lambda s: _grouped_mxfp8_single(s, lens, 0, shuffle)[0])
