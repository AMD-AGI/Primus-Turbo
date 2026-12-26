###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""MXFP6 (E2M3) quantize + pack, in either or both contraction directions.

An MXFP6 GEMM operand is not a strided tensor plus a scale tensor. AITER's A6W6 GEMM reads
an opaque blob in its ``mxfp6_c0c1_256_padk2`` layout: 6-bit codes re-tiled into 256-row by
128-K tiles over two byte planes, with the 32-point Hadamard rotation applied along the
contraction axis, plus a packed E8M0 scale blob. Quantizing therefore produces that pair of
1-D uint8 blobs, and the logical shape travels separately because a blob does not encode it.

Training packs each tensor along two axes because the three GEMMs contract different
dimensions (``out = a @ b.T`` with ``a[M, K]``, ``b[N, K]``)::

    fprop  out    = a @ b.T        contract K  ->  row(a),  row(b)
    dgrad  grad_a = grad_out @ b   contract N  ->  row(g),  col(b)
    wgrad  grad_b = grad_out.T @ a contract M  ->  col(g),  col(a)

The dual packer reads the input once and emits both directions from one staged tile, so the
column direction never materialises ``x.t().contiguous()``. Its arithmetic is that of
AITER's own packer (``aiter.quant_mxfp6_gemm``) with the Hadamard normalised by fp32
``1/sqrt(32)``.

**Per-direction precision.** The allocating packers take a layout per direction: ``"aiter"`` (the blob, the
default) or ``"fp4"``, which packs the direction as MXFP4 (E2M1) instead: codes row-major ``[rows, K/2]`` and
raw E8M0 scales row-major ``[rows, K/32]``, rows padded to 256, the contraction extent a multiple of 256. That
is the operand layout of the A4W4 GEMMs of ``gemm_fp6_impl(layout="fp4")``. So one read of a tensor gives
MXFP6 rows for the forward and MXFP4 columns for a backward GEMM (or MXFP4 both ways, a gradient for an A4W4
dgrad and wgrad). The MXFP4 quantization is AITER's MXFP4 packer's -- the 32-point Hadamard along the
contraction axis normalised *before* the butterfly, the rotated values rounded to bf16, an RCEIL E8M0 scale
(``ceil_pow2(amax / 6)``), round to nearest -- not the MXFP6 one with fewer bits, so both operands of an A4W4
GEMM must come from these packers (or carry the same rotation).
"""

from typing import Tuple

import torch

from primus_turbo.common.mxfp6 import (
    check_mxfp6_support,
    mxfp6_layout_code,
    mxfp6_pack_sizes,
    tag_mxfp6_pack,
)
from primus_turbo.pytorch.core.low_precision import MXFP6_BLOCK_SIZE

__all__ = ["quantize_mxfp6_row", "quantize_mxfp6_col", "quantize_mxfp6_dual"]


def _require_supported(device: torch.device) -> None:
    supported, reason = check_mxfp6_support(device)
    if not supported:
        raise RuntimeError(reason)


def _tag_dual(out, row_layout: str, col_layout: str):
    """Tag the four blobs ``(row_packed, row_scale, col_packed, col_scale, ...)`` of a dual pack with their layouts."""
    tag_mxfp6_pack(row_layout, out[0], out[1])
    tag_mxfp6_pack(col_layout, out[2], out[3])
    return out


def _check_input(x: torch.Tensor) -> None:
    if x.ndim != 2:
        raise ValueError(f"MXFP6 quantization expects a 2D tensor, got {x.ndim}D")
    if x.dtype not in (torch.bfloat16, torch.float16):
        raise TypeError(f"MXFP6 quantization expects a bf16 or fp16 tensor, got {x.dtype}")
    rows, cols = x.shape
    if rows <= 0 or cols <= 0 or rows % MXFP6_BLOCK_SIZE or cols % MXFP6_BLOCK_SIZE:
        raise ValueError(
            f"MXFP6 quantization scales per 1x{MXFP6_BLOCK_SIZE} block along either axis, so both "
            f"dimensions must be positive multiples of {MXFP6_BLOCK_SIZE}, got {tuple(x.shape)}"
        )


def _normalize_axis(axis: int) -> int:
    if axis not in (-2, -1, 0, 1):
        raise ValueError(f"MXFP6 quantization axis must be one of -2, -1, 0, 1, got {axis}")
    return axis % 2


@torch.library.custom_op("primus_turbo::quantize_mxfp6_impl", mutates_args=(), device_types="cuda")
def quantize_mxfp6_impl(
    x: torch.Tensor, axis: int, layout: str = "aiter"
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Pack ``x[R, C]`` contracting ``axis`` (1/-1: C, the row direction; 0/-2: R, the column one).

    Returns ``(packed, scale)`` 1-D uint8 blobs in ``layout``, sized by ``mxfp6_pack_sizes``.
    """
    is_row = _normalize_axis(axis) == 1
    _check_input(x)
    code = mxfp6_layout_code(layout, x.shape[1] if is_row else x.shape[0])
    _require_supported(x.device)
    packed, scale = torch.ops.primus_turbo_cpp_extension.quantize_mxfp6(x.contiguous(), axis, code)
    return packed, scale


@quantize_mxfp6_impl.register_fake
def _quantize_mxfp6_impl_fake(
    x: torch.Tensor, axis: int, layout: str = "aiter"
) -> Tuple[torch.Tensor, torch.Tensor]:
    rows, cols = x.shape
    packed_bytes, scale_bytes = (
        mxfp6_pack_sizes(rows, cols, layout)
        if _normalize_axis(axis) == 1
        else mxfp6_pack_sizes(cols, rows, layout)
    )
    return (
        x.new_empty((packed_bytes,), dtype=torch.uint8),
        x.new_empty((scale_bytes,), dtype=torch.uint8),
    )


@torch.library.custom_op("primus_turbo::quantize_mxfp6_dual_impl", mutates_args=(), device_types="cuda")
def quantize_mxfp6_dual_impl(
    x: torch.Tensor,
    row_layout: str = "aiter",
    col_layout: str = "aiter",
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Pack ``x[M, N]`` in both directions from one read.

    Returns ``(row_packed, row_scale, col_packed, col_scale)``: the row pair contracts N
    (sized ``mxfp6_pack_sizes(M, N, row_layout)``), the column pair contracts M
    (``mxfp6_pack_sizes(N, M, col_layout)``).
    """
    _check_input(x)
    row_code = mxfp6_layout_code(row_layout, x.shape[1])
    col_code = mxfp6_layout_code(col_layout, x.shape[0])
    _require_supported(x.device)
    row_p, row_s, col_p, col_s = torch.ops.primus_turbo_cpp_extension.quantize_mxfp6_dual(
        x.contiguous(), row_code, col_code
    )
    return row_p, row_s, col_p, col_s


@quantize_mxfp6_dual_impl.register_fake
def _quantize_mxfp6_dual_impl_fake(
    x: torch.Tensor,
    row_layout: str = "aiter",
    col_layout: str = "aiter",
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    rows, cols = x.shape
    row_p, row_s = mxfp6_pack_sizes(rows, cols, row_layout)
    col_p, col_s = mxfp6_pack_sizes(cols, rows, col_layout)
    return tuple(x.new_empty((size,), dtype=torch.uint8) for size in (row_p, row_s, col_p, col_s))


def quantize_mxfp6_row(x: torch.Tensor, layout: str = "aiter") -> Tuple[torch.Tensor, torch.Tensor]:
    """Pack ``x[R, C]`` contracting C. Returns ``(packed, scale)``, tagged with ``layout`` (``tag_mxfp6_pack``)."""
    packs = quantize_mxfp6_impl(x, 1, layout)
    tag_mxfp6_pack(layout, *packs)
    return packs


def quantize_mxfp6_col(x: torch.Tensor, layout: str = "aiter") -> Tuple[torch.Tensor, torch.Tensor]:
    """Pack ``x[R, C]`` contracting R: ``quantize_mxfp6_row(x.T)`` without materialising ``x.T``."""
    packs = quantize_mxfp6_impl(x, 0, layout)
    tag_mxfp6_pack(layout, *packs)
    return packs


def quantize_mxfp6_dual(
    x: torch.Tensor, row_layout: str = "aiter", col_layout: str = "aiter"
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Pack ``x`` in both directions at once: ``(row_packed, row_scale, col_packed, col_scale)``,
    each direction in its own layout (``MXFP6_LAYOUTS``), tagged with it (``tag_mxfp6_pack``)."""
    return _tag_dual(quantize_mxfp6_dual_impl(x, row_layout, col_layout), row_layout, col_layout)
