###############################################################################
# Copyright (c) 2025, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

from typing import Optional, Tuple, Union

import torch
from torch._subclasses.fake_tensor import is_fake

from primus_turbo.pytorch.core.low_precision import (
    MXFP4_BLOCK_SIZE,
    MXFP8_BLOCK_SIZE,
    ScalingGranularity,
    ScalingRecipe,
    float4_e2m1fn_x2,
)
from primus_turbo.pytorch.ops.quantization.dispatch import api as dispatch

__all__ = [
    "quantize_fp8",
    "quantize_fp8_with_trans",
    "dequantize_fp8",
    "quantize_fp4",
    "quantize_fp4_with_trans",
    "quantize_fp8_with_fp4_trans",
    "dequantize_fp4",
    "grouped_quantize_fp8",
    "grouped_quantize_fp8_with_trans",
    "grouped_dequantize_fp8",
    "grouped_quantize_fp4",
    "grouped_quantize_fp4_with_trans",
    "grouped_dequantize_fp4",
    "set_sr_seed",
    "sr_step_seed",
]


# ---- the native operators with one kernel ----


def quantize_fp8_tensorwise_pad_impl(
    x: torch.Tensor,
    out_dtype: torch.dtype,
    pad_n: bool = False,
    k_align: int = 128,
    amax_partials: Optional[torch.Tensor] = None,
    scale: Optional[torch.Tensor] = None,
    amax_out: Optional[torch.Tensor] = None,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Per-tensor fp8 cast + last-dim (K) pad to Kp=ceil(K, k_align), pad columns zeroed;
    ``k_align`` is the cpp op's ``padding_align_size`` (128 = K-aligned operand, 1 =
    unpadded copy-free). ``pad_n`` also pads penultimate N -> ceil128(N). Any ndim >= 1.

    ``amax_partials`` skips the pass that re-reads ``x`` for its abs-amax: whoever wrote
    ``x`` reduced it on the way out and left the result here, as non-negative float32
    partials (the cpp op bounds how many). A max is exact and order-independent, so the
    scale -- and the fp8 output -- are unchanged.

    ``scale`` skips the amax pass altogether: the cast multiplies by this one-element
    float32 tensor, and the returned ``scale_inv`` is its reciprocal. It and
    ``amax_partials`` are alternatives.

    ``amax_out`` (needs ``scale``) is a one-element float32 buffer the cast raises to the
    abs-max of ``x`` (before scaling) while it reads ``x`` anyway, so the next delayed scale
    costs no extra pass. It is a running max: the buffer is never lowered, so one buffer shared
    by several casts holds their maximum, and its owner resets it to +0 (e.g.
    ``amax_out.zero_()``). Not to ``-inf`` or any other value with the sign bit set: the max
    compares float bit patterns as unsigned, so such a buffer is never raised and the amax
    silently stays negative. A NaN or Inf in ``x`` lands in it as NaN or Inf (it is not
    dropped). The cast's output is unchanged."""
    x = x.contiguous()
    pad_n_align = 128 if pad_n else 1
    args = (x, out_dtype, scale, k_align, pad_n_align, amax_partials)
    if amax_out is not None:
        # Passed only when given: every argument adds host time to this launch-bound call.
        args += (amax_out,)
    x_fp8, scale_inv = torch.ops.primus_turbo_cpp_extension.quantize_fp8_tensorwise(*args)
    return x_fp8, scale_inv


def quantize_fp8_rowwise_impl(
    x: torch.Tensor, out_dtype: torch.dtype, axis: int
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Quantize FP8 Row-Wise
    """
    assert x.is_contiguous(), "The x tensor must be contiguous."
    x_fp8, scale_inv = torch.ops.primus_turbo_cpp_extension.quantize_fp8_rowwise(x, out_dtype, axis, None)

    return x_fp8, scale_inv


def dequantize_fp8_tensorwise_impl(x: torch.Tensor, out_dtype: torch.dtype, scale_inv: torch.Tensor):
    """
    DeQuantize FP8 Tensor-Wise
    """
    return torch.ops.primus_turbo_cpp_extension.dequantize_fp8_tensorwise(x, scale_inv, out_dtype)


def dequantize_fp8_rowwise_impl(x: torch.Tensor, out_dtype: torch.dtype, axis: int, scale_inv: torch.Tensor):
    """
    DeQuantize FP8 Row-Wise
    """
    assert x.is_contiguous(), "The x tensor must be contiguous."
    assert scale_inv.is_contiguous(), "The scale_inv tensor must be contiguous."

    return torch.ops.primus_turbo_cpp_extension.dequantize_fp8_rowwise(x, scale_inv, axis, out_dtype)


def dequantize_mxfp8_impl(
    x: torch.Tensor,
    out_dtype: torch.dtype,
    axis: int,
    block_size: int,
    scale_inv: torch.Tensor,
    scaling_recipe: Optional[ScalingRecipe] = None,
) -> torch.Tensor:
    x, scale_inv = dispatch.unshuffle_mxfp8(x, scale_inv, scaling_recipe)
    assert x.is_contiguous(), "The x tensor must be contiguous."
    assert x.dim() in (2, 3), "The x must be a 2D or 3D tensor."
    assert scale_inv.dim() == x.dim(), "The scale_inv rank must match x."
    assert scale_inv.is_contiguous(), "The scale_inv tensor must be contiguous."
    if x.dim() == 2:
        assert axis in (0, 1), "The axis must be 0 or 1 for 2D input."
    else:
        assert axis in (1, 2), "The axis must be 1 or 2 for 3D input."
    SUPPORTED_OUT_DTYPES = [torch.float16, torch.bfloat16, torch.float32]
    assert out_dtype in SUPPORTED_OUT_DTYPES, (
        f"The out dtype must be one of {SUPPORTED_OUT_DTYPES} but got {out_dtype}."
    )

    row_length = x.size(-1)
    assert row_length % block_size == 0, (
        "The last dimension of the x tensor must be divisible by the block size."
    )

    return torch.ops.primus_turbo_cpp_extension.dequantize_mxfp8(x, scale_inv, axis, block_size, out_dtype)


def grouped_dequantize_mxfp8_impl(
    x: torch.Tensor,
    out_dtype: torch.dtype,
    axis: int,
    block_size: int,
    scale_inv: torch.Tensor,
    group_offs: torch.Tensor,
    group_offs_padded: torch.Tensor,
    total_M: Optional[int] = None,
    scaling_recipe: Optional[ScalingRecipe] = None,
) -> torch.Tensor:
    x, scale_inv = dispatch.unshuffle_mxfp8(x, scale_inv, scaling_recipe)
    assert x.is_contiguous(), "The x tensor must be contiguous."
    assert x.dim() == 2, "The x must be 2D tensor."
    assert scale_inv.dim() == 2, "The scale_inv must be 2D tensor."
    assert scale_inv.is_contiguous(), "The scale_inv tensor must be contiguous."
    assert axis in (0, 1), "The axis must be 0 or 1."
    SUPPORTED_OUT_DTYPES = [torch.float16, torch.bfloat16, torch.float32]
    assert out_dtype in SUPPORTED_OUT_DTYPES, (
        f"The out dtype must be one of {SUPPORTED_OUT_DTYPES} but got {out_dtype}."
    )

    _, row_length = x.size()
    assert row_length % block_size == 0, (
        "The last dimension of the x tensor must be divisible by the block size."
    )

    return torch.ops.primus_turbo_cpp_extension.grouped_dequantize_mxfp8(
        x, scale_inv, group_offs, group_offs_padded, axis, block_size, out_dtype, total_M
    )


def dequantize_mxfp4_impl(
    x: torch.Tensor,
    out_dtype: torch.dtype,
    axis: int,
    block_size: int,
    scale_inv: torch.Tensor,
) -> torch.Tensor:
    # The kernel takes no row pitch; the FlyDSL MXFP4 quant's row-wise data has one.
    x = x.contiguous()
    assert x.dim() in (2, 3), "The x must be a 2D or 3D tensor."
    assert scale_inv.dim() == x.dim(), "The scale_inv rank must match x."
    assert scale_inv.is_contiguous(), "The scale_inv tensor must be contiguous."
    assert x.dtype == torch.float4_e2m1fn_x2, f"The x dtype must be torch.float4_e2m1fn_x2 but got {x.dtype}."
    SUPPORTED_OUT_DTYPES = [torch.float16, torch.bfloat16, torch.float32]
    assert out_dtype in SUPPORTED_OUT_DTYPES, (
        f"The out dtype must be one of {SUPPORTED_OUT_DTYPES} but got {out_dtype}."
    )

    if x.dim() == 2:
        assert axis in (0, 1), "The axis must be 0 or 1 for 2D input."
        # NOTE: x is packed in the last dimension (2 fp4 per byte).
        row_length = x.size(1) * 2
    else:
        assert axis in (1, 2), "The axis must be 1 or 2 for 3D input."
        row_length = x.size(2) * 2
    assert row_length % block_size == 0, (
        "The last dimension of the x tensor must be divisible by the block size."
    )

    return torch.ops.primus_turbo_cpp_extension.dequantize_mxfp4(x, scale_inv, axis, block_size, out_dtype)


# ---- the operators torch.compile traces as one node ----

# These kernels are launched from Python, which torch.compile cannot trace: the launch is a registered operator, traced
# by the shapes its fake function returns.


def _ceil_div(a, b):
    return (a + b - 1) // b


@torch.library.custom_op("primus_turbo::quant_fp8_blockwise_impl", mutates_args=())
def quant_fp8_blockwise_impl(
    x: torch.Tensor,
    dtype: torch.dtype,
    axis: int,
    block_size: int = 128,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """``(x_fp8, scales)`` of a contiguous 2D tensor, an fp32 scale per block of ``block_size`` along ``axis``."""
    return dispatch.quant_fp8_blockwise(x, dtype, axis, block_size)


@quant_fp8_blockwise_impl.register_fake
def quant_fp8_blockwise_impl_meta(
    x: torch.Tensor,
    dtype: torch.dtype,
    axis: int,
    block_size: int = 128,
) -> Tuple[torch.Tensor, torch.Tensor]:
    assert x.dim() == 2, "Input must be 2D"
    assert axis in (-2, -1, 0, 1), f"axis must be 0 or 1 (or -1, -2), got {axis}"
    axis = axis % 2

    M, N = x.shape
    x_fp8 = torch.empty((M, N), dtype=dtype, device=x.device)
    scales_shape = (M, _ceil_div(N, block_size)) if axis == 1 else (_ceil_div(M, block_size), N)
    x_scales = torch.empty(scales_shape, dtype=torch.float32, device=x.device)
    return x_fp8, x_scales


@torch.library.custom_op("primus_turbo::dequant_fp8_blockwise_impl", mutates_args=())
def dequant_fp8_blockwise_impl(
    x_fp8: torch.Tensor,
    scale_inv: torch.Tensor,
    out_dtype: torch.dtype,
    axis: int,
    block_size: int = 128,
) -> torch.Tensor:
    """Dequantize a 2D 1D-block (row/col) blockwise-quantized tensor."""
    return dispatch.dequant_fp8_blockwise(x_fp8, scale_inv, out_dtype, axis, block_size)


@dequant_fp8_blockwise_impl.register_fake
def dequant_fp8_blockwise_impl_meta(
    x_fp8: torch.Tensor,
    scale_inv: torch.Tensor,
    out_dtype: torch.dtype,
    axis: int,
    block_size: int = 128,
) -> torch.Tensor:
    assert x_fp8.dim() == 2, "Input must be 2D"
    M, N = x_fp8.shape
    return torch.empty((M, N), dtype=out_dtype, device=x_fp8.device)


@torch.library.custom_op("primus_turbo::dequant_fp8_blockwise_for_weight_impl", mutates_args=())
def dequant_fp8_blockwise_for_weight_impl(
    w_fp8: torch.Tensor,
    scale_inv: torch.Tensor,
    out_dtype: torch.dtype,
    block_size: int = 128,
) -> torch.Tensor:
    """Dequantize a 2D/3D 2D-block (``[..., cdiv(M,BS), cdiv(N,BS)]`` scale) weight.

    Inverse of :func:`quant_fp8_blockwise_for_weight_impl`.
    """
    return dispatch.dequant_fp8_blockwise_for_weight(w_fp8, scale_inv, out_dtype, block_size)


@dequant_fp8_blockwise_for_weight_impl.register_fake
def dequant_fp8_blockwise_for_weight_impl_meta(
    w_fp8: torch.Tensor,
    scale_inv: torch.Tensor,
    out_dtype: torch.dtype,
    block_size: int = 128,
) -> torch.Tensor:
    assert w_fp8.dim() in (2, 3)
    return torch.empty(w_fp8.shape, dtype=out_dtype, device=w_fp8.device)


@torch.library.custom_op("primus_turbo::quant_fp8_blockwise_dual_impl", mutates_args=())
def quant_fp8_blockwise_dual_impl(
    x: torch.Tensor,
    dtype: torch.dtype,
    block_size: int = 128,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Quantize a 2D tensor in both blockwise row and column modes in one pass.

    NOTE: This op is registered as ``torch.library.custom_op`` (opaque to
    inductor) instead of ``triton_op`` + ``wrap_triton``. On the AMD MI300
    (gfx942) + Triton 3.7 combination, the analysis pass
    ``identify_mutated_tensors`` raises ``IndexError('Function argument index
    out of range')`` while generating TTIR. PyTorch then falls back to the
    conservative "all inputs mutated" path, but in this PyTorch build that
    fallback only checks ``isinstance(value, Tensor)`` and misses ``TensorBox``
    values seen during inductor lowering, so the kernel call is silently
    eliminated by DCE and the returned ``torch.empty`` buffers leak as the
    "outputs". The opaque ``custom_op`` registration sidesteps the
    ``identify_mutated_tensors`` path entirely and matches the pattern already
    used by ``quant_fp8_blockwise_impl`` and
    ``quant_fp8_blockwise_for_weight_impl``.
    """
    return dispatch.quant_fp8_blockwise_dual(x, dtype, block_size)


@quant_fp8_blockwise_dual_impl.register_fake
def quant_fp8_blockwise_dual_impl_meta(
    x: torch.Tensor,
    dtype: torch.dtype,
    block_size: int = 128,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    assert x.dim() == 2, "Input must be 2D"
    M, N = x.shape
    row_scales_shape = (M, _ceil_div(N, block_size))
    col_scales_shape = (_ceil_div(M, block_size), N)
    x_fp8_row = torch.empty((M, N), dtype=dtype, device=x.device)
    x_scales_row = torch.empty(row_scales_shape, dtype=torch.float32, device=x.device)
    x_fp8_col = torch.empty((M, N), dtype=dtype, device=x.device)
    x_scales_col = torch.empty(col_scales_shape, dtype=torch.float32, device=x.device)
    return x_fp8_row, x_scales_row, x_fp8_col, x_scales_col


@torch.library.custom_op("primus_turbo::quant_fp8_blockwise_for_weight_impl", mutates_args=())
def quant_fp8_blockwise_for_weight_impl(
    w: torch.Tensor,
    dtype: torch.dtype,
    block_size: int = 128,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """``(w_fp8, scales)`` of a 2D or 3D weight, an fp32 scale per ``block_size`` x ``block_size`` tile."""
    return dispatch.quant_fp8_blockwise_for_weight(w, dtype, block_size)


@quant_fp8_blockwise_for_weight_impl.register_fake
def quant_fp8_blockwise_for_weight_impl_meta(
    w: torch.Tensor,
    dtype: torch.dtype,
    block_size: int = 128,
) -> Tuple[torch.Tensor, torch.Tensor]:
    assert w.dim() in (2, 3)
    ori_dims = w.dim()
    if ori_dims == 2:
        B, M, N = 1, *w.shape
        w = w.unsqueeze(0)
    else:
        B, M, N = w.shape
    w_fp8 = torch.empty((B, M, N), dtype=dtype, device=w.device)
    w_scales = torch.empty(
        (B, _ceil_div(M, block_size), _ceil_div(N, block_size)),
        dtype=torch.float32,
        device=w.device,
    )
    if ori_dims == 2:
        w_fp8 = w_fp8.squeeze(0)
        w_scales = w_scales.squeeze(0)
    return w_fp8, w_scales


@torch.library.custom_op(
    "primus_turbo::quantize_mxfp8_dual_flydsl_impl", mutates_args=(), device_types="cuda"
)
def quantize_mxfp8_dual_flydsl_impl(
    x: torch.Tensor,
    out_dtype: torch.dtype,
    row_use_2d_block: bool,
    col_use_2d_block: bool,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """The FlyDSL dual-cast MXFP8 quantize of a 2D [M, K] or 3D [B, M, K] bf16 / fp16 input, as a registered op, so
    torch.compile traces through the FlyDSL launch. ``quantize_mxfp8_impl`` calls it under compile only; eager calls
    launch the kernel directly, without the op dispatch.

    Returns (row fp8 [.., M, Kp], row E8M0 scale [.., M, Kp // 32], col fp8 [.., K, Mp], col E8M0 scale
    [.., K, Mp // 32]) with Kp = ceil(K / 128) * 128 and Mp = ceil(M / 128) * 128, the layout of the HIP
    ``quantize_mxfp8_dual``. Only the recipes ``quantize_mxfp8_impl`` sends to FlyDSL reach it (no shuffled
    scales or outputs), so ``use_2d_block`` of the row and column recipes is the only recipe field it takes, as
    bools: Inductor does not lower an opaque ``ScalingRecipe`` argument of a custom op.
    """
    dispatch.check_flydsl_mxfp8_dual(x, out_dtype)
    return dispatch.flydsl_mxfp8_dual(x, out_dtype, row_use_2d_block, col_use_2d_block)


@quantize_mxfp8_dual_flydsl_impl.register_fake
def _quantize_mxfp8_dual_flydsl_fake(x, out_dtype, row_use_2d_block, col_use_2d_block):
    dispatch.check_flydsl_mxfp8_dual(x, out_dtype)
    *lead, m, k = x.shape
    mp, kp = (m + 127) // 128 * 128, (k + 127) // 128 * 128
    e8m0 = torch.float8_e8m0fnu
    return (
        x.new_empty((*lead, m, kp), dtype=out_dtype),
        x.new_empty((*lead, m, kp // MXFP8_BLOCK_SIZE), dtype=e8m0),
        x.new_empty((*lead, k, mp), dtype=out_dtype),
        x.new_empty((*lead, k, mp // MXFP8_BLOCK_SIZE), dtype=e8m0),
    )


@torch.library.custom_op(
    "primus_turbo::quantize_mxfp4_dual_flydsl_impl", mutates_args=(), device_types="cuda"
)
def quantize_mxfp4_dual_flydsl_impl(
    x: torch.Tensor,
    out_dtype: torch.dtype,
    row_use_rht: bool,
    col_use_rht: bool,
    row_use_2d_block: bool,
    col_use_2d_block: bool,
    scale_rounding_mode: int,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """The FlyDSL dual-cast MXFP4 quantize of a 2D [R, C] bf16 input, as a registered op, so torch.compile traces
    through the FlyDSL launch. ``quantize_mxfp4_impl`` calls it under compile only; eager calls launch the kernel
    directly.

    Returns (row fp4 [R, DP / 2], row E8M0 scale [R, CP / 32], col fp4 [C, RP / 2], col E8M0 scale [C, RP / 32]) with
    the extents of ``dispatch.mxfp4_dual_extents``. The row output is the whole row-pitched buffer: the caller takes
    its first CP / 2 columns, the view the eager path returns. The recipe fields the FlyDSL dual reads come as plain arguments
    (Inductor does not lower an opaque ``ScalingRecipe`` argument of a custom op); stochastic rounding is not taken
    (its seed is host state drawn per call) and shuffled recipes keep the HIP path.
    """
    dispatch.check_flydsl_mxfp4_dual(x, out_dtype)
    R, C = x.shape
    CP, RP, DP = dispatch.mxfp4_dual_extents(R, C)
    row, row_scale, col, col_scale = dispatch.flydsl_mxfp4_dual(
        x,
        out_dtype,
        row_use_rht,
        col_use_rht,
        row_use_2d_block,
        col_use_2d_block,
        scale_rounding_mode,
    )
    # The fake describes these extents; a kernel variant with another layout must fail here, not trace wrong.
    if (
        row.shape != (R, CP // 2)
        or row.stride() != (DP // 2, 1)
        or row.storage_offset() != 0
        or row_scale.shape != (R, CP // 32)
        or col.shape != (C, RP // 2)
        or col_scale.shape != (C, RP // 32)
    ):
        raise RuntimeError(
            "quantize_mxfp4_dual_flydsl_impl: the FlyDSL dual returned an unexpected layout "
            f"{[tuple(t.shape) for t in (row, row_scale, col, col_scale)]}, row stride {row.stride()}"
        )
    return row.as_strided((R, DP // 2), (DP // 2, 1)), row_scale, col, col_scale


@quantize_mxfp4_dual_flydsl_impl.register_fake
def _quantize_mxfp4_dual_flydsl_fake(
    x, out_dtype, row_use_rht, col_use_rht, row_use_2d_block, col_use_2d_block, scale_rounding_mode
):
    dispatch.check_flydsl_mxfp4_dual(x, out_dtype)
    R, C = x.shape
    CP, RP, DP = dispatch.mxfp4_dual_extents(R, C)
    e8m0 = torch.float8_e8m0fnu
    return (
        x.new_empty((R, DP // 2), dtype=out_dtype),
        x.new_empty((R, CP // 32), dtype=e8m0),
        x.new_empty((C, RP // 2), dtype=out_dtype),
        x.new_empty((C, RP // 32), dtype=e8m0),
    )


def _traced_mxfp4_dual(x, out_dtype, row_rht, col_rht, row_2d, col_2d, scale_rounding_mode):
    """``quantize_mxfp4_dual_flydsl_impl`` with the row output the eager launch returns: the op's whole pitched buffer,
    sliced."""
    row_full, row_scale, col, col_scale = quantize_mxfp4_dual_flydsl_impl(
        x, out_dtype, row_rht, col_rht, row_2d, col_2d, scale_rounding_mode
    )
    CP = dispatch.mxfp4_dual_extents(x.shape[0], x.shape[1])[0]
    return row_full[:, : CP // 2], row_scale, col, col_scale


@torch.library.custom_op("primus_turbo::quantize_mxfp8_mxfp4_dual_impl", mutates_args=(), device_types="cuda")
def quantize_mxfp8_mxfp4_dual_impl(
    x: torch.Tensor,
    out_dtype: torch.dtype,
    row_2d: bool,
    row_shuffle_scale: bool,
    row_shuffle_out: bool,
    col_2d: bool,
    col_rht: bool,
    col_sr: bool,
    col_shuffle_scale: bool,
    col_shuffle_out: bool,
    scale_rounding_mode: int,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """The custom-op form of ``dispatch.quantize_mxfp8_mxfp4_dual`` (for ``torch.compile`` and fake tracing)."""
    return dispatch.quantize_mxfp8_mxfp4_dual(
        x,
        out_dtype,
        row_2d,
        row_shuffle_scale,
        row_shuffle_out,
        col_2d,
        col_rht,
        col_sr,
        col_shuffle_scale,
        col_shuffle_out,
        scale_rounding_mode,
    )


@quantize_mxfp8_mxfp4_dual_impl.register_fake
def _quantize_mxfp8_mxfp4_dual_impl_fake(
    x: torch.Tensor,
    out_dtype: torch.dtype,
    row_2d: bool,
    row_shuffle_scale: bool,
    row_shuffle_out: bool,
    col_2d: bool,
    col_rht: bool,
    col_sr: bool,
    col_shuffle_scale: bool,
    col_shuffle_out: bool,
    scale_rounding_mode: int,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    dispatch.check_mxfp8_mxfp4_dual_args(x, out_dtype, scale_rounding_mode)
    rows, cols = x.shape
    q8, s8, q4, s4 = dispatch.mxfp8_mxfp4_dual_shapes(rows, cols, row_shuffle_scale, col_shuffle_scale)
    return (
        x.new_empty(q8, dtype=out_dtype),
        x.new_empty(s8, dtype=torch.float8_e8m0fnu),
        x.new_empty(q4, dtype=torch.float4_e2m1fn_x2),
        x.new_empty(s4, dtype=torch.float8_e8m0fnu),
    )


# ---- MXFP8 and MXFP4: the operator chooses the kernel; under torch.compile a FlyDSL launch goes through its op ----


def quantize_mxfp8_impl(
    x: torch.Tensor,
    out_dtype: torch.dtype,
    axis: Optional[int],
    block_size: int,
    with_trans: bool = False,
    scaling_recipe: Optional[ScalingRecipe] = None,
    scaling_recipe_for_trans: Optional[ScalingRecipe] = None,
) -> Union[Tuple[torch.Tensor, torch.Tensor], Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]]:
    assert block_size == MXFP8_BLOCK_SIZE, f"The block size must be {MXFP8_BLOCK_SIZE} for MXFP8 quantization"
    flydsl_dual = quantize_mxfp8_dual_flydsl_impl if torch.compiler.is_compiling() else None
    return dispatch.quantize_mxfp8(
        x, out_dtype, axis, with_trans, scaling_recipe, scaling_recipe_for_trans, flydsl_dual
    )


def quantize_mxfp4_impl(
    x: torch.Tensor,
    out_dtype: torch.dtype,
    axis: Optional[int],
    block_size: int,
    with_trans: bool = False,
    scaling_recipe: Optional[ScalingRecipe] = None,
    scaling_recipe_for_trans: Optional[ScalingRecipe] = None,
    scale_rounding_mode: int = 0,
) -> Union[Tuple[torch.Tensor, torch.Tensor], Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]]:
    assert block_size == MXFP4_BLOCK_SIZE, f"The block size must be {MXFP4_BLOCK_SIZE} for MXFP4 quantization"
    flydsl_dual = _traced_mxfp4_dual if torch.compiler.is_compiling() else None
    return dispatch.quantize_mxfp4(
        x,
        out_dtype,
        axis,
        with_trans,
        scaling_recipe,
        scaling_recipe_for_trans,
        scale_rounding_mode,
        flydsl_dual,
    )


# ---- the public functions ----


def quantize_fp8(
    x: torch.Tensor,
    out_dtype: torch.dtype,
    granularity: ScalingGranularity,
    *,
    block_size: Optional[int] = None,
    axis: Optional[int] = None,
    scaling_recipe: Optional[ScalingRecipe] = None,
    pad_align_last: int = 0,
    pad_align_penultimate: int = 0,
    scale: Optional[torch.Tensor] = None,
    amax_out: Optional[torch.Tensor] = None,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    FP8 Quantize

    NOTE:
        For ROWWISE quantization:
            1. The axis must be specified.

        For MXFP8 quantization:
            1. The x must be 2D tensor.
            2. The axis means direction of quantization. The 0 means along column direction and 1 means along row direction.
            3. The block size must be 32.

        ``pad_align_last`` / ``pad_align_penultimate`` are opt-in (default 0, off), TENSORWISE
        fp8 only: when >0 the cast zero-pads the last (K) / penultimate (weight N) dim to a
        multiple of 128. The scale is computed pre-pad, so it stays pad-invariant.

        ``scale`` (TENSORWISE only, default None): a one-element float32 tensor on ``x``'s
        device to cast with, instead of measuring ``x``'s amax; the returned ``scale_inv`` is
        its reciprocal. For callers that keep scales across steps (delayed scaling).

        ``amax_out`` (TENSORWISE with ``scale`` only, default None): a one-element float32 tensor
        on ``x``'s device that the cast raises to the abs-max of ``x`` (before scaling), in the
        same read, so a delayed-scaling caller gets its next amax without another pass. It is a
        running max, never lowered, so several casts may share one buffer; whoever owns it resets
        it to +0 (e.g. ``amax_out.zero_()``). Do not initialise it to ``-inf`` or any other value
        with the sign bit set: the max compares float bit patterns as unsigned, so such a buffer
        is never raised and the amax silently stays negative. A NaN or Inf in ``x`` shows up in
        it. The FP8 output is bit-identical with or without it.
    """
    if scale is not None:
        if granularity != ScalingGranularity.TENSORWISE:
            raise ValueError(f"scale is only supported for TENSORWISE quantization, got {granularity}")
        if scale.numel() != 1 or scale.dtype != torch.float32 or scale.device != x.device:
            raise ValueError(
                "scale must be a one-element float32 tensor on the input's device, got "
                f"shape={tuple(scale.shape)}, dtype={scale.dtype}, device={scale.device}"
            )
    if amax_out is not None:
        if granularity != ScalingGranularity.TENSORWISE or scale is None:
            raise ValueError("amax_out is only supported for TENSORWISE quantization with a given scale")
        if amax_out.numel() != 1 or amax_out.dtype != torch.float32 or amax_out.device != x.device:
            raise ValueError(
                "amax_out must be a one-element float32 tensor on the input's device, got "
                f"shape={tuple(amax_out.shape)}, dtype={amax_out.dtype}, device={amax_out.device}"
            )
    if granularity == ScalingGranularity.TENSORWISE:
        # (k_align=1, pad_n=False) matches the legacy cast byte-for-byte; only padded callers widen K/N.
        return quantize_fp8_tensorwise_pad_impl(
            x,
            out_dtype,
            pad_n=(pad_align_penultimate > 0),
            k_align=(pad_align_last or 1),
            scale=scale,
            amax_out=amax_out,
        )

    elif granularity == ScalingGranularity.ROWWISE:
        return quantize_fp8_rowwise_impl(x, out_dtype, axis)
    elif granularity == ScalingGranularity.BLOCKWISE:
        assert block_size is not None, "block_size must be specified for BLOCKWISE quantization"
        if scaling_recipe is not None and scaling_recipe.use_2d_block:
            # 2D block (for weight): ignores axis; scales along both dims.
            return quant_fp8_blockwise_for_weight_impl(x, out_dtype, block_size=block_size)
        assert axis is not None, "axis must be specified for 1D BLOCKWISE quantization"

        return quant_fp8_blockwise_impl(x, out_dtype, axis=axis, block_size=block_size)
    elif granularity == ScalingGranularity.MX_BLOCKWISE:
        assert block_size == MXFP8_BLOCK_SIZE, (
            f"The block size must be {MXFP8_BLOCK_SIZE} for MXFP8 quantization"
        )

        return quantize_mxfp8_impl(
            x,
            out_dtype,
            axis,
            block_size,
            False,
            scaling_recipe,
        )
    else:
        raise NotImplementedError(f"Unknown granularity {granularity}")


def quantize_fp8_with_trans(
    x: torch.Tensor,
    out_dtype: torch.dtype,
    granularity: ScalingGranularity,
    *,
    block_size: Optional[int] = None,
    scaling_recipe: Optional[ScalingRecipe] = None,
    scaling_recipe_for_trans: Optional[ScalingRecipe] = None,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    FP8 Quantize with trans

    NOTE:
        For MXFP8 quantization:
            1. The x may be a 2D ``[M, N]`` tensor or a 3D ``[G, M, N]`` batched
               (per-group) tensor. The MX grouped GEMM weight path calls this with
               3D ``(G, N, K)`` weights.
            2. Both row-wise and col-wise outputs are produced in one pass; no
               ``axis`` argument is taken (it is implied by the dual direction).
            3. The block size must be 32.
            4. The return value is x_rowwise, x_scale_inv_rowwise, x_colwise and x_scale_inv_colwise.
            5. gfx1250: the shuffle flags of ``scaling_recipe`` (row copy) and ``scaling_recipe_for_trans``
               (column copy) ask for its MX GEMM layout (``pytorch/ops/quantization/dispatch/api.py``);
               ``dequantize_fp8`` with the same recipe undoes it.
    """
    if granularity == ScalingGranularity.MX_BLOCKWISE:
        assert block_size == MXFP8_BLOCK_SIZE, (
            f"The block size must be {MXFP8_BLOCK_SIZE} for MXFP8 quantization"
        )
        return quantize_mxfp8_impl(
            x,
            out_dtype,
            None,
            block_size,
            True,
            scaling_recipe,
            scaling_recipe_for_trans,
        )
    elif granularity == ScalingGranularity.BLOCKWISE:
        return quant_fp8_blockwise_dual_impl(x, out_dtype, block_size=block_size)
    else:
        raise NotImplementedError(f"Unknown granularity {granularity}")


def grouped_quantize_fp8(
    x: torch.Tensor,
    out_dtype: torch.dtype,
    granularity: ScalingGranularity,
    group_lens: torch.Tensor,
    group_offs: torch.Tensor,
    *,
    block_size: Optional[int] = None,
    axis: Optional[int] = None,
    scaling_recipe: Optional[ScalingRecipe] = None,
) -> Tuple[
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
]:
    """
    FP8 Grouped Quantize with trans
    """
    if granularity == ScalingGranularity.MX_BLOCKWISE:
        assert block_size == MXFP8_BLOCK_SIZE, (
            f"The block size must be {MXFP8_BLOCK_SIZE} for MXFP8 quantization"
        )

        return dispatch.grouped_quantize_mxfp8(
            x,
            out_dtype,
            axis,
            group_lens,
            group_offs,
            False,
            scaling_recipe,
        )
    else:
        raise NotImplementedError(f"Unknown granularity {granularity}")


def grouped_quantize_fp8_with_trans(
    x: torch.Tensor,
    out_dtype: torch.dtype,
    granularity: ScalingGranularity,
    group_lens: torch.Tensor,
    group_offs: torch.Tensor,
    *,
    block_size: Optional[int] = None,
    scaling_recipe: Optional[ScalingRecipe] = None,
    scaling_recipe_for_trans: Optional[ScalingRecipe] = None,
) -> Tuple[
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
]:
    """
    FP8 Grouped Quantize with trans

    Returns (q_row, s_row, q_col, s_col, lens_row, offs_row, lens_col, offs_col): rows padded
    to 32 per group, columns to 128; gfx1250's layout as in :func:`quantize_fp8_with_trans`.
    """
    if granularity == ScalingGranularity.MX_BLOCKWISE:
        assert block_size == MXFP8_BLOCK_SIZE, (
            f"The block size must be {MXFP8_BLOCK_SIZE} for MXFP8 quantization"
        )

        return dispatch.grouped_quantize_mxfp8(
            x,
            out_dtype,
            None,
            group_lens,
            group_offs,
            True,
            scaling_recipe,
            scaling_recipe_for_trans,
        )
    else:
        raise NotImplementedError(f"Unknown granularity {granularity}")


def dequantize_fp8(
    x: torch.Tensor,
    out_dtype: torch.dtype,
    granularity: ScalingGranularity,
    *,
    block_size: Optional[int] = None,
    axis: Optional[int] = None,
    scale_inv: torch.Tensor,
    scaling_recipe: Optional[ScalingRecipe] = None,
):
    """
    FP8 DeQuantize

    NOTE:
        For ROWWISE quantization:
            1. The axis must be specified.

        For MXFP8 quantization:
            1. The x must be 2D tensor.
            2. The axis means direction of de-quantization. The 0 means along column direction and 1 means along row direction.
            3. The block size must be 32.
            4. ``scaling_recipe``: the one ``x`` was quantized with (gfx1250's MX GEMM layout is undone first).
    """
    if granularity == ScalingGranularity.TENSORWISE:
        return dequantize_fp8_tensorwise_impl(x, out_dtype, scale_inv)
    elif granularity == ScalingGranularity.ROWWISE:
        if axis is None:
            raise ValueError("axis must be specified for rowwise FP8 de-quantization")

        return dequantize_fp8_rowwise_impl(x, out_dtype, axis, scale_inv)
    elif granularity == ScalingGranularity.BLOCKWISE:
        assert block_size is not None, "block_size must be specified for BLOCKWISE de-quantization"
        # 2D-block (weight) scales along both dims; 1D-block (activation) scales
        # along a single ``axis`` (row: -1/1, col: -2/0).
        if scaling_recipe is not None and scaling_recipe.use_2d_block:
            return dequant_fp8_blockwise_for_weight_impl(x, scale_inv, out_dtype, block_size)
        assert axis is not None, "axis must be specified for 1D BLOCKWISE de-quantization"
        return dequant_fp8_blockwise_impl(x, scale_inv, out_dtype, axis, block_size)
    elif granularity == ScalingGranularity.MX_BLOCKWISE:
        assert block_size == MXFP8_BLOCK_SIZE, (
            f"The block size must be {MXFP8_BLOCK_SIZE} for MXFP8 quantization"
        )

        return dequantize_mxfp8_impl(x, out_dtype, axis, block_size, scale_inv, scaling_recipe)
    else:
        raise NotImplementedError(f"Unknown granularity {granularity}")


def grouped_dequantize_fp8(
    x: torch.Tensor,
    out_dtype: torch.dtype,
    granularity: ScalingGranularity,
    group_offs: torch.Tensor,
    group_offs_padded: torch.Tensor,
    *,
    block_size: Optional[int] = None,
    axis: Optional[int] = None,
    scale_inv: torch.Tensor,
    scaling_recipe: Optional[ScalingRecipe] = None,
    total_M: Optional[int] = None,
) -> torch.Tensor:
    """
    FP8 Grouped DeQuantize
    """
    if granularity == ScalingGranularity.MX_BLOCKWISE:
        assert block_size == MXFP8_BLOCK_SIZE, (
            f"The block size must be {MXFP8_BLOCK_SIZE} for MXFP8 quantization"
        )
        return grouped_dequantize_mxfp8_impl(
            x, out_dtype, axis, block_size, scale_inv, group_offs, group_offs_padded, total_M, scaling_recipe
        )
    else:
        raise NotImplementedError(f"Unknown granularity {granularity}")


def quantize_fp4(
    x: torch.Tensor,
    out_dtype: torch.dtype,
    granularity: ScalingGranularity,
    *,
    block_size: Optional[int] = None,
    axis: Optional[int] = None,
    scaling_recipe: Optional[ScalingRecipe] = None,
    scale_rounding_mode: int = 0,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    FP4 Quantize (single direction).

    NOTE:
        For MXFP4 quantization:
            1. The x may be a 2D ``[M, N]`` tensor or a 3D ``[G, M, N]`` batched
               (per-group) tensor (e.g. the MX grouped GEMM weight ``[G, N, K]``).
               3D inputs are quantized per-group by the single-direction kernel,
               which walks each group along ``blockIdx.z``.
            2. The axis means direction of quantization. For 2D, ``axis == 1`` is
               row-wise and ``axis == 0`` is col-wise (transpose). For 3D, the last
               dim (``axis == 2``) is row-wise and ``axis == 1`` is col-wise.
            3. The block size must be 32.
    """
    if granularity == ScalingGranularity.MX_BLOCKWISE:
        assert block_size == MXFP4_BLOCK_SIZE, (
            f"The block size must be {MXFP4_BLOCK_SIZE} for MXFP4 quantization"
        )
        assert axis is not None, "axis must be specified for MXFP4 quantization"

        return quantize_mxfp4_impl(
            x,
            out_dtype,
            axis,
            block_size,
            with_trans=False,
            scaling_recipe=scaling_recipe,
            scale_rounding_mode=scale_rounding_mode,
        )
    else:
        raise NotImplementedError(f"Unknown granularity {granularity}")


def grouped_quantize_fp4(
    x: torch.Tensor,
    out_dtype: torch.dtype,
    granularity: ScalingGranularity,
    group_lens: torch.Tensor,
    group_offs: torch.Tensor,
    *,
    block_size: Optional[int] = None,
    axis: Optional[int] = None,
    scaling_recipe: Optional[ScalingRecipe] = None,
    scale_rounding_mode: int = 0,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """FP4 Grouped Quantize (single direction).

    ``x`` is a 2D packed-M grouped activation ``[total_m, N]`` (groups along M via
    ``group_lens`` / ``group_offs``). The FP4 grouped path only exposes the fused
    dual quantizer, so we run it once and keep the requested direction:

      * row-wise (``axis`` == last dim): tight-M layout (row i == input row i);
        the returned padded group_lens/offs equal the (tight) originals.
      * col-wise (``axis`` == 0): the same per-group padded M layout the fused dual
        quantizer emits (the variable-K wgrad operand); the returned padded
        group_lens/offs are the col-wise padded offsets from the kernel.

    Returns ``(data, scale_inv, group_lens_padded, group_offs_padded)`` to mirror
    :func:`grouped_quantize_fp8`.
    """
    assert out_dtype == float4_e2m1fn_x2, "The out_dtype must be float4_e2m1fn_x2 for MXFP4 quantization"
    if granularity == ScalingGranularity.MX_BLOCKWISE:
        assert block_size == MXFP4_BLOCK_SIZE, (
            f"The block size must be {MXFP4_BLOCK_SIZE} for MXFP4 quantization"
        )
        assert x.ndim == 2, "grouped MXFP4 quantize expects a 2D packed-M tensor"
        assert axis in (0, 1), "axis must be 0 (colwise) or 1 (rowwise) for grouped MXFP4"

        return dispatch.grouped_quantize_mxfp4(
            x,
            out_dtype,
            axis,
            group_lens,
            group_offs,
            False,
            scaling_recipe,
            scale_rounding_mode=scale_rounding_mode,
        )
    else:
        raise NotImplementedError(f"Unknown granularity {granularity}")


def grouped_quantize_fp4_with_trans(
    x: torch.Tensor,
    out_dtype: torch.dtype,
    granularity: ScalingGranularity,
    group_lens: torch.Tensor,
    group_offs: torch.Tensor,
    *,
    block_size: Optional[int] = None,
    scaling_recipe: Optional[ScalingRecipe] = None,
    scaling_recipe_for_trans: Optional[ScalingRecipe] = None,
    scale_rounding_mode: int = 0,
) -> Tuple[
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
]:
    """FP4 Grouped Quantize with trans (fused rowwise + colwise).

    ``x`` is a 2D packed-M grouped activation ``[total_m, N]`` (groups along M via
    ``group_lens`` / ``group_offs``). One 16-bit (bf16/fp16) read emits both operands:

      * row-wise FP4 [total_m, N_pad/2] + scale [total_m, N_pad/32] in the tight
        (un-padded) M layout (row i == input row i) -- the fwd/dgrad operand;
      * col-wise FP4 [N, M_pad_col/2] + scale [N, M_pad_col/32] in the 512-aligned
        per-group M layout -- the variable-K wgrad operand.

    Returns ``(rowwise_out, rowwise_scale, colwise_out, colwise_scale,
    group_lens_padded_row, group_offs_padded_row,
    group_lens_padded_col, group_offs_padded_col)`` to mirror
    :func:`grouped_quantize_fp8_with_trans`. Row-wise is tight-M, so its padded
    layout equals the original ``group_lens`` / ``group_offs``.
    """
    assert out_dtype == float4_e2m1fn_x2, "The out_dtype must be float4_e2m1fn_x2 for MXFP4 quantization"
    if granularity == ScalingGranularity.MX_BLOCKWISE:
        assert block_size == MXFP4_BLOCK_SIZE, (
            f"The block size must be {MXFP4_BLOCK_SIZE} for MXFP4 quantization"
        )
        assert x.ndim == 2, "grouped MXFP4 quantize expects a 2D packed-M tensor"

        return dispatch.grouped_quantize_mxfp4(
            x,
            out_dtype,
            None,
            group_lens,
            group_offs,
            True,
            scaling_recipe,
            scaling_recipe_for_trans,
            scale_rounding_mode,
        )
    else:
        raise NotImplementedError(f"Unknown granularity {granularity}")


def quantize_fp4_with_trans(
    x: torch.Tensor,
    out_dtype: torch.dtype,
    granularity: ScalingGranularity,
    *,
    block_size: Optional[int] = None,
    axis: Optional[int] = None,
    scaling_recipe: Optional[ScalingRecipe] = None,
    scaling_recipe_for_trans: Optional[ScalingRecipe] = None,
    scale_rounding_mode: int = 0,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    FP4 Quantize with trans

    NOTE:
        For MXFP4 quantization:
            1. The x may be a 2D ``[M, N]`` tensor or a 3D ``[G, M, N]`` batched
               (per-group) tensor. The MX grouped GEMM weight path calls this with
               3D ``(G, N, K)`` weights; each group is walked by ``blockIdx.z``.
            2. Both row-wise and col-wise outputs are produced in one pass; no
               ``axis`` argument is taken (it is implied by the dual direction).
            3. The block size must be 32.
            4. The return value is x_rowwise, x_scale_inv_rowwise, x_colwise and x_scale_inv_colwise.
    """
    if granularity == ScalingGranularity.MX_BLOCKWISE:
        assert block_size == MXFP4_BLOCK_SIZE, (
            f"The block size must be {MXFP4_BLOCK_SIZE} for MXFP4 quantization"
        )
        return quantize_mxfp4_impl(
            x,
            out_dtype,
            axis,
            block_size,
            with_trans=True,
            scaling_recipe=scaling_recipe,
            scaling_recipe_for_trans=scaling_recipe_for_trans,
            scale_rounding_mode=scale_rounding_mode,
        )
    else:
        raise NotImplementedError(f"Unknown granularity {granularity}")


def quantize_fp8_with_fp4_trans(
    x: torch.Tensor,
    out_dtype: torch.dtype,
    granularity: ScalingGranularity,
    *,
    block_size: Optional[int] = None,
    scaling_recipe: Optional[ScalingRecipe] = None,
    scaling_recipe_for_trans: Optional[ScalingRecipe] = None,
    scale_rounding_mode: int = 0,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    MXFP8 row-wise + MXFP4 col-wise quantize of ``x`` from one read of ``x``.

    Serves a linear layer that runs its forward GEMM in MXFP8 and its backward GEMMs in MXFP4: the
    row-wise MXFP8 copy (blocks along the last dimension) is the forward operand, the col-wise MXFP4 copy
    (blocks along dim 0, K-contiguous) is saved for the backward ``wgrad`` / ``dgrad`` operand.

    NOTE:
        1. ``x`` is a 2D ``[R, C]`` bfloat16 (or float16) contiguous tensor with ``C % 32 == 0``.
        2. Only ``MX_BLOCKWISE`` with block size 32 is supported. ``out_dtype`` is the FP8 dtype of the
           row-wise copy; the col-wise copy is always ``float4_e2m1fn_x2``.
        3. ``scaling_recipe`` is the row-wise MXFP8 recipe (``use_2d_block`` allowed; ``use_rht`` and
           ``use_sr`` are not available for MXFP8 and raise); ``scaling_recipe_for_trans`` is the col-wise
           MXFP4 recipe (all fields). ``scale_rounding_mode`` applies to the MXFP4 copy only.
        4. The return value is x_fp8_rowwise ``[R, ceil128(C)]``, its scales, x_fp4_colwise
           ``[C, ceil128(R) / 2]`` and its scales. The result is byte-identical to
           ``quantize_fp8(x, out_dtype, MX_BLOCKWISE, block_size=32, axis=1, scaling_recipe=...)`` plus the col-wise
           half of ``quantize_fp4_with_trans`` (SR excepted: the random bytes follow ``set_sr_seed``).
        5. The one-read kernel runs on gfx950 for bfloat16, ``R % 64 == 0``, ``C % 64 == 0`` and
           unshuffled recipes; every other input runs those two calls inside this op.
        6. As in ``quantize_fp8(axis=1)``, a row block whose E8M0 scale byte is 0 (amax below about 2^-118)
           is quantized to zeros.
        7. NaN and Inf inputs are outside the byte-exact contract (the one-read kernel and the HIP kernel may
           differ on them).
        8. With ``use_sr`` on the column recipe the op advances a hidden seed counter, so it raises under
           ``torch.compile`` (identical calls could be merged) and during CUDA graph capture (the seed would be
           frozen). Call it eagerly, outside capture, as ``gemm_fp8`` does for gradient stochastic rounding.
        9. ``x`` must be a CUDA tensor on the current device (``ValueError`` otherwise). Under ``torch.compile``
           a CPU tensor is rejected by the custom-op dispatcher instead.
    """
    if granularity != ScalingGranularity.MX_BLOCKWISE:
        raise NotImplementedError(
            f"quantize_fp8_with_fp4_trans supports only MX_BLOCKWISE granularity, got {granularity}"
        )
    if block_size != MXFP8_BLOCK_SIZE:
        raise ValueError(f"The block size must be {MXFP8_BLOCK_SIZE} for MXFP8/MXFP4 quantization")
    scaling_recipe = ScalingRecipe() if scaling_recipe is None else scaling_recipe
    scaling_recipe_for_trans = (
        ScalingRecipe() if scaling_recipe_for_trans is None else scaling_recipe_for_trans
    )
    if scaling_recipe.use_rht or scaling_recipe.use_sr:
        raise ValueError("MXFP8 row-wise quantization supports neither use_rht nor use_sr")
    if scaling_recipe_for_trans.use_sr and (
        torch.compiler.is_compiling()
        or (torch.cuda.is_available() and torch.cuda.is_current_stream_capturing())
    ):
        raise RuntimeError(
            "quantize_fp8_with_fp4_trans with use_sr on the column recipe draws a new host-side seed per call: "
            "it cannot run under torch.compile (identical calls could be merged) or CUDA graph capture (the seed "
            "would be frozen). Call it eagerly, outside capture."
        )
    dispatch.check_mxfp8_mxfp4_dual_args(x, out_dtype, scale_rounding_mode)  # before the device dispatch
    if not (torch.compiler.is_compiling() or is_fake(x) or x.is_meta):
        if not x.is_cuda:
            raise ValueError(f"The input tensor must be a CUDA tensor but got device {x.device}.")
        if x.device.index != torch.cuda.current_device():
            raise ValueError(
                "The input tensor must be a CUDA tensor on the current device "
                f"(cuda:{torch.cuda.current_device()}), but got device {x.device}."
            )
    # Eager calls skip the custom-op dispatch, whose host overhead dominates small inputs; tracing
    # (torch.compile, fake tensors) goes through the registered op.
    op = (
        quantize_mxfp8_mxfp4_dual_impl
        if torch.compiler.is_compiling() or is_fake(x) or x.is_meta
        else dispatch.quantize_mxfp8_mxfp4_dual
    )
    return op(
        x,
        out_dtype,
        scaling_recipe.use_2d_block,
        scaling_recipe.shuffle_scale,
        scaling_recipe.shuffle_out,
        scaling_recipe_for_trans.use_2d_block,
        scaling_recipe_for_trans.use_rht,
        scaling_recipe_for_trans.use_sr,
        scaling_recipe_for_trans.shuffle_scale,
        scaling_recipe_for_trans.shuffle_out,
        scale_rounding_mode,
    )


def dequantize_fp4(
    x: torch.Tensor,
    out_dtype: torch.dtype,
    granularity: ScalingGranularity,
    *,
    block_size: Optional[int] = None,
    axis: Optional[int] = None,
    scale_inv: torch.Tensor,
    scaling_recipe: Optional[ScalingRecipe] = None,
) -> torch.Tensor:
    """
    FP4 DeQuantize

    NOTE:
        For MXFP4 quantization:
            1. The x may be a 2D ``[M, N]`` tensor, or a 3D ``[G, M, N]`` batched
               tensor. 3D inputs are flattened to 2D ([G*M, ...]) in the kernel and
               reshaped back, mirroring :func:`dequantize_fp8`.
            2. The axis means direction of de-quantization. For 2D, 0 means the column
               direction and 1 the row direction. For 3D, 1 means the column direction
               and 2 the row direction.
            3. The block size must be 32.
    """
    if granularity == ScalingGranularity.MX_BLOCKWISE:
        assert block_size == MXFP4_BLOCK_SIZE, (
            f"The block size must be {MXFP4_BLOCK_SIZE} for MXFP4 quantization"
        )

        return dequantize_mxfp4_impl(x, out_dtype, axis, block_size, scale_inv)
    else:
        raise NotImplementedError(f"Unknown granularity {granularity}")


def grouped_dequantize_fp4(
    x: torch.Tensor,
    out_dtype: torch.dtype,
    granularity: ScalingGranularity,
    *,
    block_size: Optional[int] = None,
    axis: Optional[int] = None,
    scale_inv: torch.Tensor,
    scaling_recipe: Optional[ScalingRecipe] = None,
) -> torch.Tensor:
    """FP4 Grouped DeQuantize (row-wise only)."""
    if granularity == ScalingGranularity.MX_BLOCKWISE:
        assert block_size == MXFP4_BLOCK_SIZE, (
            f"The block size must be {MXFP4_BLOCK_SIZE} for MXFP4 quantization"
        )

        return dequantize_mxfp4_impl(x, out_dtype, axis, block_size, scale_inv)
    else:
        raise NotImplementedError(f"Unknown granularity {granularity}")


_MASK64 = (1 << 64) - 1


def _splitmix64(x: int) -> int:
    x = (x + 0x9E3779B97F4A7C15) & _MASK64
    x = ((x ^ (x >> 30)) * 0xBF58476D1CE4E5B9) & _MASK64
    x = ((x ^ (x >> 27)) * 0x94D049BB133111EB) & _MASK64
    return x ^ (x >> 31)


def sr_step_seed(run_seed: int, rank: int, iteration: int) -> int:
    """Base seed for one training step's MXFP4 stochastic rounding (pass it to :func:`set_sr_seed`).

    Distinct per rank, so data-parallel ranks' rounding errors stay uncorrelated and average out in the
    all-reduce; the same seed again when a run resumes at that iteration.
    """
    h = _splitmix64(run_seed & _MASK64)
    h = _splitmix64(h ^ (rank & _MASK64))
    return _splitmix64(h ^ (iteration & _MASK64))


@torch.compiler.disable
def set_sr_seed(seed: int) -> None:
    """Set the MXFP4 stochastic-rounding base seed (HIP and FlyDSL quantizers) and restart the launch count.

    SR launch k after this call uses hash(seed, k). Call it once per step, e.g. with
    ``sr_step_seed(run_seed, global_rank, iteration)``. Without a call the base seed is the global rank
    from the launcher environment (0 if unset). Runs eagerly under torch.compile (a graph break), and a
    captured HIP graph replays the seeds it captured.
    """
    seed &= _MASK64
    torch.ops.primus_turbo_cpp_extension.set_sr_seed(seed - (1 << 64) if seed >= 1 << 63 else seed)
