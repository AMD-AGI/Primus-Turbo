###############################################################################
# Copyright (c) 2025, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""Quantization of GEMM operands: which kernel quantizes a tensor.

- MXFP8 and MXFP4 (``quantize_mxfp8`` and the ones after it): the FlyDSL kernels where they take the recipe, with
  the bytes of the HIP kernels and fewer reads of the input; the HIP kernels otherwise. On gfx1250 the layout its MX
  GEMM reads is written by a FlyDSL kernel of its own.
- FP8 with a scale per block (``quant_fp8_blockwise`` and its variants): the Triton kernels; HIP for a weight.

What has one native kernel (FP8 with a scale per tensor or per row, MXFP6, dequantizing the MX formats) has nothing to
choose: the front end binds the native operator. The kernels are shared components
(``common/{flydsl,hip,triton}/quantization``), not Cells.

A FlyDSL kernel is launched from Python, which a tracing front end cannot see through. It passes the operator it
registered for the launch as ``flydsl_dual``, and that runs in the launch's place where the FlyDSL kernel is chosen.
"""

from collections.abc import Callable
from typing import Optional, Tuple, Union

import torch
import triton

from primus_turbo.common.device import is_gfx1250
from primus_turbo.common.flydsl.quantization.mxfp8_quant_flydsl import (
    grouped_quant_mxfp8_raw,
    quant_mxfp8_raw,
    quant_mxfp8_raw_batched,
)
from primus_turbo.common.logger import logger
from primus_turbo.common.low_precision import (
    MXFP4_BLOCK_SIZE,
    MXFP4_PADDING_ALIGN_SIZE,
    MXFP8_BLOCK_SIZE,
    MXFP8_PADDING_ALIGN_SIZE,
    ScalingRecipe,
    check_mxfp4_support,
    check_mxfp8_support,
    float4_e2m1fn_x2,
)
from primus_turbo.common.triton.quantization.quant_blockwise import (
    dequant_fp8_blockwise_for_weight_kernel,
    dequant_fp8_blockwise_kernel,
    quant_fp8_blockwise_dual_kernel,
    quant_fp8_blockwise_for_weight_kernel,
    quant_fp8_blockwise_kernel,
)

__all__ = [
    "quant_fp8_blockwise",
    "quant_fp8_blockwise_dual",
    "quant_fp8_blockwise_for_weight",
    "dequant_fp8_blockwise",
    "dequant_fp8_blockwise_for_weight",
    "quantize_mxfp8",
    "quantize_mxfp4",
    "quantize_mxfp8_mxfp4_dual",
    "grouped_quantize_mxfp8",
    "grouped_quantize_mxfp4",
    "unshuffle_mxfp8",
]


def ceil_div(a, b):
    return (a + b - 1) // b


# ---- FP8 with a scale per block ----


def quant_fp8_blockwise(
    x: torch.Tensor,
    dtype: torch.dtype,
    axis: int,
    block_size: int = 128,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Quantization for fp8 blockwise.

    Quantizes a 2D tensor using blockwise scale along the specified axis.
    Assumes `x` is contiguous and 2D.

    Args:
        x: Input tensor to quantize.
        dtype: FP8 dtype for output.
        axis: Axis along which to compute blockwise scales (0 or 1).
        block_size: Block size for quantization.

    Returns:
        x_fp8: FP8-quantized tensor.
        x_scales: Per-block scale tensor in float32.
    """
    assert x.is_contiguous() and x.dim() == 2, "Input must be 2D and contiguous"
    assert axis in (-2, -1, 0, 1), f"axis must be 0 or 1 (or -1, -2), got {axis}"
    axis = axis % 2

    M, N = x.shape

    x_fp8 = torch.empty((M, N), dtype=dtype, device=x.device)
    scales_shape = (M, triton.cdiv(N, block_size)) if axis == 1 else (triton.cdiv(M, block_size), N)
    x_scales = torch.empty(scales_shape, dtype=torch.float32, device=x.device)

    grid = (triton.cdiv(M, block_size), triton.cdiv(N, block_size))
    quant_fp8_blockwise_kernel[grid](
        x,
        x_fp8,
        x_scales,
        M,
        N,
        block_size,
        torch.finfo(dtype).max,
        axis,
    )
    return x_fp8, x_scales


def quant_fp8_blockwise_dual(
    x: torch.Tensor,
    dtype: torch.dtype,
    block_size: int = 128,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Quantize a 2D tensor in both blockwise row and column modes in one pass."""
    assert x.is_contiguous() and x.dim() == 2, "Input must be 2D and contiguous"

    M, N = x.shape
    row_scales_shape = (M, triton.cdiv(N, block_size))
    col_scales_shape = (triton.cdiv(M, block_size), N)

    x_fp8_row = torch.empty((M, N), dtype=dtype, device=x.device)
    x_scales_row = torch.empty(row_scales_shape, dtype=torch.float32, device=x.device)
    x_fp8_col = torch.empty((M, N), dtype=dtype, device=x.device)
    x_scales_col = torch.empty(col_scales_shape, dtype=torch.float32, device=x.device)

    grid = (triton.cdiv(M, block_size), triton.cdiv(N, block_size))
    quant_fp8_blockwise_dual_kernel[grid](
        x,
        x_fp8_row,
        x_scales_row,
        x_fp8_col,
        x_scales_col,
        M,
        N,
        block_size,
        torch.finfo(dtype).max,
    )
    return x_fp8_row, x_scales_row, x_fp8_col, x_scales_col


def quant_fp8_blockwise_for_weight(
    w: torch.Tensor,
    dtype: torch.dtype,
    block_size: int = 128,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Quantization for fp8 blockwise (weight).

    Quantizes a 2D or 3D weight tensor using blockwise scales along both axes.
    Assumes `w` is contiguous and 2D or 3D.

    Returns:
        w_fp8: FP8-quantized weight tensor.
        w_scales: Per-block scale tensor in float32.
    """

    assert w.dim() in (2, 3)
    if not w.is_contiguous():
        w = w.contiguous()

    # HIP fast path (single C++ call → lower host overhead, identical output layout);
    # only when the C++ op is built and block_size == 128 (its only supported size),
    # else fall through to the Triton kernel. Benefits both the grouped and
    # non-grouped blockwise paths that quantize weights through here.
    if block_size == 128 and hasattr(
        torch.ops.primus_turbo_cpp_extension, "quantize_fp8_blockwise_for_weight"
    ):
        return torch.ops.primus_turbo_cpp_extension.quantize_fp8_blockwise_for_weight(w, dtype, block_size)

    ori_dims = w.dim()
    if ori_dims == 2:
        B, M, N = 1, *w.shape
        w = w.unsqueeze(0)
    else:
        B, M, N = w.shape
    w_fp8 = torch.empty((B, M, N), dtype=dtype, device=w.device)
    w_scales = torch.empty(
        (B, ceil_div(M, block_size), ceil_div(N, block_size)),
        dtype=torch.float32,
        device=w.device,
    )
    grid = (B, triton.cdiv(M, block_size), triton.cdiv(N, block_size))
    quant_fp8_blockwise_for_weight_kernel[grid](
        w,
        w_fp8,
        w_scales,
        M,
        N,
        block_size,
        torch.finfo(dtype).max,
    )

    if ori_dims == 2:
        w_fp8 = w_fp8.squeeze(0)
        w_scales = w_scales.squeeze(0)
    return w_fp8, w_scales


def dequant_fp8_blockwise(
    x_fp8: torch.Tensor,
    scale_inv: torch.Tensor,
    out_dtype: torch.dtype,
    axis: int,
    block_size: int = 128,
) -> torch.Tensor:
    """Dequantize a 2D 1D-block (row/col) blockwise-quantized tensor."""
    assert x_fp8.is_contiguous() and x_fp8.dim() == 2, "Input must be 2D and contiguous"
    assert axis in (-2, -1, 0, 1), f"axis must be 0 or 1 (or -1, -2), got {axis}"
    axis = axis % 2

    M, N = x_fp8.shape
    out = torch.empty((M, N), dtype=out_dtype, device=x_fp8.device)
    grid = (triton.cdiv(M, block_size), triton.cdiv(N, block_size))
    dequant_fp8_blockwise_kernel[grid](
        x_fp8,
        scale_inv,
        out,
        M,
        N,
        block_size,
        axis,
    )
    return out


def dequant_fp8_blockwise_for_weight(
    w_fp8: torch.Tensor,
    scale_inv: torch.Tensor,
    out_dtype: torch.dtype,
    block_size: int = 128,
) -> torch.Tensor:
    """Dequantize a 2D/3D 2D-block (``[..., cdiv(M,BS), cdiv(N,BS)]`` scale) weight.

    Inverse of :func:`quant_fp8_blockwise_for_weight`.
    """
    assert w_fp8.dim() in (2, 3)
    if not w_fp8.is_contiguous():
        w_fp8 = w_fp8.contiguous()

    ori_dims = w_fp8.dim()
    if ori_dims == 2:
        B, M, N = 1, *w_fp8.shape
        w_fp8 = w_fp8.unsqueeze(0)
        scale_inv = scale_inv.unsqueeze(0)
    else:
        B, M, N = w_fp8.shape

    out = torch.empty((B, M, N), dtype=out_dtype, device=w_fp8.device)
    grid = (B, triton.cdiv(M, block_size), triton.cdiv(N, block_size))
    dequant_fp8_blockwise_for_weight_kernel[grid](
        w_fp8,
        scale_inv,
        out,
        M,
        N,
        block_size,
    )
    if ori_dims == 2:
        out = out.squeeze(0)
    return out


# ---- gfx1250's MX GEMM layout ----


def _gfx1250_mxfp8(
    x: torch.Tensor, out_dtype: torch.dtype, row: ScalingRecipe, col: ScalingRecipe, blocks_ok: bool = True
):
    """``(the gfx1250 FlyDSL MXFP8 quantizer module, its layout bits)`` when the recipes ask for gfx1250's MX GEMM
    layout, else None: the call takes its usual path.

    On gfx1250 the shuffle flags of a recipe (``row``: the row copy's, ``col``: the column copy's) name the operand
    layout of its MX GEMM, not HIP's CDNA4 ones. ``shuffle_scale``, which every operand has: packed scales
    ``[.., ceil(R/32), C/128, 32, 4]``; ``shuffle_out``, which every operand has too: codes in 16x16 blocks
    ``[R/16][C/16][16][16]`` (same shape; a 2-D row copy's storage holds its last 16-row block); C is padded to a
    multiple of 128. Only the FlyDSL quantizer writes it,
    from bf16 to E4M3 without SR / RHT and with block shapes it supports (``blocks_ok``): anything else raises."""
    if not is_gfx1250() or not (row.shuffle_scale or row.shuffle_out or col.shuffle_scale or col.shuffle_out):
        return None
    if not (
        x.dtype == torch.bfloat16
        and out_dtype == torch.float8_e4m3fn
        and blocks_ok
        and row.shuffle_scale
        and col.shuffle_scale
        and not (row.use_sr or row.use_rht or col.use_sr or col.use_rht)
    ):
        raise NotImplementedError(
            f"gfx1250 MXFP8: the MX GEMM layout (shuffle_scale and shuffle_out on every copy) is "
            f"written from bf16 to E4M3 without SR / RHT, got {x.dtype} -> {out_dtype}, {row}, {col}"
        )
    from primus_turbo.common.flydsl.quantization.gfx1250 import mxfp8_quant_kernel as Q

    return Q, Q.SHUF_ROW * row.shuffle_out | Q.SHUF_COL * col.shuffle_out


def unshuffle_mxfp8(x: torch.Tensor, scale_inv: torch.Tensor, recipe: Optional[ScalingRecipe]):
    """Row-major codes and raw ``[.., R, C/32]`` scales of a tensor in gfx1250's MX GEMM layout (``recipe``: the one
    it was quantized with, see ``_gfx1250_mxfp8``); others pass through. Dequantization runs on these."""
    if recipe is None or not (is_gfx1250() and recipe.shuffle_scale):
        return x, scale_inv
    *lead, R, C = x.shape
    if recipe.shuffle_out:
        Rb = -(-R // 16) * 16  # (a 2-D row copy's storage holds its last 16-row block)
        if Rb != R:
            x = torch.as_strided(x, (Rb, C), (C, 1), x.storage_offset())
        u = x.contiguous().view(torch.uint8).view(*lead, Rb // 16, C // 16, 16, 16).transpose(-3, -2)
        x = u.reshape(*lead, Rb, C)[..., :R, :].view(x.dtype)
    g, t = scale_inv.shape[-4:-2]
    u = scale_inv.contiguous().view(torch.uint8).transpose(-3, -2).reshape(*lead, g * 32, t * 4)
    return x, u[..., :R, :].contiguous().view(scale_inv.dtype)


# ---- MXFP8 ----


# The fp8 formats the FlyDSL MXFP8 dual writes: it encodes anything other than e5m2 as OCP e4m3, so a fnuz dtype
# would be written in the wrong format.
_MXFP8_DUAL_FLYDSL_OUT_DTYPES = (torch.float8_e4m3fn, torch.float8_e5m2)


def dual_quantize_runs() -> bool:
    """Whether the dual quantizes, which write both directions of an operand in one kernel (FlyDSL's
    ``flydsl_mxfp8_dual``, ``flydsl_mxfp4_dual``), run on this host's GPU: on CDNA4, not on gfx1250. True on a host
    without a GPU, where a traced call may come from."""
    return not (torch.cuda.is_available() and is_gfx1250())


def check_flydsl_mxfp8_dual(x, out_dtype):
    """Raises ``ValueError`` for operands ``flydsl_mxfp8_dual`` does not take. Also answers for fake and meta tensors."""
    if not dual_quantize_runs():
        raise ValueError(
            "quantize_mxfp8_dual_flydsl_impl: the FlyDSL dual quantize runs on CDNA4, not gfx1250"
        )
    if x.dtype not in (torch.bfloat16, torch.float16) or x.dim() not in (2, 3):
        raise ValueError(
            "quantize_mxfp8_dual_flydsl_impl: x must be a 2D [M, K] or 3D [B, M, K] bf16 / fp16 tensor, "
            f"got a {x.dim()}D {x.dtype} tensor"
        )
    if out_dtype not in _MXFP8_DUAL_FLYDSL_OUT_DTYPES:
        raise ValueError(
            f"quantize_mxfp8_dual_flydsl_impl: out_dtype must be float8_e4m3fn or float8_e5m2, got {out_dtype}"
        )
    if x.device.type not in ("cuda", "meta"):  # meta: a traced call
        raise ValueError(f"quantize_mxfp8_dual_flydsl_impl: x must be on a GPU, got device {x.device}")
    if not x.is_contiguous():  # the caller makes the copy, so a traced graph shows it
        raise ValueError("quantize_mxfp8_dual_flydsl_impl: x must be contiguous")


def flydsl_mxfp8_dual(x, out_dtype, row_2d, col_2d):
    """The FlyDSL MXFP8 quantize in both directions of a contiguous 2D ``[M, K]`` or 3D ``[B, M, K]`` input."""
    quant = quant_mxfp8_raw_batched if x.ndim == 3 else quant_mxfp8_raw
    return quant(x, out_dtype, row_2d=row_2d, col_2d=col_2d)


def quantize_mxfp8(
    x: torch.Tensor,
    out_dtype: torch.dtype,
    axis: Optional[int],
    with_trans: bool = False,
    scaling_recipe: Optional[ScalingRecipe] = None,
    scaling_recipe_for_trans: Optional[ScalingRecipe] = None,
    flydsl_dual: Optional[Callable] = None,
) -> Union[Tuple[torch.Tensor, torch.Tensor], Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]]:
    """MXFP8 codes and E8M0 inverse scales of ``x``, blocks of 32 along ``axis``; ``with_trans``: along both of the last
    two axes in one read, ``(row, row scales, column, column scales)``. The extents are padded to 128."""
    # NOTE: quantize fp8 kernel use the ISA which only available on cdna4.
    mxfp8_support, reason = check_mxfp8_support()
    assert mxfp8_support, reason

    scaling_recipe = ScalingRecipe() if scaling_recipe is None else scaling_recipe
    if with_trans:
        scaling_recipe_for_trans = (
            ScalingRecipe() if scaling_recipe_for_trans is None else scaling_recipe_for_trans
        )
    else:
        scaling_recipe_for_trans = scaling_recipe

    if not with_trans:
        if x.ndim == 2:
            assert axis in (0, 1), "The axis must be 0 or 1 when with_trans is False and x is 2D."
        elif x.ndim == 3:
            assert axis in (1, 2), "The axis must be 1 or 2 when with_trans is False and x is 3D."
        else:
            raise ValueError(f"The input tensor must be 2D or 3D but got {x.ndim}D.")
    else:
        assert axis is None, "The axis must be None when with_trans is True."

    same_blocks = scaling_recipe.use_2d_block == scaling_recipe_for_trans.use_2d_block
    q1250 = _gfx1250_mxfp8(x, out_dtype, scaling_recipe, scaling_recipe_for_trans, same_blocks)
    if q1250 is not None:  # gfx1250's MX GEMM layout: one pass, K and M padded to 128 as HIP does
        Q, lay = q1250
        rows, cols = with_trans or axis == x.ndim - 1, with_trans or axis != x.ndim - 1
        out = Q.quant_mxfp8(x, out_dtype, scaling_recipe.use_2d_block, rows, cols, lay)
        return out if with_trans else out[:2] if rows else out[2:]

    if with_trans:
        # FlyDSL dual-cast quant (raw E8M0 bit-matching the HIP dual, and faster): a 3D
        # [B, M, K] input does all B experts in one launch, and ``use_2d_block`` (per 32x32
        # tile scale, weights) is honored on both directions. Shuffled layouts fall through
        # to HIP, as does gfx1250: the kernel is CDNA4-only but check_mxfp8_support accepts (12, 5).
        fly_ok = (
            not is_gfx1250()
            and x.dtype in (torch.bfloat16, torch.float16)
            and not scaling_recipe.shuffle_scale
            and not scaling_recipe.shuffle_out
            and not scaling_recipe_for_trans.shuffle_scale
            and not scaling_recipe_for_trans.shuffle_out
        )
        if fly_ok:
            row_2d, col_2d = scaling_recipe.use_2d_block, scaling_recipe_for_trans.use_2d_block
            return (flydsl_dual or flydsl_mxfp8_dual)(x.contiguous(), out_dtype, row_2d, col_2d)
        return torch.ops.primus_turbo_cpp_extension.quantize_mxfp8_dual(
            x,
            out_dtype,
            MXFP8_PADDING_ALIGN_SIZE,
            scaling_recipe.use_2d_block,
            scaling_recipe_for_trans.use_2d_block,
            scaling_recipe.shuffle_scale,
            scaling_recipe.shuffle_out,
            scaling_recipe_for_trans.shuffle_scale,
            scaling_recipe_for_trans.shuffle_out,
        )
    else:
        return torch.ops.primus_turbo_cpp_extension.quantize_mxfp8(
            x,
            out_dtype,
            axis,
            MXFP8_PADDING_ALIGN_SIZE,
            scaling_recipe.use_2d_block,
            scaling_recipe.shuffle_scale,
            scaling_recipe.shuffle_out,
        )


def grouped_quantize_mxfp8(
    x: torch.Tensor,
    out_dtype: torch.dtype,
    axis: Optional[int],
    group_lens: torch.Tensor,
    group_offs: torch.Tensor,
    with_trans: bool = False,
    scaling_recipe: Optional[ScalingRecipe] = None,
    scaling_recipe_for_trans: Optional[ScalingRecipe] = None,
) -> Union[
    Tuple[
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
    ],
    Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor],
]:
    """MXFP8 dual (rowwise + colwise) quantization fused with per-group M-axis
    zero-padding.

    Each per-group region of ``x`` (defined by ``group_lens`` / ``group_offs``)
    is virtually zero-padded along M: rowwise to 32 and colwise to 128.  The
    padded per-group layouts are computed on GPU (no D2H sync).
    """
    mxfp8_support, reason = check_mxfp8_support()
    assert mxfp8_support, reason

    scaling_recipe = ScalingRecipe() if scaling_recipe is None else scaling_recipe

    recipe_t = (scaling_recipe_for_trans or ScalingRecipe()) if with_trans else scaling_recipe
    blocks_1d = not (scaling_recipe.use_2d_block or recipe_t.use_2d_block)
    q1250 = _gfx1250_mxfp8(x, out_dtype, scaling_recipe, recipe_t, blocks_1d)
    if q1250 is not None:
        Q, lay = q1250
        rows, cols = with_trans or axis == 1, with_trans or axis == 0
        assert rows or cols, "The axis must be 0 or 1 when with_trans is False."
        out = Q.grouped_quant_mxfp8(x, group_lens, group_offs, out_dtype, rows, cols, lay)
        if with_trans:
            return out
        return (out[0], out[1], out[4], out[5]) if rows else (out[2], out[3], out[6], out[7])

    if with_trans:
        scaling_recipe_for_trans = (
            ScalingRecipe() if scaling_recipe_for_trans is None else scaling_recipe_for_trans
        )

        # FlyDSL grouped dual quant, a drop-in for the HIP grouped dual on the recipes it
        # supports. This is the A / grad_out (activation) operand quant, which is 1D
        # per-32-block, so ``use_2d_block`` (weight-only) falls back to HIP along with the
        # shuffled layouts and gfx1250 (CDNA4-only kernel, still cleared by check_mxfp8_support).
        fly_ok = (
            not is_gfx1250()
            and x.dtype in (torch.bfloat16, torch.float16)
            and not scaling_recipe.use_2d_block
            and not scaling_recipe_for_trans.use_2d_block
            and not scaling_recipe.shuffle_scale
            and not scaling_recipe.shuffle_out
            and not scaling_recipe_for_trans.shuffle_scale
            and not scaling_recipe_for_trans.shuffle_out
        )
        if fly_ok:
            return grouped_quant_mxfp8_raw(x.contiguous(), group_lens, group_offs, out_dtype)
        return torch.ops.primus_turbo_cpp_extension.grouped_quantize_mxfp8_dual(
            x,
            group_lens,
            group_offs,
            out_dtype,
            scaling_recipe.use_2d_block,
            scaling_recipe_for_trans.use_2d_block,
            scaling_recipe.shuffle_scale,
            scaling_recipe.shuffle_out,
            scaling_recipe_for_trans.shuffle_scale,
            scaling_recipe_for_trans.shuffle_out,
        )
    else:
        assert axis in (0, 1), "The axis must be 0 or 1 when with_trans is False."
        return torch.ops.primus_turbo_cpp_extension.grouped_quantize_mxfp8(
            x,
            group_lens,
            group_offs,
            out_dtype,
            axis,
            MXFP8_PADDING_ALIGN_SIZE,
            scaling_recipe.use_2d_block,
            scaling_recipe.shuffle_scale,
            scaling_recipe.shuffle_out,
        )


# ---- MXFP4 ----


def mxfp4_dual_extents(R, C):
    """(CP, RP, DP) of the FlyDSL MXFP4 dual quantize of an [R, C] input: CP / RP the 128-padded C / R the scales and
    the column output cover, DP the row output's pitch (C padded to the 256-column tile)."""
    return (C + 127) // 128 * 128, (R + 127) // 128 * 128, (C + 255) // 256 * 256


def check_flydsl_mxfp4_dual(x, out_dtype):
    """Raises ``ValueError`` for operands ``flydsl_mxfp4_dual`` does not take. Also answers for fake and meta tensors."""
    if not dual_quantize_runs():
        raise ValueError(
            "quantize_mxfp4_dual_flydsl_impl: the FlyDSL dual quantize runs on CDNA4, not gfx1250"
        )
    if x.dtype != torch.bfloat16 or x.dim() != 2:
        raise ValueError(
            f"quantize_mxfp4_dual_flydsl_impl: x must be a 2D bf16 tensor, got a {x.dim()}D {x.dtype} tensor"
        )
    if out_dtype != torch.float4_e2m1fn_x2:
        raise ValueError(
            f"quantize_mxfp4_dual_flydsl_impl: out_dtype must be float4_e2m1fn_x2, got {out_dtype}"
        )
    if x.device.type not in ("cuda", "meta"):  # meta: a traced call
        raise ValueError(f"quantize_mxfp4_dual_flydsl_impl: x must be on a GPU, got device {x.device}")
    if not x.is_contiguous():  # the caller makes the copy, so a traced graph shows it
        raise ValueError("quantize_mxfp4_dual_flydsl_impl: x must be contiguous")


def flydsl_mxfp4_dual(
    x, out_dtype, row_rht, col_rht, row_2d, col_2d, scale_rounding_mode, row_sr=False, col_sr=False
):
    """The FlyDSL MXFP4 quantize in both directions of a 2D bf16 input. The row output is a view of a buffer whose rows
    are ``mxfp4_dual_extents``' pitch apart."""
    from primus_turbo.common.flydsl.quantization.mxfp4_quant_kernel import flydsl_dual_quant

    return flydsl_dual_quant(
        x,
        out_dtype,
        row_rht,
        col_rht,
        row_2d=row_2d,
        col_2d=col_2d,
        row_sr=row_sr,
        col_sr=col_sr,
        scale_rounding_mode=scale_rounding_mode,
    )


def quantize_mxfp4(
    x: torch.Tensor,
    out_dtype: torch.dtype,
    axis: Optional[int],
    with_trans: bool = False,
    scaling_recipe: Optional[ScalingRecipe] = None,
    scaling_recipe_for_trans: Optional[ScalingRecipe] = None,
    scale_rounding_mode: int = 0,
    flydsl_dual: Optional[Callable] = None,
) -> Union[Tuple[torch.Tensor, torch.Tensor], Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]]:
    """MXFP4 codes, two per element, and E8M0 inverse scales of ``x``, blocks of 32 along ``axis``; ``with_trans``: along
    both of the last two axes in one read. ``flydsl_dual`` is not used with stochastic rounding, whose seed is host
    state drawn per call."""
    # NOTE: quantize fp4 kernel use the ISA which only available on cdna4.
    mxfp4_support, reason = check_mxfp4_support()
    assert mxfp4_support, reason

    scaling_recipe = ScalingRecipe() if scaling_recipe is None else scaling_recipe
    if with_trans:
        scaling_recipe_for_trans = (
            ScalingRecipe() if scaling_recipe_for_trans is None else scaling_recipe_for_trans
        )
    else:
        scaling_recipe_for_trans = scaling_recipe

    if not with_trans:
        if x.ndim == 2:
            assert axis in (0, 1), "The axis must be 0 or 1 when with_trans is False and x is 2D."
        elif x.ndim == 3:
            assert axis in (1, 2), "The axis must be 1 or 2 when with_trans is False and x is 3D."
        else:
            raise ValueError(f"The input tensor must be 2D or 3D but got {x.ndim}D.")
    else:
        assert axis is None, "The axis must be None when with_trans is True."

    assert x.is_contiguous(), "The x tensor must be contiguous."

    if with_trans:
        # FlyDSL dual quant (bit-exact vs the HIP dual): 3D [G,N,K] weight in one launch,
        # 2D [R,C] dense. SR / shuffle / fp16 / unaligned dims fall through to HIP below,
        # as does gfx1250: the kernel is CDNA4-only but check_mxfp4_support accepts (12, 5).
        if x.dtype == torch.bfloat16 and not is_gfx1250():
            from primus_turbo.common.flydsl.quantization.mxfp4_quant_kernel import (
                dual3_eligible,
                dual_eligible,
                flydsl_dual_quant_batched,
            )

            if x.ndim == 3 and dual3_eligible(
                x.shape[1], x.shape[2], scaling_recipe, scaling_recipe_for_trans
            ):
                return flydsl_dual_quant_batched(
                    x,
                    out_dtype,
                    scaling_recipe.use_rht,
                    scaling_recipe_for_trans.use_rht,
                    row_2d=scaling_recipe.use_2d_block,
                    col_2d=scaling_recipe_for_trans.use_2d_block,
                    row_sr=scaling_recipe.use_sr,
                    col_sr=scaling_recipe_for_trans.use_sr,
                    scale_rounding_mode=scale_rounding_mode,
                )
            if x.ndim == 2 and dual_eligible(
                x.shape[0], x.shape[1], scaling_recipe, scaling_recipe_for_trans
            ):
                args = (
                    out_dtype,
                    scaling_recipe.use_rht,
                    scaling_recipe_for_trans.use_rht,
                    scaling_recipe.use_2d_block,
                    scaling_recipe_for_trans.use_2d_block,
                    scale_rounding_mode,
                )
                row_sr, col_sr = scaling_recipe.use_sr, scaling_recipe_for_trans.use_sr
                if flydsl_dual is not None and not (row_sr or col_sr):
                    return flydsl_dual(x, *args)
                return flydsl_mxfp4_dual(x, *args, row_sr=row_sr, col_sr=col_sr)
        return torch.ops.primus_turbo_cpp_extension.quantize_mxfp4_dual(
            x,
            out_dtype,
            MXFP4_PADDING_ALIGN_SIZE,
            scaling_recipe.use_2d_block,
            scaling_recipe.use_sr,
            scaling_recipe.use_rht,
            scaling_recipe_for_trans.use_2d_block,
            scaling_recipe_for_trans.use_sr,
            scaling_recipe_for_trans.use_rht,
            scaling_recipe.shuffle_scale,
            scaling_recipe.shuffle_out,
            scaling_recipe_for_trans.shuffle_scale,
            scaling_recipe_for_trans.shuffle_out,
            scale_rounding_mode,
        )
    else:
        return torch.ops.primus_turbo_cpp_extension.quantize_mxfp4(
            x,
            out_dtype,
            axis,
            MXFP4_PADDING_ALIGN_SIZE,
            scaling_recipe.use_2d_block,
            scaling_recipe.use_sr,
            scaling_recipe.use_rht,
            scaling_recipe.shuffle_scale,
            scaling_recipe.shuffle_out,
            scale_rounding_mode,
        )


def grouped_quantize_mxfp4(
    x: torch.Tensor,
    out_dtype: torch.dtype,
    axis: Optional[int],
    group_lens: torch.Tensor,
    group_offs: torch.Tensor,
    with_trans: bool = False,
    scaling_recipe: Optional[ScalingRecipe] = None,
    scaling_recipe_for_trans: Optional[ScalingRecipe] = None,
    scale_rounding_mode: int = 0,
) -> Union[
    Tuple[
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
    ],
    Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor],
]:
    """Grouped MXFP4 quantization fused with per-group M-axis zero-padding.

    When ``with_trans`` is True, the fused dual (rowwise + colwise) quantizer runs
    in one 16-bit (bf16/fp16) read and emits:
      * rowwise FP4 [total_m, N_pad/2] + E8M0 scale [total_m, N_pad/32] in the
        tight (un-padded) M layout -- the fwd/dgrad operand (row i == input row i);
      * colwise FP4 [N, M_pad_col/2] + E8M0 scale [N, M_pad_col/32] in the
        512-aligned per-group M layout -- the variable-K wgrad operand.
    Returns ``(rowwise_out, rowwise_scale, colwise_out, colwise_scale,
    group_lens_padded_rowwise, group_offs_padded_rowwise,
    group_lens_padded_colwise, group_offs_padded_colwise)`` to mirror
    :func:`grouped_quantize_mxfp8`. Rowwise is tight-M, so its padded
    layout equals the original ``group_lens`` / ``group_offs``.

    When ``with_trans`` is False, only the single direction selected by ``axis``
    (1 -> rowwise, 0 -> colwise) is produced, returning
    ``(data, scale_inv, group_lens_padded, group_offs_padded)``.
    """
    mxfp4_support, reason = check_mxfp4_support()
    assert mxfp4_support, reason

    scaling_recipe = ScalingRecipe() if scaling_recipe is None else scaling_recipe

    if with_trans:
        scaling_recipe_for_trans = (
            ScalingRecipe() if scaling_recipe_for_trans is None else scaling_recipe_for_trans
        )
        assert not (
            scaling_recipe.shuffle_scale
            or scaling_recipe.shuffle_out
            or scaling_recipe_for_trans.shuffle_scale
            or scaling_recipe_for_trans.shuffle_out
        ), "Grouped MXFP4 dual quant does not support shuffle layouts."

        def _hip():
            return torch.ops.primus_turbo_cpp_extension.grouped_quantize_mxfp4_dual(
                x,
                group_lens,
                group_offs,
                out_dtype,
                scaling_recipe.use_2d_block,
                scaling_recipe.use_sr,
                scaling_recipe.use_rht,
                scaling_recipe_for_trans.use_2d_block,
                scaling_recipe_for_trans.use_sr,
                scaling_recipe_for_trans.use_rht,
                scale_rounding_mode,
            )

        # FlyDSL grouped dual quant (bit-exact for bf16, faster than the HIP dual) for
        # the per-block recipes it supports. bf16 upcasts via the top-16-bits shift, fp16
        # via a real fpext; SR is supported (unbiased, not bit-exact); 2d-block -> HIP.
        fly_ok = (
            not is_gfx1250()
            and not scaling_recipe.use_2d_block
            and not scaling_recipe_for_trans.use_2d_block
            and x.dtype in (torch.bfloat16, torch.float16)
        )
        if fly_ok:
            from primus_turbo.common.flydsl.quantization.mxfp4_grouped_quant import grouped_quant_mxfp4_raw

            (
                rowwise_out,
                rowwise_scale,
                colwise_out,
                colwise_scale,
                group_lens_padded_colwise,
                group_offs_padded_colwise,
            ) = grouped_quant_mxfp4_raw(
                x,
                group_lens,
                group_offs,
                out_dtype,
                scaling_recipe.use_rht,
                scaling_recipe_for_trans.use_rht,
                row_sr=scaling_recipe.use_sr,
                col_sr=scaling_recipe_for_trans.use_sr,
                scale_rounding_mode=scale_rounding_mode,
            )
            # Adapt the FlyDSL raw 6-tuple to main's 8-tuple dual contract: rowwise is
            # tight-M, so its padded layout equals the original group_lens / group_offs.
            return (
                rowwise_out,
                rowwise_scale,
                colwise_out,
                colwise_scale,
                group_lens,
                group_offs,
                group_lens_padded_colwise,
                group_offs_padded_colwise,
            )
        return _hip()
    else:
        assert axis in (0, 1), "The axis must be 0 (colwise) or 1 (rowwise) when with_trans is False."
        assert not (scaling_recipe.shuffle_scale or scaling_recipe.shuffle_out), (
            "Grouped MXFP4 single quant does not support shuffle layouts."
        )
        # Colwise reuses the FlyDSL dual (discarding rowwise) so the padded per-group M
        # layout is identical to grouped_quantize_fp4_with_trans' colwise -- the wgrad
        # consumes both under one group_offs_padded_colwise, and the HIP single op pads
        # to a different alignment. Same fly_ok gate as the dual path (bf16 + fp16).
        fly_ok = (
            not is_gfx1250()
            and axis == 0
            and not scaling_recipe.use_2d_block
            and x.dtype in (torch.bfloat16, torch.float16)
        )
        if fly_ok:
            from primus_turbo.common.flydsl.quantization.mxfp4_grouped_quant import grouped_quant_mxfp4_raw

            (_, _, colwise_out, colwise_scale, group_lens_padded, group_offs_padded) = (
                grouped_quant_mxfp4_raw(
                    x,
                    group_lens,
                    group_offs,
                    out_dtype,
                    False,  # row_rht unused: the rowwise operand is discarded here
                    scaling_recipe.use_rht,
                    col_sr=scaling_recipe.use_sr,  # rowwise discarded -> only col SR matters
                    scale_rounding_mode=scale_rounding_mode,
                )
            )
            return colwise_out, colwise_scale, group_lens_padded, group_offs_padded
        return torch.ops.primus_turbo_cpp_extension.grouped_quantize_mxfp4(
            x,
            group_lens,
            group_offs,
            out_dtype,
            axis,
            scaling_recipe.use_2d_block,
            scaling_recipe.use_sr,
            scaling_recipe.use_rht,
            scale_rounding_mode,
        )


# ---- MXFP8 rows and MXFP4 columns ----


_MXFP8_FP8_DTYPES = (torch.float8_e4m3fn, torch.float8_e5m2)


def check_mxfp8_mxfp4_dual_args(x: torch.Tensor, out_dtype: torch.dtype, scale_rounding_mode: int) -> None:
    """Argument checks of ``quantize_mxfp8_mxfp4_dual``; they do not look at the device, so they
    also run on CPU / fake tensors."""
    if x.ndim != 2:
        raise ValueError(f"The input tensor must be 2D but got {x.ndim}D.")
    if x.dtype not in (torch.bfloat16, torch.float16):
        raise ValueError(f"The input tensor must be bfloat16 or float16 but got {x.dtype}.")
    if out_dtype not in _MXFP8_FP8_DTYPES:
        raise ValueError(f"out_dtype must be float8_e4m3fn or float8_e5m2 but got {out_dtype}.")
    if scale_rounding_mode not in (0, 1, 2):
        raise ValueError(f"scale_rounding_mode must be 0, 1, or 2 but got {scale_rounding_mode}.")
    rows, cols = x.shape
    if rows == 0 or cols == 0:
        raise ValueError(f"The input tensor must not be empty, got shape {tuple(x.shape)}.")
    if cols % MXFP8_BLOCK_SIZE != 0:
        raise ValueError(
            f"The last dimension of the input must be divisible by {MXFP8_BLOCK_SIZE}, got {cols}."
        )
    if not x.is_contiguous():
        raise ValueError("The input tensor must be contiguous.")


def mxfp8_mxfp4_dual_shapes(
    rows: int, cols: int, row_shuffle_scale: bool, col_shuffle_scale: bool
) -> Tuple[Tuple[int, int], Tuple[int, int], Tuple[int, int], Tuple[int, int]]:
    """Output shapes ``(x_fp8, s_row, x_fp4_col, s_col)``; shuffled scales are padded to [256, 8] tiles as HIP does."""
    cols_pad = ceil_div(cols, MXFP8_PADDING_ALIGN_SIZE) * MXFP8_PADDING_ALIGN_SIZE
    rows_pad = ceil_div(rows, MXFP4_PADDING_ALIGN_SIZE) * MXFP4_PADDING_ALIGN_SIZE
    s_row = (
        (ceil_div(rows, 256) * 256, ceil_div(cols_pad // MXFP8_BLOCK_SIZE, 8) * 8)
        if row_shuffle_scale
        else (rows, cols_pad // MXFP8_BLOCK_SIZE)
    )
    s_col = (
        (ceil_div(cols, 256) * 256, ceil_div(rows_pad // MXFP4_BLOCK_SIZE, 8) * 8)
        if col_shuffle_scale
        else (cols, rows_pad // MXFP4_BLOCK_SIZE)
    )
    return (rows, cols_pad), s_row, (cols, rows_pad // 2), s_col


def _mxfp8_mxfp4_dual_unfused_reason(
    x: torch.Tensor,
    row_shuffle_scale: bool,
    row_shuffle_out: bool,
    col_shuffle_scale: bool,
    col_shuffle_out: bool,
) -> Optional[str]:
    """None when the one-read FlyDSL kernel can produce all four tensors: bf16 on gfx950, both dims multiples
    of 64 (the stock dual's tiling) and no shuffled (AITER-layout) output on either side. Otherwise why not."""
    if x.dtype != torch.bfloat16:
        return f"{x.dtype} input (the one-read kernel takes bfloat16)"
    if is_gfx1250():
        return "gfx1250 (the one-read kernel is gfx950 only)"
    if row_shuffle_scale or row_shuffle_out or col_shuffle_scale or col_shuffle_out:
        return "a shuffled (preshuffle) recipe"
    from primus_turbo.common.flydsl.quantization.mxfp4_quant_kernel import dual_eligible

    if not dual_eligible(x.shape[0], x.shape[1], ScalingRecipe(), ScalingRecipe()):
        return "dimensions that are not both multiples of 64"
    return None


def _mxfp8_mxfp4_dual_fused(
    x: torch.Tensor,
    out_dtype: torch.dtype,
    row_2d: bool,
    col_2d: bool,
    col_rht: bool,
    col_sr: bool,
    scale_rounding_mode: int,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    from primus_turbo.common.flydsl.quantization.mxfp4_quant_kernel import flydsl_mxfp8_mxfp4_dual_quant

    return flydsl_mxfp8_mxfp4_dual_quant(
        x,
        out_dtype,
        row_2d=row_2d,
        col_rht=col_rht,
        col_2d=col_2d,
        col_sr=col_sr,
        scale_rounding_mode=scale_rounding_mode,
    )


def quantize_mxfp8_mxfp4_dual(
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
    """MXFP8 row-wise + MXFP4 col-wise quantization of ``x[R, C]`` from one read.

    Returns ``(x_fp8 [R, C_pad], s_row, x_fp4_col [C, R_pad/2], s_col)``: byte-identical to
    ``quantize_mxfp8(x, out_dtype, 1, ...)`` and elements 2, 3 of ``quantize_mxfp4(x, ..., True, ...)``
    (the FP4 column copy; SR columns equal the FlyDSL dual's for the same seed). The fused FlyDSL kernel
    runs when eligible, otherwise those two calls do; both give the same bytes.
    """
    check_mxfp8_mxfp4_dual_args(x, out_dtype, scale_rounding_mode)
    if not x.is_cuda:  # an eager caller has no custom op's device_types="cuda" guard before this
        raise ValueError(f"The input tensor must be a CUDA tensor but got device {x.device}.")
    mxfp8_support, reason = check_mxfp8_support()
    assert mxfp8_support, reason
    mxfp4_support, reason = check_mxfp4_support()
    assert mxfp4_support, reason

    unfused = _mxfp8_mxfp4_dual_unfused_reason(
        x, row_shuffle_scale, row_shuffle_out, col_shuffle_scale, col_shuffle_out
    )
    if unfused is None:
        return _mxfp8_mxfp4_dual_fused(x, out_dtype, row_2d, col_2d, col_rht, col_sr, scale_rounding_mode)
    # Once per shape and reason, so a caller can see that this input reads x twice (two quantizer calls).
    logger.info(
        f"quantize_fp8_with_fp4_trans: x {tuple(x.shape)} runs two quantizer calls, not the one-read kernel: "
        f"{unfused}",
        once=True,
    )

    col_recipe = ScalingRecipe(
        use_2d_block=col_2d,
        use_sr=col_sr,
        use_rht=col_rht,
        shuffle_scale=col_shuffle_scale,
        shuffle_out=col_shuffle_out,
    )
    row_recipe = ScalingRecipe(
        use_2d_block=row_2d, shuffle_scale=row_shuffle_scale, shuffle_out=row_shuffle_out
    )
    x_fp8, s_row = quantize_mxfp8(x, out_dtype, 1, False, row_recipe)
    if col_sr:
        # The dual call, whose column random draws are the ones quantize_fp4_with_trans makes
        _, _, x_fp4_col, s_col = quantize_mxfp4(
            x,
            float4_e2m1fn_x2,
            None,
            True,
            ScalingRecipe(),
            col_recipe,
            scale_rounding_mode,
        )
    else:
        # The column copy alone ([C, R_pad / 2], as the dual writes it), without the FP4 row copy the dual would
        # also make and this op would drop
        x_fp4_col, s_col = quantize_mxfp4(
            x, float4_e2m1fn_x2, 0, False, col_recipe, None, scale_rounding_mode
        )
    return x_fp8, s_row, x_fp4_col, s_col
