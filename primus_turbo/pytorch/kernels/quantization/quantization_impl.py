###############################################################################
# Copyright (c) 2025, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

from typing import Optional, Tuple, Union

import torch
import triton

from primus_turbo.flydsl.quantization.mxfp8_quant_flydsl import (
    grouped_quant_mxfp8_raw,
    quant_mxfp8_raw,
    quant_mxfp8_raw_batched,
)
from primus_turbo.pytorch.core.low_precision import (
    MXFP4_BLOCK_SIZE,
    MXFP4_PADDING_ALIGN_SIZE,
    MXFP8_BLOCK_SIZE,
    MXFP8_PADDING_ALIGN_SIZE,
    ScalingRecipe,
    check_mxfp4_support,
    check_mxfp8_support,
    float4_e2m1fn_x2,
)
from primus_turbo.pytorch.core.utils import is_gfx1250
from primus_turbo.triton.quantization.quant_blockwise import (
    dequant_fp8_blockwise_for_weight_kernel,
    dequant_fp8_blockwise_kernel,
    quant_fp8_blockwise_dual_kernel,
    quant_fp8_blockwise_for_weight_kernel,
    quant_fp8_blockwise_kernel,
    quant_fp8_blockwise_segment_m_row_col_kernel,
)


def ceil_div(a, b):
    return (a + b - 1) // b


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
    from primus_turbo.flydsl.quantization.gfx1250 import mxfp8_quant_kernel as Q

    return Q, Q.SHUF_ROW * row.shuffle_out | Q.SHUF_COL * col.shuffle_out


def _gfx1250_unshuffle_mxfp8(x: torch.Tensor, scale_inv: torch.Tensor, recipe: Optional[ScalingRecipe]):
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


@torch.library.custom_op("primus_turbo::quant_fp8_blockwise_impl", mutates_args=())
def quant_fp8_blockwise_impl(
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
    scales_shape = (M, triton.cdiv(N, block_size)) if axis == 1 else (triton.cdiv(M, block_size), N)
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


@quant_fp8_blockwise_dual_impl.register_fake
def quant_fp8_blockwise_dual_impl_meta(
    x: torch.Tensor,
    dtype: torch.dtype,
    block_size: int = 128,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    assert x.dim() == 2, "Input must be 2D"
    M, N = x.shape
    row_scales_shape = (M, triton.cdiv(N, block_size))
    col_scales_shape = (triton.cdiv(M, block_size), N)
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
        (B, ceil_div(M, block_size), ceil_div(N, block_size)),
        dtype=torch.float32,
        device=w.device,
    )
    if ori_dims == 2:
        w_fp8 = w_fp8.squeeze(0)
        w_scales = w_scales.squeeze(0)
    return w_fp8, w_scales


@torch.library.custom_op("primus_turbo::quant_fp8_blockwise_segment_m_row_col_impl", mutates_args=())
def quant_fp8_blockwise_segment_m_row_col_impl(
    x: torch.Tensor,
    dtype: torch.dtype,
    block_size: int,
    group_lens: torch.Tensor,
    group_offs: torch.Tensor,
    gemm_other_dim: Optional[int] = None,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Fused row + segment-padded col quant of a grouped tensor in one pass.

    A single bf16 read of `x` produces the row-wise scaled tensor (fwd/dgrad GEMM)
    and the segment-padded col-wise scaled tensor (variable-K wgrad). Row scales are
    pshuffled [N_blocks, M] to match the persistent GEMM's coalesced scale reads.

    Dispatches to the HIP fast path when the surrounding GEMM is small enough that its
    lower host overhead wins; otherwise launches the Triton kernel. Pass `gemm_other_dim`
    (the GEMM dim not visible from x.shape) to enable the dispatch; default = Triton.

    Registered as ``torch.library.custom_op`` (opaque to inductor) to sidestep the AMD
    MI300 / Triton 3.7 ``identify_mutated_tensors`` DCE bug, matching the other blockwise
    quant impls.

    Returns: (x_fp8_row [M,N], x_fp8_col_padded [M_padded_max,N],
              x_scales_row [N_blocks,M], x_scales_col_padded [M_padded_blocks,N],
              var_k_group_lens [B], var_k_group_offs [B+1]).
    """
    assert x.is_contiguous() and x.dim() == 2
    # HIP fast path: only when the C++ op is built and block_size == 128 (its
    # only supported size); otherwise fall through to the Triton kernel below.
    # HIP wins on small surrounding GEMMs (single C++ call → low host overhead) but
    # loses on big ones (vreg pressure → 1 block/CU bottlenecks the next GEMM), so it
    # is gated by a GEMM-FLOPs threshold. TODO: this empirical threshold (calibrated
    # across LFM2 / Qwen3 / DeepSeek-V3 / GPT-OSS BLOCKWISE shapes) is a heuristic —
    # replace with a principled cost model / autotune signal when available.
    hip_gemm_flops_threshold = 70_000_000_000
    if (
        gemm_other_dim is not None
        and block_size == 128
        and hasattr(torch.ops.primus_turbo_cpp_extension, "quantize_fp8_blockwise_segment_m_row_col")
    ):
        gemm_flops = x.size(0) * x.size(1) * gemm_other_dim
        if gemm_flops <= hip_gemm_flops_threshold:
            return torch.ops.primus_turbo_cpp_extension.quantize_fp8_blockwise_segment_m_row_col(
                x, dtype, block_size, group_lens, group_offs
            )

    M, N = x.shape
    num_groups = group_lens.size(0)
    # Segment-padded group offsets (each segment rounded up to block_size). Only the
    # Triton fallback (large GEMMs) reaches here, where this host cost is negligible;
    # the HIP fast path computes them in-kernel.
    var_k_group_lens = ((group_lens + block_size - 1) // block_size) * block_size
    var_k_group_offs = torch.zeros(num_groups + 1, dtype=torch.int64, device=x.device)
    var_k_group_offs[1:] = torch.cumsum(var_k_group_lens, dim=0)
    M_padded_max = M + num_groups * block_size
    # Kernel mask-writes cover all positions read downstream; skip zero-init.
    # x_scales_row in pshuffled [N_blocks, M] matches the fwd GEMM scale order.
    x_fp8_row = torch.empty((M, N), dtype=dtype, device=x.device)
    x_fp8_col_padded = torch.empty((M_padded_max, N), dtype=dtype, device=x.device)
    x_scales_row = torch.empty((triton.cdiv(N, block_size), M), dtype=torch.float32, device=x.device)
    x_scales_col_padded = torch.empty(
        (triton.cdiv(M_padded_max, block_size), N), dtype=torch.float32, device=x.device
    )
    grid = (triton.cdiv(M_padded_max, block_size), triton.cdiv(N, block_size))
    quant_fp8_blockwise_segment_m_row_col_kernel[grid](
        x,
        x_fp8_row,
        x_fp8_col_padded,
        x_scales_row,
        x_scales_col_padded,
        group_offs,
        var_k_group_offs,
        M,
        N,
        num_groups,
        block_size,
        torch.finfo(dtype).max,
    )
    return (
        x_fp8_row,
        x_fp8_col_padded,
        x_scales_row,
        x_scales_col_padded,
        var_k_group_lens,
        var_k_group_offs,
    )


@quant_fp8_blockwise_segment_m_row_col_impl.register_fake
def quant_fp8_blockwise_segment_m_row_col_impl_meta(
    x: torch.Tensor,
    dtype: torch.dtype,
    block_size: int,
    group_lens: torch.Tensor,
    group_offs: torch.Tensor,
    gemm_other_dim: Optional[int] = None,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    M, N = x.shape
    num_groups = group_lens.size(0)
    M_padded_max = M + num_groups * block_size
    return (
        torch.empty((M, N), dtype=dtype, device=x.device),
        torch.empty((M_padded_max, N), dtype=dtype, device=x.device),
        torch.empty((triton.cdiv(N, block_size), M), dtype=torch.float32, device=x.device),
        torch.empty((triton.cdiv(M_padded_max, block_size), N), dtype=torch.float32, device=x.device),
        torch.empty(num_groups, dtype=torch.int64, device=x.device),
        torch.empty(num_groups + 1, dtype=torch.int64, device=x.device),
    )


# The fp8 formats the FlyDSL MXFP8 dual writes: it encodes anything other than e5m2 as OCP e4m3, so a fnuz dtype
# would be written in the wrong format.
_MXFP8_DUAL_FLYDSL_OUT_DTYPES = (torch.float8_e4m3fn, torch.float8_e5m2)


def _check_mxfp8_dual_flydsl_operands(x, out_dtype):
    """Raises ``ValueError`` for operands ``quantize_mxfp8_dual_flydsl_impl`` does not take (in the op and its fake)."""
    if torch.cuda.is_available() and is_gfx1250():  # the fake also runs on hosts without a GPU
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
    if x.device.type not in ("cuda", "meta"):  # meta: the fake called on meta tensors
        raise ValueError(f"quantize_mxfp8_dual_flydsl_impl: x must be on a GPU, got device {x.device}")
    if not x.is_contiguous():  # the caller makes the copy, so a traced graph shows it
        raise ValueError("quantize_mxfp8_dual_flydsl_impl: x must be contiguous")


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
    _check_mxfp8_dual_flydsl_operands(x, out_dtype)
    return _quantize_mxfp8_dual_flydsl_eager(x, out_dtype, row_use_2d_block, col_use_2d_block)


@quantize_mxfp8_dual_flydsl_impl.register_fake
def _quantize_mxfp8_dual_flydsl_fake(x, out_dtype, row_use_2d_block, col_use_2d_block):
    _check_mxfp8_dual_flydsl_operands(x, out_dtype)
    *lead, m, k = x.shape
    mp, kp = (m + 127) // 128 * 128, (k + 127) // 128 * 128
    e8m0 = torch.float8_e8m0fnu
    return (
        x.new_empty((*lead, m, kp), dtype=out_dtype),
        x.new_empty((*lead, m, kp // MXFP8_BLOCK_SIZE), dtype=e8m0),
        x.new_empty((*lead, k, mp), dtype=out_dtype),
        x.new_empty((*lead, k, mp // MXFP8_BLOCK_SIZE), dtype=e8m0),
    )


def _quantize_mxfp8_dual_flydsl_eager(x, out_dtype, row_2d, col_2d):
    x = x.contiguous()
    if x.ndim == 3:
        return quant_mxfp8_raw_batched(x, out_dtype, row_2d=row_2d, col_2d=col_2d)
    return quant_mxfp8_raw(x, out_dtype, row_2d=row_2d, col_2d=col_2d)


def quantize_mxfp8_impl(
    x: torch.Tensor,
    out_dtype: torch.dtype,
    axis: Union[int, None],
    block_size: int,
    with_trans: bool = False,
    scaling_recipe: Optional[ScalingRecipe] = None,
    scaling_recipe_for_trans: Optional[ScalingRecipe] = None,
) -> Union[Tuple[torch.Tensor, torch.Tensor], Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]]:
    # NOTE: quantize fp8 kernel use the ISA which only available on cdna4.
    mxfp8_support, reason = check_mxfp8_support()
    assert mxfp8_support, reason

    assert block_size == MXFP8_BLOCK_SIZE, f"The block size must be {MXFP8_BLOCK_SIZE} for MXFP8 quantization"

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
            if torch.compiler.is_compiling():
                # the registered op, so torch.compile traces through the FlyDSL launch
                return quantize_mxfp8_dual_flydsl_impl(x.contiguous(), out_dtype, row_2d, col_2d)
            return _quantize_mxfp8_dual_flydsl_eager(x, out_dtype, row_2d, col_2d)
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


def grouped_quantize_mxfp8_impl(
    x: torch.Tensor,
    out_dtype: torch.dtype,
    axis: Optional[int],
    block_size: int,
    group_lens: torch.Tensor,
    group_offs: torch.Tensor,
    with_trans: bool = False,
    scaling_recipe: Optional[ScalingRecipe] = None,
    scaling_recipe_for_trans: Optional[ScalingRecipe] = None,
    dest2src: Optional[torch.Tensor] = None,
    permuted_probs: Optional[torch.Tensor] = None,
    total_m: Optional[int] = None,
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

    ``dest2src`` (the routing/permute -> MXFP8 fusion seam, as in
    :func:`grouped_quantize_mxfp4_impl`): ``x`` is then the pre-permutation source
    and destination row ``d`` is ``x[dest2src[d]]`` (zero where ``permuted_probs`` is
    exactly 0); needs ``with_trans`` and ``total_m``. gfx1250's MX GEMM layout (see
    ``_gfx1250_mxfp8``) gathers inside the quantizer; otherwise the gather is materialized first.
    """
    mxfp8_support, reason = check_mxfp8_support()
    assert mxfp8_support, reason

    assert block_size == MXFP8_BLOCK_SIZE, f"The block size must be {MXFP8_BLOCK_SIZE} for MXFP8 quantization"

    scaling_recipe = ScalingRecipe() if scaling_recipe is None else scaling_recipe

    recipe_t = (scaling_recipe_for_trans or ScalingRecipe()) if with_trans else scaling_recipe
    blocks_1d = not (scaling_recipe.use_2d_block or recipe_t.use_2d_block)
    q1250 = _gfx1250_mxfp8(x, out_dtype, scaling_recipe, recipe_t, blocks_1d)
    if q1250 is not None:
        Q, lay = q1250
        if dest2src is not None:
            assert with_trans and total_m is not None, (
                "a gathered quantization is the dual one, given total_m"
            )
            return Q.grouped_gather_quant_mxfp8(
                x, dest2src, group_lens, group_offs, permuted_probs, out_dtype, total_m, lay
            )
        rows, cols = with_trans or axis == 1, with_trans or axis == 0
        assert rows or cols, "The axis must be 0 or 1 when with_trans is False."
        out = Q.grouped_quant_mxfp8(x, group_lens, group_offs, out_dtype, rows, cols, lay)
        if with_trans:
            return out
        return (out[0], out[1], out[4], out[5]) if rows else (out[2], out[3], out[6], out[7])
    if dest2src is not None:
        assert total_m is not None, "a gathered quantization needs total_m"
        probs = None if permuted_probs is None else permuted_probs[:total_m]
        x = _materialize_gathered_activation(x, dest2src[:total_m], probs)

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


def _mxfp4_gather_xcd(hidden: int, bk: int = 128) -> Tuple[int, int]:
    """Band-cyclic ``(num_xcd, xcd_blk)`` for the fused permute+quant gather kernel.

    Assign four destination-block runs to each XCD in a band-cyclic layout.
    Column tiles for a destination block reuse source rows on the same XCD.
    This geometry is selected for the tested gfx950 GPT-OSS workload; other
    hidden sizes and token distributions need independent performance validation.
    """
    n_pad = (hidden + 127) // 128 * 128
    nbk = (n_pad + bk - 1) // bk
    return 4, 4 * nbk


def _materialize_gathered_activation(
    x: torch.Tensor, dest2src: torch.Tensor, permuted_probs: Optional[torch.Tensor]
) -> torch.Tensor:
    """Fail-closed fallback for the routing/permute -> MXFP4 fusion.

    Used only when a gather is requested (``dest2src`` given) but the fused
    kernel's ``fly_ok`` gate is False for this call's recipe/dtype (e.g. a 2D
    block-scaled recipe, or gfx1250): materializes the real permutation via an
    explicit gather (and the same prob==0 zero rule ``_permute_kernel``/the
    fused kernel apply) instead of ever quantizing an ungathered source under
    the destination-shaped name ``x``.
    """
    gathered = x.index_select(0, dest2src.to(torch.int64))
    if permuted_probs is not None:
        zero_rows = permuted_probs == 0
        if bool(zero_rows.any()):
            gathered = gathered.clone()
            gathered[zero_rows] = 0
    return gathered


def grouped_quantize_mxfp4_impl(
    x: torch.Tensor,
    out_dtype: torch.dtype,
    axis: Optional[int],
    block_size: int,
    group_lens: torch.Tensor,
    group_offs: torch.Tensor,
    with_trans: bool = False,
    scaling_recipe: Optional[ScalingRecipe] = None,
    scaling_recipe_for_trans: Optional[ScalingRecipe] = None,
    scale_rounding_mode: int = 0,
    dest2src: Optional[torch.Tensor] = None,
    permuted_probs: Optional[torch.Tensor] = None,
    total_m: Optional[int] = None,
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
    :func:`grouped_quantize_mxfp8_impl`. Rowwise is tight-M, so its padded
    layout equals the original ``group_lens`` / ``group_offs``.

    When ``with_trans`` is False, only the single direction selected by ``axis``
    (1 -> rowwise, 0 -> colwise) is produced, returning
    ``(data, scale_inv, group_lens_padded, group_offs_padded)``.

    ``dest2src`` (the routing/permute -> MXFP4 fusion seam): when given, ``x``
    is instead the PRE-permutation SOURCE activation and the fused kernel gathers
    row ``dest2src[row]`` per destination row, so the caller never has to
    materialize the separately-permuted ``[total_m, N]`` buffer. Requires
    ``with_trans``; ``total_m`` (the permuted row count) must be given alongside
    it. ``permuted_probs`` is optional and, when given, zero-fills a destination
    row whose prob is exactly 0.0 (the routing_map padding rule
    ``_permute_kernel`` applies) instead of gathering it. Falls back to
    materializing the real gather (never quantizing the ungathered source) when
    the fused kernel can't take this call's recipe/dtype.
    """
    mxfp4_support, reason = check_mxfp4_support()
    assert mxfp4_support, reason

    assert block_size == MXFP4_BLOCK_SIZE, f"The block size must be {MXFP4_BLOCK_SIZE} for MXFP4 quantization"
    assert dest2src is None or with_trans, (
        "dest2src (gather fusion) is only wired for the with_trans dual path"
    )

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
            from primus_turbo.flydsl.quantization.mxfp4_grouped_quant import grouped_quant_mxfp4_raw

            gather_kwargs = {}
            if dest2src is not None:
                assert total_m is not None, "total_m is required alongside dest2src"
                num_xcd, xcd_blk = _mxfp4_gather_xcd(x.shape[-1])
                gather_kwargs = dict(
                    d2s=dest2src,
                    pp=permuted_probs,
                    total_M=total_m,
                    nt_load=False,  # a destination row's source row repeats across its
                    # top-k experts, so (unlike the non-gather read) it IS re-read within
                    # the kernel's own lifetime -- nt would evict that reuse for nothing.
                    nt_store=True,
                    num_xcd=num_xcd,
                    xcd_blk=xcd_blk,
                )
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
                **gather_kwargs,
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
        if dest2src is not None:
            # Fail-closed: the fused kernel can't take this call's recipe/dtype (e.g. a
            # 2D block-scaled recipe, or gfx1250) -- gather for real so `x` below is a
            # genuine already-permuted activation, never the ungathered source.
            x = _materialize_gathered_activation(x, dest2src, permuted_probs)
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
            from primus_turbo.flydsl.quantization.mxfp4_grouped_quant import grouped_quant_mxfp4_raw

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


def dequantize_mxfp8_impl(
    x: torch.Tensor,
    out_dtype: torch.dtype,
    axis: int,
    block_size: int,
    scale_inv: torch.Tensor,
    scaling_recipe: Optional[ScalingRecipe] = None,
) -> torch.Tensor:
    x, scale_inv = _gfx1250_unshuffle_mxfp8(x, scale_inv, scaling_recipe)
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
    x, scale_inv = _gfx1250_unshuffle_mxfp8(x, scale_inv, scaling_recipe)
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


def _mxfp4_dual_extents(R, C):
    """(CP, RP, DP) of the FlyDSL MXFP4 dual quantize of an [R, C] input: CP / RP the 128-padded C / R the scales and
    the column output cover, DP the row output's pitch (C padded to the 256-column tile)."""
    return (C + 127) // 128 * 128, (R + 127) // 128 * 128, (C + 255) // 256 * 256


def _check_mxfp4_dual_flydsl_operands(x, out_dtype):
    """Raises ``ValueError`` for operands ``quantize_mxfp4_dual_flydsl_impl`` does not take (in the op and its fake)."""
    if torch.cuda.is_available() and is_gfx1250():  # the fake also runs on hosts without a GPU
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
    if x.device.type not in ("cuda", "meta"):  # meta: the fake called on meta tensors
        raise ValueError(f"quantize_mxfp4_dual_flydsl_impl: x must be on a GPU, got device {x.device}")
    if not x.is_contiguous():  # the caller makes the copy, so a traced graph shows it
        raise ValueError("quantize_mxfp4_dual_flydsl_impl: x must be contiguous")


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
    the extents of ``_mxfp4_dual_extents``. The row output is the whole row-pitched buffer: the caller takes its first
    CP / 2 columns, the view the eager path returns. The recipe fields the FlyDSL dual reads come as plain arguments
    (Inductor does not lower an opaque ``ScalingRecipe`` argument of a custom op); stochastic rounding is not taken
    (its seed is host state drawn per call) and shuffled recipes keep the HIP path.
    """
    from primus_turbo.flydsl.quantization.mxfp4_quant_kernel import flydsl_dual_quant

    _check_mxfp4_dual_flydsl_operands(x, out_dtype)
    R, C = x.shape
    CP, RP, DP = _mxfp4_dual_extents(R, C)
    row, row_scale, col, col_scale = flydsl_dual_quant(
        x,
        out_dtype,
        row_use_rht,
        col_use_rht,
        row_2d=row_use_2d_block,
        col_2d=col_use_2d_block,
        scale_rounding_mode=scale_rounding_mode,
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
    _check_mxfp4_dual_flydsl_operands(x, out_dtype)
    R, C = x.shape
    CP, RP, DP = _mxfp4_dual_extents(R, C)
    e8m0 = torch.float8_e8m0fnu
    return (
        x.new_empty((R, DP // 2), dtype=out_dtype),
        x.new_empty((R, CP // 32), dtype=e8m0),
        x.new_empty((C, RP // 2), dtype=out_dtype),
        x.new_empty((C, RP // 32), dtype=e8m0),
    )


def quantize_mxfp4_impl(
    x: torch.Tensor,
    out_dtype: torch.dtype,
    axis: Union[int, None],
    block_size: int,
    with_trans: bool = False,
    scaling_recipe: Optional[ScalingRecipe] = None,
    scaling_recipe_for_trans: Optional[ScalingRecipe] = None,
    scale_rounding_mode: int = 0,
) -> Union[Tuple[torch.Tensor, torch.Tensor], Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]]:
    # NOTE: quantize fp4 kernel use the ISA which only available on cdna4.
    mxfp4_support, reason = check_mxfp4_support()
    assert mxfp4_support, reason

    assert block_size == MXFP4_BLOCK_SIZE, f"The block size must be {MXFP4_BLOCK_SIZE} for MXFP4 quantization"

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
            from primus_turbo.flydsl.quantization.mxfp4_quant_kernel import (
                dual3_eligible,
                dual_eligible,
                flydsl_dual_quant,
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
                if torch.compiler.is_compiling() and not (
                    scaling_recipe.use_sr or scaling_recipe_for_trans.use_sr
                ):
                    # the registered op, so torch.compile traces through the FlyDSL launch; it returns the row
                    # output's whole pitched buffer, sliced here to the view the eager call returns
                    row_full, row_scale, col, col_scale = quantize_mxfp4_dual_flydsl_impl(
                        x.contiguous(),
                        out_dtype,
                        scaling_recipe.use_rht,
                        scaling_recipe_for_trans.use_rht,
                        scaling_recipe.use_2d_block,
                        scaling_recipe_for_trans.use_2d_block,
                        scale_rounding_mode,
                    )
                    CP = _mxfp4_dual_extents(x.shape[0], x.shape[1])[0]
                    return row_full[:, : CP // 2], row_scale, col, col_scale
                return flydsl_dual_quant(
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


# The HIP MXFP4 quantizers index their input with ``int`` (``input[row * N + col]``), so they are valid up to
# 2**31 elements (the largest index is 2**31 - 1). The guard stays conservative and also refuses exactly
# 2**31. The FlyDSL dual re-bases its buffer descriptors in int64 per tile.
_HIP_MXFP4_MAX_ELEMS = 1 << 31

_MXFP8_FP8_DTYPES = (torch.float8_e4m3fn, torch.float8_e5m2)


def _check_mxfp8_mxfp4_dual_args(x: torch.Tensor, out_dtype: torch.dtype, scale_rounding_mode: int) -> None:
    """Argument checks of ``quantize_mxfp8_mxfp4_dual_impl``; they do not look at the device, so they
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


def _mxfp8_mxfp4_dual_shapes(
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


def _mxfp8_mxfp4_dual_fused_eligible(
    x: torch.Tensor,
    row_shuffle_scale: bool,
    row_shuffle_out: bool,
    col_shuffle_scale: bool,
    col_shuffle_out: bool,
) -> bool:
    """True when the one-read FlyDSL kernel can produce all four tensors: bf16 on gfx950, both dims multiples
    of 64 (the stock dual's tiling) and no shuffled (AITER-layout) output on either side."""
    if (
        x.dtype != torch.bfloat16
        or is_gfx1250()
        or row_shuffle_scale
        or row_shuffle_out
        or col_shuffle_scale
        or col_shuffle_out
    ):
        return False
    # The stock module itself, not the ``mxfp4_quant_kernel`` selector: ``FLUX_*`` settings must not swap the kernel.
    from primus_turbo.flydsl.quantization.mxfp4_quant_kernel_stock import dual_eligible

    return dual_eligible(x.shape[0], x.shape[1], ScalingRecipe(), ScalingRecipe())


def _mxfp8_mxfp4_dual_fused(
    x: torch.Tensor,
    out_dtype: torch.dtype,
    row_2d: bool,
    col_2d: bool,
    col_rht: bool,
    col_sr: bool,
    scale_rounding_mode: int,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    from primus_turbo.flydsl.quantization.mxfp4_quant_kernel_stock import flydsl_mxfp8_mxfp4_dual_quant

    return flydsl_mxfp8_mxfp4_dual_quant(
        x,
        out_dtype,
        row_2d=row_2d,
        col_rht=col_rht,
        col_2d=col_2d,
        col_sr=col_sr,
        scale_rounding_mode=scale_rounding_mode,
    )


def quantize_mxfp8_mxfp4_dual_eager(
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
    ``quantize_mxfp8_impl(x, out_dtype, 1, ...)`` and elements 2, 3 of ``quantize_mxfp4_impl(x, ..., True, ...)``
    (the FP4 column copy; SR columns equal the FlyDSL dual's for the same seed). The fused FlyDSL kernel
    runs when eligible, otherwise those two calls do; both give the same bytes.
    """
    _check_mxfp8_mxfp4_dual_args(x, out_dtype, scale_rounding_mode)
    if not x.is_cuda:  # the eager entry skips the custom op's device_types="cuda" guard
        raise ValueError(f"The input tensor must be a CUDA tensor but got device {x.device}.")
    mxfp8_support, reason = check_mxfp8_support()
    assert mxfp8_support, reason
    mxfp4_support, reason = check_mxfp4_support()
    assert mxfp4_support, reason

    if _mxfp8_mxfp4_dual_fused_eligible(
        x, row_shuffle_scale, row_shuffle_out, col_shuffle_scale, col_shuffle_out
    ):
        return _mxfp8_mxfp4_dual_fused(x, out_dtype, row_2d, col_2d, col_rht, col_sr, scale_rounding_mode)

    col_recipe = ScalingRecipe(
        use_2d_block=col_2d,
        use_sr=col_sr,
        use_rht=col_rht,
        shuffle_scale=col_shuffle_scale,
        shuffle_out=col_shuffle_out,
    )
    if x.numel() >= _HIP_MXFP4_MAX_ELEMS and not _mxfp4_dual_uses_flydsl(x, col_recipe):
        raise ValueError(
            f"quantize_fp8_with_fp4_trans: a {tuple(x.shape)} input has {x.numel()} elements and its FP4 "
            f"column copy would run the HIP MXFP4 kernel, which indexes the input with int32 (only "
            f"inputs below {_HIP_MXFP4_MAX_ELEMS} elements are accepted). Split the input into smaller pieces "
            "(each below 2**31 elements) and call the function on each piece."
        )
    row_recipe = ScalingRecipe(
        use_2d_block=row_2d, shuffle_scale=row_shuffle_scale, shuffle_out=row_shuffle_out
    )
    x_fp8, s_row = quantize_mxfp8_impl(x, out_dtype, 1, MXFP8_BLOCK_SIZE, False, row_recipe)
    _, _, x_fp4_col, s_col = quantize_mxfp4_impl(
        x, float4_e2m1fn_x2, None, MXFP4_BLOCK_SIZE, True, ScalingRecipe(), col_recipe, scale_rounding_mode
    )
    return x_fp8, s_row, x_fp4_col, s_col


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
    """The custom-op form of :func:`quantize_mxfp8_mxfp4_dual_eager` (for ``torch.compile`` and fake tracing)."""
    return quantize_mxfp8_mxfp4_dual_eager(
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


def _mxfp4_dual_uses_flydsl(x: torch.Tensor, col_recipe: ScalingRecipe) -> bool:
    """True when ``quantize_mxfp4_impl(x, with_trans=True)`` takes the FlyDSL dual (else it runs HIP)."""
    if x.dtype != torch.bfloat16 or is_gfx1250():
        return False
    from primus_turbo.flydsl.quantization.mxfp4_quant_kernel import dual_eligible

    return dual_eligible(x.shape[0], x.shape[1], ScalingRecipe(), col_recipe)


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
    _check_mxfp8_mxfp4_dual_args(x, out_dtype, scale_rounding_mode)
    rows, cols = x.shape
    q8, s8, q4, s4 = _mxfp8_mxfp4_dual_shapes(rows, cols, row_shuffle_scale, col_shuffle_scale)
    return (
        x.new_empty(q8, dtype=out_dtype),
        x.new_empty(s8, dtype=torch.float8_e8m0fnu),
        x.new_empty(q4, dtype=torch.float4_e2m1fn_x2),
        x.new_empty(s4, dtype=torch.float8_e8m0fnu),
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
