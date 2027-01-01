###############################################################################
# Copyright (c) 2025, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

from typing import Optional, Tuple

import torch
from torch._subclasses.fake_tensor import is_fake

from primus_turbo.pytorch.core.low_precision import (
    MXFP4_BLOCK_SIZE,
    MXFP8_BLOCK_SIZE,
    ScalingGranularity,
    ScalingRecipe,
    float4_e2m1fn_x2,
)
from primus_turbo.pytorch.core.utils import is_gfx1250
from primus_turbo.pytorch.kernels.quantization.quantization_impl import (
    _check_mxfp8_mxfp4_dual_args,
    dequant_fp8_blockwise_for_weight_impl,
    dequant_fp8_blockwise_impl,
    dequantize_fp8_rowwise_impl,
    dequantize_fp8_tensorwise_impl,
    dequantize_mxfp4_impl,
    dequantize_mxfp8_impl,
    grouped_dequantize_mxfp8_impl,
    grouped_quantize_mxfp4_impl,
    grouped_quantize_mxfp8_impl,
    quant_fp8_blockwise_dual_impl,
    quant_fp8_blockwise_for_weight_impl,
    quant_fp8_blockwise_impl,
    quantize_fp8_rowwise_impl,
    quantize_fp8_tensorwise_pad_impl,
    quantize_mxfp4_impl,
    quantize_mxfp8_impl,
    quantize_mxfp8_mxfp4_dual_eager,
    quantize_mxfp8_mxfp4_dual_impl,
)
from primus_turbo.pytorch.ops.moe_gather import lookup_permuted_activation_seam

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
        its reciprocal, 0-d whatever the shape of ``scale``. For callers that keep scales across
        steps (delayed scaling).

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
               (column copy) ask for its MX GEMM layout (``quantization_impl._gfx1250_mxfp8``);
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

        return grouped_quantize_mxfp8_impl(
            x,
            out_dtype,
            axis,
            block_size,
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
    dest2src: Optional[torch.Tensor] = None,
    permuted_probs: Optional[torch.Tensor] = None,
    total_m: Optional[int] = None,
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

    ``dest2src`` / ``permuted_probs`` / ``total_m``: the routing/permute -> MXFP8 fusion
    handoff, with the same contract as :func:`grouped_quantize_fp4_with_trans` (``x`` is
    then the pre-permutation source); the side table is looked up on gfx1250 only, where
    the MXFP8 consumer of the handoff runs.
    Returns (q_row, s_row, q_col, s_col, lens_row, offs_row, lens_col, offs_col): rows padded
    to 32 per group, columns to 128; gfx1250's layout as in :func:`quantize_fp8_with_trans`.
    """
    if dest2src is None and granularity == ScalingGranularity.MX_BLOCKWISE and is_gfx1250():
        _seam = lookup_permuted_activation_seam(x)
        if _seam is not None:
            total_m = int(x.shape[0])
            x, dest2src, permuted_probs = _seam
    if granularity == ScalingGranularity.MX_BLOCKWISE:
        assert block_size == MXFP8_BLOCK_SIZE, (
            f"The block size must be {MXFP8_BLOCK_SIZE} for MXFP8 quantization"
        )

        return grouped_quantize_mxfp8_impl(
            x,
            out_dtype,
            None,
            block_size,
            group_lens,
            group_offs,
            True,
            scaling_recipe,
            scaling_recipe_for_trans,
            dest2src=dest2src,
            permuted_probs=permuted_probs,
            total_m=total_m,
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

        return grouped_quantize_mxfp4_impl(
            x,
            out_dtype,
            axis,
            block_size,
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
    dest2src: Optional[torch.Tensor] = None,
    permuted_probs: Optional[torch.Tensor] = None,
    total_m: Optional[int] = None,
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

    ``dest2src`` (the routing/permute -> MXFP4 fusion handoff): when given, ``x`` is instead
    the PRE-permutation source activation, gathered internally as row
    ``dest2src[row]`` per destination row -- the caller never has to materialize
    the separately-permuted ``[total_m, N]`` buffer. ``total_m`` (the permuted row
    count) is then required, and ``permuted_probs`` may be given to zero-fill a
    destination row whose prob is exactly 0.0 (the routing_map padding rule).

    If ``dest2src`` is not given, ``x`` is checked against the same fusion's
    side table (see :func:`primus_turbo.pytorch.ops.moe_gather.register_permuted_activation_seam`): a
    permute that skipped materializing its output (because nothing between it
    and here reads that buffer's bytes) registers the real seam there instead.
    A hit transparently resolves to the same gather this function would do had
    the caller passed ``dest2src`` explicitly, so any existing caller of this
    function -- including one that still calls a permute op and this function
    as two separate, unrelated-looking steps -- keeps getting a correct result
    without needing to know the fusion exists. A miss leaves ``x`` untouched.
    """
    assert out_dtype == float4_e2m1fn_x2, "The out_dtype must be float4_e2m1fn_x2 for MXFP4 quantization"
    if dest2src is None:
        _seam = lookup_permuted_activation_seam(x)
        if _seam is not None:
            total_m = int(x.shape[0])
            x, dest2src, permuted_probs = _seam
    if granularity == ScalingGranularity.MX_BLOCKWISE:
        assert block_size == MXFP4_BLOCK_SIZE, (
            f"The block size must be {MXFP4_BLOCK_SIZE} for MXFP4 quantization"
        )
        assert x.ndim == 2, "grouped MXFP4 quantize expects a 2D packed-M tensor"

        return grouped_quantize_mxfp4_impl(
            x,
            out_dtype,
            None,
            block_size,
            group_lens,
            group_offs,
            True,
            scaling_recipe,
            scaling_recipe_for_trans,
            scale_rounding_mode,
            dest2src=dest2src,
            permuted_probs=permuted_probs,
            total_m=total_m,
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
    _check_mxfp8_mxfp4_dual_args(x, out_dtype, scale_rounding_mode)  # before the device dispatch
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
        else quantize_mxfp8_mxfp4_dual_eager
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
