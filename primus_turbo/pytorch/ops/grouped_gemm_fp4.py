###############################################################################
# Copyright (c) 2025, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""MXFP4 grouped GEMM (MX_BLOCKWISE, Triton backend, gfx950).

The MXFP4 training recipe (https://arxiv.org/pdf/2509.25149) applies a 16-point Random Hadamard
Transform (RHT) only to the wgrad operands (the col-wise grad_out + the cached
col-wise A transpose); fwd and dgrad stay plain MX. Because the Hadamard is
orthogonal it cancels inside each GEMM **only when both contracted operands
share it**, so the recipes are paired exactly like the dense ``gemm_fp4``:

    fwd   : C    = A_row(rht=F)         @ B_row(rht=F)^T          (contract K)
    dgrad : dA   = gradO_row(rht=F)     @ B_col(rht=F)^T          (contract N)
    wgrad : dB   = gradO_col(rht=T)     @ A_col(rht=T)^T          (contract M_g)
"""

from typing import Optional, Union

import torch

from primus_turbo.pytorch.core.backend import BackendType
from primus_turbo.pytorch.core.low_precision import (
    MXFP4_BLOCK_SIZE,
    MXFP4_PADDING_ALIGN_SIZE,
    Float4QuantConfig,
    ScalingGranularity,
    ScalingRecipe,
    check_mxfp4_support,
    float4_e2m1fn_x2,
)
from primus_turbo.pytorch.core.quantized_tensor import (
    QuantizedTensor,
    QuantizedTensorPair,
)
from primus_turbo.pytorch.kernels.grouped_gemm.grouped_gemm_fp4_impl import (
    grouped_gemm_fp4_impl,
    grouped_gemm_fp4_variable_k_accum_impl,
    grouped_gemm_fp4_variable_k_impl,
)
from primus_turbo.pytorch.kernels.grouped_gemm.grouped_gemm_utils import (
    group_offs_from_lens,
)
from primus_turbo.pytorch.ops.quantization import grouped_quantize_fp4_with_trans, quantize_fp4_with_trans
from primus_turbo.pytorch.ops.utils import (
    _ensure_contiguous_grad_out,
    _get_dummy_wgrad,
    _setup_fused_grad_accum,
)

__all__ = ["grouped_gemm_fp4"]


def _bgrad_grouped_gemm_fp4_impl_wrapper(
    a: torch.Tensor,
    b: torch.Tensor,
    a_scales: torch.Tensor,
    b_scales: torch.Tensor,
    group_lens: torch.Tensor,
    group_offs: torch.Tensor,
    trans_a: bool,
    trans_b: bool,
    trans_c: bool,
    out_dtype: torch.dtype,
    granularity: int,
    num_cu: int | None,
    default_backend: int,
    inplace_add_to_out: bool = False,
    out: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Run the variable-K wgrad GEMM, accumulating into ``out`` when asked to.

    Returns the weight gradient for autograd, or a dummy buffer when the wgrad went
    straight into ``out``: forward already flagged the weight, so the training
    framework's own accumulation step stands down. Megatron still expects a tensor
    rather than None there, so its backward hooks stay on the main thread; the
    contents are never read. It is handed back in the weight's own dtype, since a
    mismatch would make autograd allocate and cast a full-size copy.
    """
    inputs = (a, b, a_scales, b_scales, group_lens, group_offs)
    options = dict(
        trans_a=trans_a,
        trans_b=trans_b,
        trans_c=trans_c,
        out_dtype=out_dtype,
        granularity=granularity,
        num_cu=num_cu,
        default_backend=default_backend,
    )

    if not inplace_add_to_out:
        return grouped_gemm_fp4_variable_k_impl(*inputs, **options)

    assert out is not None, "out should not be None when inplace_add_to_out is True"
    grouped_gemm_fp4_variable_k_accum_impl(*inputs, out=out, **options)

    return _get_dummy_wgrad(out.shape, out_dtype)


def _check_quantized_operand(
    quantized: QuantizedTensor, config: Float4QuantConfig, axis: int, scaling_recipe: ScalingRecipe
) -> None:
    """Hold an operand quantized elsewhere to what the GEMMs read, not to how it was quantized.

    The GEMMs read E2M1 codes with one E8M0 scale per 32 elements along ``axis``, unshuffled and
    zero-padded to a multiple of 128 there (they contract in steps of 128 and would drop a shorter
    tail), and the RHT cancels only between contracted operands that both carry it, so those must
    match the op's own ``scaling_recipe``. How the scales were chosen leaves that layout as it is: 2-D blocks
    or 1 x 32 (as inference engines store MoE weights), stochastic or nearest rounding, any
    ``scale_rounding_mode``. So those are not compared, and the operand is used as it comes.
    """
    assert quantized.granularity == config.granularity, (
        f"QuantizedTensor granularity {quantized.granularity} does not match config "
        f"granularity {config.granularity}"
    )
    assert quantized.block_size == config.block_size, (
        f"QuantizedTensor block_size {quantized.block_size} does not match config "
        f"block_size {config.block_size}"
    )
    assert quantized.quantized_axis == axis % quantized.qdata.ndim, (
        f"QuantizedTensor quantized_axis {quantized.quantized_axis} does not match axis={axis}"
    )
    assert quantized.qdata.shape[-1] * 2 % MXFP4_PADDING_ALIGN_SIZE == 0, (
        f"QuantizedTensor contraction ({quantized.qdata.shape[-1] * 2} packed elements) must be zero-padded "
        f"to a multiple of {MXFP4_PADDING_ALIGN_SIZE}"
    )
    ignored = dict(use_2d_block=False, use_sr=False)
    recipe = quantized.scaling_recipe
    assert recipe is not None and recipe._replace(**ignored) == scaling_recipe._replace(**ignored), (
        f"QuantizedTensor scaling_recipe {recipe} does not match {scaling_recipe} in use_rht, "
        "shuffle_scale or shuffle_out"
    )


class FP4GroupedGemmMXFunc(torch.autograd.Function):
    """MXFP4 grouped GEMM autograd (MX_BLOCKWISE, NT-only, Triton backend)."""

    @staticmethod
    def forward(
        ctx,
        a: Union[torch.Tensor, QuantizedTensor],
        b: Union[torch.Tensor, QuantizedTensor],
        a_t: Optional[QuantizedTensor],
        b_t: Optional[QuantizedTensor],
        group_lens: torch.Tensor,
        group_offs: torch.Tensor,
        trans_b: bool,
        out_dtype: torch.dtype,
        config: Float4QuantConfig,
        num_cu: int | None,
        fuse_bgrad_accum_pattern: Union[None, str] = None,
        needs_backward: bool = True,
    ):
        fuse_bgrad_accum, main_grad = _setup_fused_grad_accum(b, fuse_bgrad_accum_pattern)

        assert config.granularity == ScalingGranularity.MX_BLOCKWISE
        assert a.ndim == 2 and b.ndim == 3
        assert out_dtype in (torch.float16, torch.bfloat16, torch.float32)
        # The backward quantizes the gradient from 16 bits and its GEMMs store 16 bits, so the
        # gradients of an FP32 output come back in the inputs' dtype.
        grad_dtype = torch.promote_types(a.dtype, b.dtype) if out_dtype == torch.float32 else out_dtype
        assert grad_dtype in (torch.float16, torch.bfloat16), (
            f"An FP32 output takes float16 or bfloat16 inputs of one dtype, got {a.dtype} and {b.dtype}."
        )
        assert trans_b, "MXFP4 grouped GEMM only supports trans_b=True (NT layout)."
        assert not config.use_preshuffle, "Triton MXFP4 grouped GEMM does not use preshuffle."
        supported, reason = check_mxfp4_support()
        assert supported, reason

        N, K = int(b.shape[-2]), int(b.shape[-1])
        # MX scales cover one 32-element block, so the contraction must be a
        # 32-multiple. N/K need not be 128-multiples: the quantizer zero-pads the
        # contraction to MXFP4_PADDING_ALIGN_SIZE (=128) and the GEMM runs over
        # that padded length
        assert K % MXFP4_BLOCK_SIZE == 0, f"K must be a multiple of {MXFP4_BLOCK_SIZE} (got {K})."
        assert N % MXFP4_BLOCK_SIZE == 0, f"N must be a multiple of {MXFP4_BLOCK_SIZE} (got {N})."
        total_m = int(a.size(0))

        a_scaling_recipe = ScalingRecipe()
        a_t_scaling_recipe = ScalingRecipe(
            use_rht=True,
        )
        if not isinstance(a, QuantizedTensor):
            a_row, a_row_scale, a_col, a_col_scale, _, group_offs_padded_rowwise, _, _ = (
                grouped_quantize_fp4_with_trans(
                    a,
                    float4_e2m1fn_x2,
                    config.granularity,
                    group_lens,
                    group_offs,
                    block_size=MXFP4_BLOCK_SIZE,
                    scaling_recipe=a_scaling_recipe,
                    scaling_recipe_for_trans=a_t_scaling_recipe,
                    scale_rounding_mode=config.scale_rounding_mode,
                )
            )
        else:
            quantized_a = a
            _check_quantized_operand(quantized_a, config, axis=-1, scaling_recipe=a_scaling_recipe)
            a_row, a_row_scale = quantized_a.qdata, quantized_a.scale_inv
            group_offs_padded_rowwise = quantized_a.group_offs
            if a_t is not None:
                assert isinstance(a_t, QuantizedTensor)
                _check_quantized_operand(a_t, config, axis=-2, scaling_recipe=a_t_scaling_recipe)
                a_col, a_col_scale = a_t.qdata, a_t.scale_inv
            elif needs_backward:
                quantized_a_t = QuantizedTensor.quantize(
                    quantized_a.dequantize(),
                    quantized_a.real_dtype,
                    config.granularity,
                    axis=-2,
                    block_size=config.block_size,
                    scaling_recipe=a_t_scaling_recipe,
                    group_lens=group_lens,
                    scale_rounding_mode=config.scale_rounding_mode,
                )
                a_col, a_col_scale = quantized_a_t.qdata, quantized_a_t.scale_inv

        # --- B: 3D weight (G, N, K). row-wise (rht=F) is the fwd operand; col-wise
        b_scaling_recipe = ScalingRecipe(use_2d_block=True)
        b_t_scaling_recipe = ScalingRecipe(use_2d_block=True)
        if not isinstance(b, QuantizedTensor):
            b_row, b_row_scale, b_col, b_col_scale = quantize_fp4_with_trans(
                b,
                float4_e2m1fn_x2,
                ScalingGranularity.MX_BLOCKWISE,
                block_size=MXFP4_BLOCK_SIZE,
                scaling_recipe=b_scaling_recipe,
                scaling_recipe_for_trans=b_t_scaling_recipe,
                scale_rounding_mode=config.scale_rounding_mode,
            )
        else:
            quantized_b = b
            _check_quantized_operand(quantized_b, config, axis=-1, scaling_recipe=b_scaling_recipe)
            b_row, b_row_scale = quantized_b.qdata, quantized_b.scale_inv

            if b_t is not None:
                assert isinstance(b_t, QuantizedTensor)
                _check_quantized_operand(b_t, config, axis=-2, scaling_recipe=b_t_scaling_recipe)
                b_col, b_col_scale = b_t.qdata, b_t.scale_inv
            elif needs_backward:
                quantized_b_t = QuantizedTensor.quantize(
                    quantized_b.dequantize(),
                    quantized_b.real_dtype,
                    config.granularity,
                    axis=-2,
                    block_size=config.block_size,
                    scaling_recipe=b_t_scaling_recipe,
                    scale_rounding_mode=config.scale_rounding_mode,
                )
                b_col, b_col_scale = quantized_b_t.qdata, quantized_b_t.scale_inv

        total_m = int(a.size(0))
        out = grouped_gemm_fp4_impl(
            a_row,
            b_row,
            a_row_scale,
            b_row_scale,
            group_lens,
            group_offs_padded_rowwise,
            trans_a=False,
            trans_b=True,
            out_dtype=out_dtype,
            granularity=ScalingGranularity.MX_BLOCKWISE.value,
            num_cu=num_cu,
            # FlyDSL stores 16 bits only
            default_backend=(BackendType.TRITON if out_dtype == torch.float32 else BackendType.FLYDSL).value,
            group_offs_out=group_offs,
        )
        out = out[:total_m]

        if needs_backward:
            ctx.save_for_backward(a_col, a_col_scale, b_col, b_col_scale, group_lens, group_offs)
        ctx.total_m = total_m
        ctx.config = config
        ctx.grad_dtype = grad_dtype
        ctx.num_cu = num_cu
        ctx.fuse_bgrad_accum = fuse_bgrad_accum
        ctx.main_grad = main_grad
        return out

    @staticmethod
    def backward(ctx, grad_out):
        if grad_out.dtype not in (torch.float16, torch.bfloat16):
            grad_out = grad_out.to(ctx.grad_dtype)
        grad_out = _ensure_contiguous_grad_out(grad_out)
        a_col, a_col_scale, b_col, b_col_scale, group_lens, group_offs = ctx.saved_tensors

        # --- grad_out: fused grouped dual-quant in one 16-bit read
        grad_out_scaling_recipe = ScalingRecipe(
            use_sr=ctx.config.use_gradient_sr,
        )
        grad_out_t_scaling_recipe = ScalingRecipe(
            use_sr=ctx.config.use_gradient_sr,
            use_rht=True,
        )
        (
            grad_out_fp4_row,
            grad_out_scale_row,
            grad_out_t_fp4,
            grad_out_t_scale,
            _,
            group_offs_padded_rowwise,
            group_lens_padded_colwise,
            group_offs_padded_colwise,
        ) = grouped_quantize_fp4_with_trans(
            grad_out,
            float4_e2m1fn_x2,
            ctx.config.granularity,
            group_lens,
            group_offs,
            block_size=ctx.config.block_size,
            scaling_recipe=grad_out_scaling_recipe,
            scaling_recipe_for_trans=grad_out_t_scaling_recipe,
            scale_rounding_mode=ctx.config.scale_rounding_mode,
        )

        # --- dgrad: grad_a = gradO_row(rht=F) @ B_col(rht=F)^T, contract N -> [total_m, K] ---
        grad_a = grouped_gemm_fp4_impl(
            grad_out_fp4_row,
            b_col,
            grad_out_scale_row,
            b_col_scale,
            group_lens,
            group_offs_padded_rowwise,
            trans_a=False,
            trans_b=True,
            out_dtype=ctx.grad_dtype,
            granularity=ScalingGranularity.MX_BLOCKWISE.value,
            num_cu=ctx.num_cu,
            default_backend=BackendType.FLYDSL.value,
            group_offs_out=group_offs,
        )
        grad_a = grad_a[: ctx.total_m]

        # --- wgrad: grad_b[g] = gradO_col(rht=T) @ A_col(rht=T)^T, contract M_g -> [G, N, K] ---
        grad_b = _bgrad_grouped_gemm_fp4_impl_wrapper(
            grad_out_t_fp4,
            a_col,
            grad_out_t_scale,
            a_col_scale,
            group_lens_padded_colwise,
            group_offs_padded_colwise,
            trans_a=False,
            trans_b=True,
            trans_c=False,
            out_dtype=ctx.grad_dtype,
            granularity=ScalingGranularity.MX_BLOCKWISE.value,
            num_cu=ctx.num_cu,
            default_backend=BackendType.FLYDSL.value,
            inplace_add_to_out=ctx.fuse_bgrad_accum,
            out=ctx.main_grad,
        )

        return (
            grad_a,
            grad_b,  # b
            None,  # a_t
            None,  # b_t
            None,  # group_lens
            None,  # group_offs
            None,  # trans_b
            None,  # out_dtype
            None,  # config
            None,  # num_cu
            None,  # fuse_bgrad_accum_pattern
            None,  # needs_backward
        )


@torch._dynamo.disable(
    recursive=True,
    reason=(
        "Grouped MXFP4 GEMM composes the dense quantizer per direction and reads "
        "packed FP4 / E8M0 inner tensors inside its autograd.Function.forward; "
        "Dynamo cannot recover Python sources for those graph-internal tensors."
    ),
)
def grouped_gemm_fp4(
    a: Union[torch.Tensor, QuantizedTensor, QuantizedTensorPair],
    b: Union[torch.Tensor, QuantizedTensor, QuantizedTensorPair],
    group_lens: torch.Tensor,
    group_offs: Union[torch.Tensor, None] = None,
    trans_b: bool = True,
    out_dtype: Union[torch.dtype, None] = None,
    config: Union[Float4QuantConfig, None] = None,
    num_cu: int | None = None,
    fuse_bgrad_accum_pattern: Union[None, str] = None,
) -> torch.Tensor:
    """Grouped GEMM with MXFP4 (E2M1) quantization, supporting autograd.

    Pre-quantized operands are used as they come, held only to what the GEMMs read: MX
    blocks of 32 along the contraction, zero-padded there to a multiple of 128, the RHT on
    ``a``'s col-wise ``data_t`` and on no other operand, no shuffled layout. Their scales
    may come from another recipe: ``b`` and its ``data_t`` quantized 1 x 32, as inference
    engines store MoE weights, rather than in the 32 x 32 blocks the op uses for a
    high-precision weight; stochastic rounding; any ``scale_rounding_mode``. When no
    backward follows (grad mode off, or no operand requiring grad), a missing ``data_t`` is
    not derived.

    Args:
        a: Activation [total_m, K] (float16 / bfloat16), grouped along M. Can also
            be a pre-quantized grouped :class:`QuantizedTensor`, or a
            :class:`QuantizedTensorPair` carrying both the row-wise ``data`` and the
            col-wise (rht=True) backward operand ``data_t``.
        b: Weight [G, N, K] (trans_b=True, NT layout only). Same pre-quantized
            variants as ``a`` are accepted (``data_t`` is the col-wise dgrad operand).
        group_lens: Per-group row counts [G] (int64).
        group_offs: Optional per-group offsets [G+1]; derived from group_lens if None.
        trans_b: Must be True (NT).
        out_dtype: Output dtype (defaults to promote(a, b)): float16 / bfloat16, or float32 for
            the FP32 accumulators unrounded, which runs on the TRITON backend (FLYDSL stores 16
            bits). The gradients of a float32 output come back in the dtype of ``a`` and ``b``,
            which must then both be float16 or both bfloat16.
        config: Float4QuantConfig (MX_BLOCKWISE). use_preshuffle must be False.
        num_cu: Optional cap on compute units for the persistent grid.
        fuse_bgrad_accum_pattern: Enables fusing the weight-gradient accumulation
            into the wgrad GEMM epilogue, so backward writes ``b.main_grad``
            directly instead of returning a gradient the framework then adds.
            ``"megatron"`` is the only supported pattern; ``b`` must carry
            ``main_grad`` / ``grad_added_to_main_grad``. FlyDSL is the only backend
            with the FP4 accumulate epilogue and its store is 16-bit, so ``main_grad``
            must be in the weight's own dtype. Defaults to None (no fusion).

    Returns:
        Output [total_m, N].
    """
    if config is None:
        config = Float4QuantConfig()
    if config.default_backend is not None:
        raise ValueError(
            "Float4QuantConfig.default_backend is read by gemm_fp4 only; "
            "grouped_gemm_fp4 picks its backends per stage. Use a config without it, or "
            "set_grouped_gemm_backend() / PRIMUS_TURBO_GROUPED_GEMM_BACKEND."
        )
    if group_offs is None:
        group_offs = group_offs_from_lens(group_lens)

    if isinstance(a, QuantizedTensorPair):
        a_data, a_data_t = a.data, a.data_t
    else:
        a_data, a_data_t = a, None

    if isinstance(b, QuantizedTensorPair):
        b_data, b_data_t = b.data, b.data_t
    else:
        b_data, b_data_t = b, None

    if out_dtype is None:
        out_dtype = torch.promote_types(a_data.dtype, b_data.dtype)

    assert a_data.ndim == 2, "a must be 2D [total_m, K]"
    assert b_data.ndim == 3, "b must be 3D [G, N, K]"
    needs_backward = torch.is_grad_enabled() and any(
        t is not None and t.requires_grad for t in (a_data, b_data, a_data_t, b_data_t)
    )

    if config.granularity == ScalingGranularity.MX_BLOCKWISE:
        return FP4GroupedGemmMXFunc.apply(
            a_data,
            b_data,
            a_data_t,
            b_data_t,
            group_lens,
            group_offs,
            trans_b,
            out_dtype,
            config,
            num_cu,
            fuse_bgrad_accum_pattern,
            needs_backward,
        )
    raise ValueError(f"Unsupported FP4 ScalingGranularity: {config.granularity}")
