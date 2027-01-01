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

from functools import partial
from typing import Optional, Union

import torch

from primus_turbo.pytorch.core.backend import BackendType
from primus_turbo.pytorch.core.deferred_wgrad import (
    WgradDefer,
    prepare_wgrad_sink,
)
from primus_turbo.pytorch.core.low_precision import (
    MXFP4_BLOCK_SIZE,
    Float4QuantConfig,
    ScalingGranularity,
    ScalingRecipe,
    check_mxfp4_support,
    float4_e2m1fn_x2,
)
from primus_turbo.pytorch.core.quantized_tensor import (
    QuantizedTensor,
    QuantizedTensorPair,
    check_quantized_tensor,
)
from primus_turbo.pytorch.core.utils import is_gfx1250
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
        defer: Optional[WgradDefer] = None,
    ):
        if defer is not None and is_gfx1250():
            raise ValueError(
                "grouped_gemm_fp4: wgrad_sink is not supported on gfx1250 (not validated for a deferred weight gradient)"
            )
        fuse_bgrad_accum, main_grad = _setup_fused_grad_accum(b, fuse_bgrad_accum_pattern)

        assert config.granularity == ScalingGranularity.MX_BLOCKWISE
        assert a.ndim == 2 and b.ndim == 3
        assert out_dtype in (torch.float16, torch.bfloat16)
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
            check_quantized_tensor(quantized_a, config, axis=-1, scaling_recipe=a_scaling_recipe)
            a_row, a_row_scale = quantized_a.qdata, quantized_a.scale_inv
            group_offs_padded_rowwise = quantized_a.group_offs
            if a_t is None:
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
            else:
                assert isinstance(a_t, QuantizedTensor)
                quantized_a_t = a_t
                check_quantized_tensor(quantized_a_t, config, axis=-2, scaling_recipe=a_t_scaling_recipe)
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
            check_quantized_tensor(quantized_b, config, axis=-1, scaling_recipe=b_scaling_recipe)

            if b_t is None:
                quantized_b_t = QuantizedTensor.quantize(
                    quantized_b.dequantize(),
                    quantized_b.real_dtype,
                    config.granularity,
                    axis=-2,
                    block_size=config.block_size,
                    scaling_recipe=b_t_scaling_recipe,
                    scale_rounding_mode=config.scale_rounding_mode,
                )
            else:
                assert isinstance(b_t, QuantizedTensor)
                quantized_b_t = b_t
                check_quantized_tensor(quantized_b_t, config, axis=-2, scaling_recipe=b_t_scaling_recipe)

            b_row, b_row_scale = quantized_b.qdata, quantized_b.scale_inv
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
            default_backend=BackendType.FLYDSL.value,
            group_offs_out=group_offs,
        )
        out = out[:total_m]

        ctx.save_for_backward(a_col, a_col_scale, b_col, b_col_scale, group_lens, group_offs)
        ctx.total_m = total_m
        ctx.config = config
        ctx.out_dtype = out_dtype
        ctx.num_cu = num_cu
        ctx.fuse_bgrad_accum = fuse_bgrad_accum
        ctx.main_grad = main_grad
        ctx.defer = defer  # set: dW is handed to defer.sink as a task, not computed in backward
        return out

    @staticmethod
    def backward(ctx, grad_out):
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
            out_dtype=ctx.out_dtype,
            granularity=ScalingGranularity.MX_BLOCKWISE.value,
            num_cu=ctx.num_cu,
            default_backend=BackendType.FLYDSL.value,
            group_offs_out=group_offs,
        )
        grad_a = grad_a[: ctx.total_m]

        # --- wgrad: grad_b[g] = gradO_col(rht=T) @ A_col(rht=T)^T, contract M_g -> [G, N, K] ---
        wgrad = partial(
            _bgrad_grouped_gemm_fp4_impl_wrapper,
            trans_a=False,
            trans_b=True,
            trans_c=False,
            out_dtype=ctx.out_dtype,
            granularity=ScalingGranularity.MX_BLOCKWISE.value,
            num_cu=ctx.num_cu,
            default_backend=BackendType.FLYDSL.value,
        )
        operands = (
            grad_out_t_fp4,
            a_col,
            grad_out_t_scale,
            a_col_scale,
            group_lens_padded_colwise,
            group_offs_padded_colwise,
        )
        if ctx.defer is not None:
            ctx.defer.push(wgrad, operands, f"grouped_gemm_fp4 grad_out{tuple(grad_out.shape)}")
            grad_b = None
        else:
            grad_b = wgrad(*operands, inplace_add_to_out=ctx.fuse_bgrad_accum, out=ctx.main_grad)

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
            None,  # defer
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
    *,
    wgrad_sink=None,
) -> torch.Tensor:
    """Grouped GEMM with MXFP4 (E2M1) quantization, supporting autograd.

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
        out_dtype: Output dtype (defaults to promote(a, b)).
        config: Float4QuantConfig (MX_BLOCKWISE). use_preshuffle must be False.
        num_cu: Optional cap on compute units for the persistent grid.
        fuse_bgrad_accum_pattern: Enables fusing the weight-gradient accumulation
            into the wgrad GEMM epilogue, so backward writes ``b.main_grad``
            directly instead of returning a gradient the framework then adds.
            ``"megatron"`` is the only supported pattern; ``b`` must carry
            ``main_grad`` / ``grad_added_to_main_grad``. FlyDSL is the only backend
            with the FP4 accumulate epilogue and its store is 16-bit, so ``main_grad``
            must be in the weight's own dtype. Defaults to None (no fusion).
        wgrad_sink: Defers the weight gradient (keyword-only). An object with ``push(task)``: backward then
            computes dX as usual (the stochastic-rounding quantization of grad_out stays there, so the seed
            stream is unchanged) but, instead of dW, pushes one
            :class:`~primus_turbo.pytorch.core.deferred_wgrad.WgradTask` for the whole stacked ``b`` and returns
            no gradient for it; the task's ``compute()`` runs the same variable-K wgrad GEMM later and the
            caller hands the result to ``b``. ``b`` must be a leaf ``Parameter`` (not a quantized tensor or
            pair); not combinable with ``fuse_bgrad_accum_pattern``. On gfx1250 a sink is refused
            (``ValueError``: a deferred weight gradient is not validated there). Defaults to None: the
            ordinary autograd path, unchanged.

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

    defer = None
    if wgrad_sink is not None:
        b_data, defer = prepare_wgrad_sink(
            wgrad_sink,
            b_data,
            op="grouped_gemm_fp4",
            fuse_bgrad_accum_pattern=fuse_bgrad_accum_pattern,
            quantized_weight=isinstance(b, (QuantizedTensor, QuantizedTensorPair)),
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
            defer,
        )
    raise ValueError(f"Unsupported FP4 ScalingGranularity: {config.granularity}")
