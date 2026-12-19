###############################################################################
# Copyright (c) 2025, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

from typing import Optional, Tuple, Union

import torch

from primus_turbo.pytorch.core.backend import (
    BackendType,
)
from primus_turbo.pytorch.core.delayed_scaling import DelayedScalingState
from primus_turbo.pytorch.core.low_precision import (
    Float8QuantConfig,
    ScalingGranularity,
    ScalingRecipe,
    ScalingStrategy,
    check_mxfp8_support,
)
from primus_turbo.pytorch.core.quantized_tensor import (
    QuantizedTensor,
    QuantizedTensorPair,
    check_quantized_tensor,
)
from primus_turbo.pytorch.core.utils import is_gfx942, is_gfx1250
from primus_turbo.pytorch.kernels.gemm.gemm_fp8_impl import (
    gemm_fp8_accum_impl,
    gemm_fp8_impl,
    mx1250_gemm_direct,
)
from primus_turbo.pytorch.kernels.quantization.quantization_impl import quantize_mxfp8_impl
from primus_turbo.pytorch.ops.quantization import (
    quantize_fp8,
    quantize_fp8_with_trans,
)
from primus_turbo.pytorch.ops.utils import (
    MX_A,
    _get_dummy_wgrad,
    _get_fp8_dtype,
    _setup_fused_grad_accum,
    mx1250_recipes,
)

__all__ = ["gemm_fp8"]


@torch.compiler.assume_constant_result  # traced by the tensorwise path; the answer is fixed per device
def _deter_use_nt_layout_gemm_in_bwd(trans_a: bool, trans_b: bool):
    if is_gfx942():
        return False

    # NOTE: the non-NT layout gemm is not optimized for mi350/mi450.
    # Force to use NT layout GEMM in backward for now.
    return trans_a == False and trans_b == True


def _bgrad_gemm_fp8_impl_wrapper(
    a: torch.Tensor,
    a_scale_inv: torch.Tensor,
    trans_a: bool,
    b: torch.Tensor,
    b_scale_inv: torch.Tensor,
    trans_b: bool,
    out_dtype: torch.dtype,
    trans_c: bool,
    granularity: int,
    default_backend: int,
    inplace_add_to_out: bool = False,
    out: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Run the wgrad GEMM, accumulating into ``out`` when asked to.

    Returns the weight gradient for autograd, or a dummy buffer when the wgrad went
    straight into ``out``: forward already flagged the weight, so the training
    framework's own accumulation step stands down. Megatron still expects a tensor
    rather than None there, so its backward hooks stay on the main thread; the
    contents are never read. It is handed back in the weight's own dtype, since a
    mismatch would make autograd allocate and cast a full-size copy.
    """
    inputs = (a, a_scale_inv, trans_a, b, b_scale_inv, trans_b)
    options = dict(
        out_dtype=out_dtype,
        trans_c=trans_c,
        granularity=granularity,
    )

    if not inplace_add_to_out:
        return gemm_fp8_impl(*inputs, default_backend=default_backend, **options)

    assert out is not None, "out should not be None when inplace_add_to_out is True"
    # The wgrad keeps the caller's default backend: hipBLASLt and Triton both carry the
    # beta=1 epilogue. Backends without it report `inplace_add_to_out` as unsupported,
    # which keeps an explicitly pinned backend or auto-tune from silently landing
    # somewhere that ignores `out`.
    gemm_fp8_accum_impl(*inputs, out=out, default_backend=default_backend, **options)

    return _get_dummy_wgrad(out.shape, out_dtype)


def _stage_backend(config: Float8QuantConfig, builtin: BackendType) -> int:
    """The default backend for one GEMM stage: the config's, else the stage's own."""
    return (config.default_backend or builtin).value


def _quantize_tensorwise_operand(
    x: Union[torch.Tensor, QuantizedTensor],
    fp8_dtype: torch.dtype,
    config: Float8QuantConfig,
    scale: Optional[torch.Tensor] = None,
    amax: Optional[torch.Tensor] = None,
    ready: bool = False,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """``(qdata, scale_inv)`` of a tensorwise GEMM operand, quantizing ``x`` unless it already is.

    With a ``scale`` (delayed scaling) and an ``amax`` buffer the cast also raises the buffer to
    ``x``'s abs-max: in the same pass once the operand is ``ready``, beside a dynamic cast until
    then. A ready operand that does not record this step passes no ``amax``.
    """
    if isinstance(x, QuantizedTensor):
        check_quantized_tensor(x, config)
        return x.qdata, x.scale_inv
    if scale is None:
        return quantize_fp8(x, fp8_dtype, ScalingGranularity.TENSORWISE)
    if ready:
        return quantize_fp8(x, fp8_dtype, ScalingGranularity.TENSORWISE, scale=scale, amax_out=amax)
    if x.numel() > 0:
        amax.copy_(torch.maximum(amax, x.detach().abs().amax().float()))
    return quantize_fp8(x, fp8_dtype, ScalingGranularity.TENSORWISE)


def _delayed_scaling_args(state: Optional[DelayedScalingState]) -> tuple:
    """``FP8GemmTensorFunction``'s trailing delayed-scaling arguments: flat, so Dynamo traces them."""
    return () if state is None else state._cast_args()


def _transpose_tensorwise(qdata: torch.Tensor) -> torch.Tensor:
    # One scale for the whole tensor, so transposing the FP8 data is exact.
    return torch.ops.primus_turbo_cpp_extension.transpose_2d(qdata.contiguous(), 0, 1)


class FP8GemmTensorFunction(torch.autograd.Function):
    """Tensorwise FP8 GEMM.

    Operands travel as plain ``(qdata, scale_inv)`` tensors, and only operands that
    arrive pre-quantized are ``QuantizedTensor``s, so Dynamo can trace this function
    when ``a`` and ``b`` are plain tensors (``gemm_fp8`` then leaves it in the graph).

    Delayed scaling passes a ``DelayedScalingState``'s tensors as the trailing arguments
    (``_delayed_scaling_args``). The output-gradient amax is a ``ctx`` attribute rather than a
    saved tensor: the backward writes it, and a GEMM called twice before its backwards would
    otherwise fail autograd's version check. The output-gradient scale is saved, so a recipe
    step between a forward and its backward is reported instead of silently changing the scale.
    """

    @staticmethod
    def forward(
        ctx,
        a: Union[torch.Tensor, QuantizedTensor],
        b: Union[torch.Tensor, QuantizedTensor],
        a_t: Optional[QuantizedTensor],
        b_t: Optional[QuantizedTensor],
        trans_a: bool,
        trans_b: bool,
        out_dtype: torch.dtype,
        config: Float8QuantConfig,
        fuse_bgrad_accum_pattern: Union[None, str] = None,
        scale_a: Optional[torch.Tensor] = None,
        scale_b: Optional[torch.Tensor] = None,
        scale_grad: Optional[torch.Tensor] = None,
        amax_a: Optional[torch.Tensor] = None,
        amax_b: Optional[torch.Tensor] = None,
        amax_grad: Optional[torch.Tensor] = None,
        ready_a: bool = False,
        ready_b: bool = False,
        ready_grad: bool = False,
    ):
        use_nt_layout_gemm_in_bwd = _deter_use_nt_layout_gemm_in_bwd(trans_a, trans_b)
        fuse_bgrad_accum, main_grad = _setup_fused_grad_accum(b, fuse_bgrad_accum_pattern)
        fwd_dtype = _get_fp8_dtype(config.format, True)
        default_backend = _stage_backend(config, BackendType.HIPBLASLT)

        a_fp8, a_scale_inv = _quantize_tensorwise_operand(a, fwd_dtype, config, scale_a, amax_a, ready_a)
        b_fp8, b_scale_inv = _quantize_tensorwise_operand(b, fwd_dtype, config, scale_b, amax_b, ready_b)

        out = gemm_fp8_impl(
            a_fp8,
            a_scale_inv,
            trans_a,
            b_fp8,
            b_scale_inv,
            trans_b,
            out_dtype,
            False,
            granularity=ScalingGranularity.TENSORWISE.value,
            default_backend=default_backend,
        )

        if use_nt_layout_gemm_in_bwd:
            if isinstance(a_t, QuantizedTensor):
                a_fp8, a_scale_inv = a_t.qdata, a_t.scale_inv
            else:
                a_fp8 = _transpose_tensorwise(a_fp8)
            if isinstance(b_t, QuantizedTensor):
                b_fp8, b_scale_inv = b_t.qdata, b_t.scale_inv
            else:
                b_fp8 = _transpose_tensorwise(b_fp8)
        ctx.save_for_backward(a_fp8, a_scale_inv, b_fp8, b_scale_inv, scale_grad)
        ctx.amax_grad = amax_grad
        ctx.ready_grad = ready_grad

        ctx.trans_a = trans_a
        ctx.trans_b = trans_b
        ctx.out_dtype = out_dtype
        ctx.grad_out_dtype = _get_fp8_dtype(config.format, False)
        ctx.default_backend = default_backend
        ctx.use_nt_layout_gemm_in_bwd = use_nt_layout_gemm_in_bwd
        ctx.fuse_bgrad_accum = fuse_bgrad_accum
        ctx.main_grad = main_grad

        return out

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        if not grad_out.is_contiguous():
            grad_out = grad_out.contiguous()

        # The transposed operands under the NT layout, the operands themselves otherwise.
        a_fp8, a_scale_inv, b_fp8, b_scale_inv, scale_grad = ctx.saved_tensors
        granularity = ScalingGranularity.TENSORWISE.value

        g_fp8, g_scale_inv = _quantize_tensorwise_operand(
            grad_out, ctx.grad_out_dtype, None, scale_grad, ctx.amax_grad, ctx.ready_grad
        )

        if ctx.use_nt_layout_gemm_in_bwd:
            a_grad = gemm_fp8_impl(
                g_fp8,
                g_scale_inv,
                False,
                b_fp8,
                b_scale_inv,
                True,
                ctx.out_dtype,
                False,
                granularity=granularity,
                default_backend=ctx.default_backend,
            )
            b_grad = _bgrad_gemm_fp8_impl_wrapper(
                a_fp8,
                a_scale_inv,
                False,
                _transpose_tensorwise(g_fp8),
                g_scale_inv,
                True,
                ctx.out_dtype,
                ctx.trans_b,
                granularity=granularity,
                default_backend=ctx.default_backend,
                inplace_add_to_out=ctx.fuse_bgrad_accum,
                out=ctx.main_grad,
            )
        else:
            a_grad = gemm_fp8_impl(
                g_fp8,
                g_scale_inv,
                False,
                b_fp8,
                b_scale_inv,
                not ctx.trans_b,
                ctx.out_dtype,
                ctx.trans_a,
                granularity=granularity,
                default_backend=ctx.default_backend,
            )
            b_grad = _bgrad_gemm_fp8_impl_wrapper(
                a_fp8,
                a_scale_inv,
                not ctx.trans_a,
                g_fp8,
                g_scale_inv,
                False,
                ctx.out_dtype,
                ctx.trans_b,
                granularity=granularity,
                default_backend=ctx.default_backend,
                inplace_add_to_out=ctx.fuse_bgrad_accum,
                out=ctx.main_grad,
            )

        return (
            a_grad,  # a
            b_grad,  # b
            None,  # a_t
            None,  # b_t
            None,  # trans_a
            None,  # trans_b
            None,  # out_dtype
            None,  # config
            None,  # fuse_bgrad_accum_pattern
            None,  # scale_a
            None,  # scale_b
            None,  # scale_grad
            None,  # amax_a
            None,  # amax_b
            None,  # amax_grad
            None,  # ready_a
            None,  # ready_b
            None,  # ready_grad
        )


class FP8GemmRowFunction(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        a: Union[torch.Tensor, QuantizedTensor],
        b: Union[torch.Tensor, QuantizedTensor],
        a_t: Optional[QuantizedTensor],
        b_t: Optional[QuantizedTensor],
        trans_a: bool,
        trans_b: bool,
        out_dtype: torch.dtype,
        config: Float8QuantConfig,
    ):
        assert trans_a == False, "trans_a has to be False"

        if isinstance(a, QuantizedTensor):
            quantized_a = a
            check_quantized_tensor(quantized_a, config, axis=-1)
        else:
            a_dtype = _get_fp8_dtype(config.format, True)
            quantized_a = QuantizedTensor.quantize(
                a,
                a_dtype,
                config.granularity,
                axis=-1,
                block_size=config.block_size,
            )

        if a_t is None:
            quantized_a_t = QuantizedTensor.quantize(
                quantized_a.dequantize(),
                quantized_a.real_dtype,
                config.granularity,
                axis=-2,
                block_size=config.block_size,
            )
        else:
            assert isinstance(a_t, QuantizedTensor)
            quantized_a_t = a_t

        if isinstance(b, QuantizedTensor):
            check_quantized_tensor(b, config, axis=-1 if trans_b else -2)
            quantized_b = b
        else:
            b_dtype = _get_fp8_dtype(config.format, True)
            quantized_b = QuantizedTensor.quantize(
                b,
                b_dtype,
                config.granularity,
                axis=-1 if trans_b else -2,
                block_size=config.block_size,
            )

        if b_t is None:
            quantized_b_t = QuantizedTensor.quantize(
                quantized_b.dequantize(),
                quantized_b.real_dtype,
                config.granularity,
                axis=-2 if trans_b else -1,
                block_size=config.block_size,
            )
        else:
            assert isinstance(b_t, QuantizedTensor)
            quantized_b_t = b_t

        out = gemm_fp8_impl(
            quantized_a.qdata,
            quantized_a.scale_inv,
            trans_a,
            quantized_b.qdata,
            quantized_b.scale_inv,
            trans_b,
            out_dtype,
            False,
            granularity=config.granularity.value,
            default_backend=_stage_backend(config, BackendType.TRITON),
        )

        ctx.save_for_backward(
            quantized_a_t.qdata,
            quantized_a_t.scale_inv,
            quantized_b_t.qdata,
            quantized_b_t.scale_inv,
        )
        ctx.trans_a = trans_a
        ctx.trans_b = trans_b
        ctx.out_dtype = out_dtype
        ctx.config = config

        return out

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        if not grad_out.is_contiguous():
            grad_out = grad_out.contiguous()

        a_fp8_t, a_t_scale_inv, b_fp8_t, b_t_scale_inv = ctx.saved_tensors
        grad_out_dtype = _get_fp8_dtype(ctx.config.format, False)

        quantized_grad_out = QuantizedTensor.quantize(
            grad_out,
            grad_out_dtype,
            ctx.config.granularity,
            axis=-1,
            block_size=ctx.config.block_size,
        )

        # NT
        a_grad = gemm_fp8_impl(
            quantized_grad_out.qdata,
            quantized_grad_out.scale_inv,
            False,
            b_fp8_t,
            b_t_scale_inv,
            not ctx.trans_b,
            ctx.out_dtype,
            ctx.trans_a,
            granularity=ctx.config.granularity.value,
            default_backend=_stage_backend(ctx.config, BackendType.TRITON),
        )

        quantized_grad_out_t = QuantizedTensor.quantize(
            grad_out, grad_out_dtype, ctx.config.granularity, axis=-2, block_size=ctx.config.block_size
        )

        # TN
        b_grad = gemm_fp8_impl(
            a_fp8_t,
            a_t_scale_inv,
            not ctx.trans_a,
            quantized_grad_out_t.qdata,
            quantized_grad_out_t.scale_inv,
            False,
            ctx.out_dtype,
            ctx.trans_b,
            granularity=ctx.config.granularity.value,
            default_backend=_stage_backend(ctx.config, BackendType.TRITON),
        )

        return (
            a_grad,  # a
            b_grad,  # b
            None,  # a_t
            None,  # b_t
            None,  # trans_a
            None,  # trans_b
            None,  # out_dtype
            None,  # config
        )


class FP8GemmBlockFunction(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        a: Union[torch.Tensor, QuantizedTensor],
        b: Union[torch.Tensor, QuantizedTensor],
        a_t: Optional[QuantizedTensor],
        b_t: Optional[QuantizedTensor],  # not used
        trans_a: bool,
        trans_b: bool,
        out_dtype: torch.dtype,
        config: Float8QuantConfig,
    ):
        assert trans_a == False, "trans_a has to be False"
        a_dtype = _get_fp8_dtype(config.format, True)
        b_dtype = _get_fp8_dtype(config.format, True)

        if isinstance(a, QuantizedTensor):
            check_quantized_tensor(a, config, axis=-1)
            a_row, a_row_scale = a.qdata, a.scale_inv
            if a_t is None:
                a_t = QuantizedTensor.quantize(
                    a.dequantize(),
                    a_dtype,
                    config.granularity,
                    axis=-2,
                    block_size=config.block_size,
                )

            a_col, a_col_scale = a_t.qdata, a_t.scale_inv
        else:
            (
                a_row,
                a_row_scale,
                a_col,
                a_col_scale,
            ) = quantize_fp8_with_trans(a, a_dtype, config.granularity, block_size=config.block_size)

        # --- B side: 2D-block weight, reused unchanged in fwd + bwd. ---
        b_scaling_recipe = ScalingRecipe(use_2d_block=True)
        if isinstance(b, QuantizedTensor):
            check_quantized_tensor(b, config, scaling_recipe=b_scaling_recipe)
            b_row, b_row_scale = b.qdata, b.scale_inv
        else:
            b_row, b_row_scale = quantize_fp8(
                b, b_dtype, config.granularity, block_size=config.block_size, scaling_recipe=b_scaling_recipe
            )
        b_col, b_col_scale = b_row, b_row_scale

        out = gemm_fp8_impl(
            a_row,
            a_row_scale,
            trans_a,
            b_row,
            b_row_scale,
            trans_b,
            out_dtype,
            False,
            granularity=config.granularity.value,
            default_backend=_stage_backend(config, BackendType.TRITON),
        )
        ctx.save_for_backward(a_col, a_col_scale, b_col, b_col_scale)

        ctx.trans_a = trans_a
        ctx.trans_b = trans_b
        ctx.out_dtype = out_dtype
        ctx.config = config

        return out

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        a_col, a_col_scale, b_col, b_col_scale = ctx.saved_tensors

        grad_out_dtype = _get_fp8_dtype(ctx.config.format, False)
        grad_out = grad_out.contiguous()

        # Quantize grad_out in both row-wise and column-wise directions:
        # - row-wise: for dgrad (grad_x)
        # - col-wise: for wgrad (grad_w)
        (
            g_row,
            g_row_scale,
            g_col,
            g_col_scale,
        ) = quantize_fp8_with_trans(
            grad_out, grad_out_dtype, ctx.config.granularity, block_size=ctx.config.block_size
        )

        grad_a = gemm_fp8_impl(
            g_row,
            g_row_scale,
            False,
            b_col,
            b_col_scale,
            not ctx.trans_b,
            ctx.out_dtype,
            False,
            granularity=ctx.config.granularity.value,
            default_backend=_stage_backend(ctx.config, BackendType.TRITON),
        )

        grad_b = gemm_fp8_impl(
            a_col,
            a_col_scale,
            not ctx.trans_a,
            g_col,
            g_col_scale,
            False,
            ctx.out_dtype,
            ctx.trans_b,
            granularity=ctx.config.granularity.value,
            default_backend=_stage_backend(ctx.config, BackendType.TRITON),
        )

        return (
            grad_a,  # a
            grad_b,  # b
            None,  # a_t
            None,  # b_t
            None,  # trans_a
            None,  # trans_b
            None,  # out_dtype
            None,  # config
        )


def _mx1250_gemm(a, a_scale_inv, trans_a, b, b_scale_inv, trans_b, out_dtype, trans_c, **kwargs):
    """``_bgrad_gemm_fp8_impl_wrapper`` for the MXFP8 linear's GEMMs on gfx1250: the kernel is called directly where
    the dispatcher would pick it (no torch.library dispatch per call), else through the custom op. The default
    backend is FlyDSL whatever the caller's: hipBLASLt has no correct MX GEMM here."""
    accum = kwargs.get("inplace_add_to_out", False)
    out = kwargs.get("out") if accum else None
    assert not trans_a and trans_b and not trans_c and (out is not None or not accum)
    res = mx1250_gemm_direct(a, a_scale_inv, b, b_scale_inv, out_dtype, out)
    if res is None:
        kwargs["default_backend"] = BackendType.FLYDSL.value
        args = (a, a_scale_inv, trans_a, b, b_scale_inv, trans_b, out_dtype, trans_c)
        return _bgrad_gemm_fp8_impl_wrapper(*args, **kwargs)
    return res if out is None else _get_dummy_wgrad(out.shape, out_dtype)


class FP8GemmMXFunction(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        a: Union[torch.Tensor, QuantizedTensor],
        b: Union[torch.Tensor, QuantizedTensor],
        a_t: Optional[QuantizedTensor],
        b_t: Optional[QuantizedTensor],
        trans_a: bool,
        trans_b: bool,
        out_dtype: torch.dtype,
        config: Float8QuantConfig,
        fuse_bgrad_accum_pattern: Union[None, str] = None,
    ):
        supported_mxfp8_backend, reason = check_mxfp8_support()
        assert supported_mxfp8_backend, reason

        assert trans_a == False and trans_b == True, "trans_a has to be False and trans_b has to be True"

        # gfx1250's MX GEMM reads one operand layout: its recipes, or NotImplementedError before b is marked
        who, fuse = "gemm_fp8 (MX_BLOCKWISE)", fuse_bgrad_accum_pattern
        mx1250 = is_gfx1250() and mx1250_recipes(who, config, out_dtype, a, a_t, b, b_t, fuse=fuse)
        fuse_bgrad_accum, main_grad = _setup_fused_grad_accum(b, fuse_bgrad_accum_pattern)

        # Scale preshuffle is NOT done here: the quant emits raw E8M0 [dim, K//32]
        # scales and each GEMM backend implicitly preshuffles right before its own
        # kernel (FlyDSL fuses it into the gemm launch / turbo 16x4 / hipBLASLt vendor).
        fp8_dtype = _get_fp8_dtype(config.format, True)
        granularity = config.granularity
        block_size = config.block_size

        a_scaling_recipe = ScalingRecipe()
        a_t_scaling_recipe, b_scaling_recipe = a_scaling_recipe, ScalingRecipe(use_2d_block=True)
        if mx1250:
            a_scaling_recipe, a_t_scaling_recipe, b_scaling_recipe = mx1250
        if isinstance(a, QuantizedTensor):
            check_quantized_tensor(a, config, axis=-1, scaling_recipe=a_scaling_recipe)
            a_row, a_row_scale = a.qdata, a.scale_inv
            if a_t is None:
                a_t = QuantizedTensor.quantize(
                    a.dequantize(),
                    a.real_dtype,
                    granularity,
                    axis=-2,
                    block_size=block_size,
                    scaling_recipe=a_t_scaling_recipe,
                )
            a_col, a_col_scale = a_t.qdata, a_t.scale_inv
        else:
            a_row, a_row_scale, a_col, a_col_scale = quantize_mxfp8_impl(
                a,
                fp8_dtype,
                None,
                block_size,
                with_trans=True,
                scaling_recipe=a_scaling_recipe,
                scaling_recipe_for_trans=a_t_scaling_recipe,
            )

        if isinstance(b, QuantizedTensor):
            check_quantized_tensor(b, config, axis=-1, scaling_recipe=b_scaling_recipe)
            b_row, b_row_scale = b.qdata, b.scale_inv
            if b_t is None:
                b_t = QuantizedTensor.quantize(
                    b.dequantize(),
                    b.real_dtype,
                    granularity,
                    axis=-2,
                    block_size=block_size,
                    scaling_recipe=b_scaling_recipe,
                )
            b_col, b_col_scale = b_t.qdata, b_t.scale_inv
        else:
            b_row, b_row_scale, b_col, b_col_scale = quantize_mxfp8_impl(
                b,
                fp8_dtype,
                None,
                block_size,
                with_trans=True,
                scaling_recipe=b_scaling_recipe,
                scaling_recipe_for_trans=b_scaling_recipe,
            )

        # NT layout
        out = (_mx1250_gemm if mx1250 else gemm_fp8_impl)(
            a_row,
            a_row_scale,
            False,
            b_row,
            b_row_scale,
            True,
            out_dtype,
            False,
            granularity=granularity.value,
            default_backend=_stage_backend(config, BackendType.FLYDSL),
        )

        ctx.save_for_backward(a_col, a_col_scale, b_col, b_col_scale)
        ctx.out_dtype = out_dtype
        ctx.config = config
        ctx.fuse_bgrad_accum = fuse_bgrad_accum
        ctx.main_grad = main_grad

        return out

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        a_col, a_col_scale, b_col, b_col_scale = ctx.saved_tensors

        grad_out_dtype = _get_fp8_dtype(ctx.config.format, False)
        # reshape (not view): the dual-cast quant kernel asserts a contiguous input;
        # a strided grad_out (e.g. a transpose/slice upstream) would trip it.
        grad_out = grad_out.reshape(grad_out.shape[0], -1).contiguous()

        # gfx1250: grad_out's two copies are A operands of its MX GEMMs
        mx1250 = is_gfx1250()
        g_scaling_recipe = MX_A if mx1250 else ScalingRecipe()

        # Dual-cast grad_out: one kernel emits both the row-wise (grad_a, NN->NT) and
        # col-wise (grad_b, TN->NT) directions -- no second single-direction pass.
        g_row, g_row_scale, g_col, g_col_scale = quantize_mxfp8_impl(
            grad_out,
            grad_out_dtype,
            None,
            ctx.config.block_size,
            with_trans=True,
            scaling_recipe=g_scaling_recipe,
            scaling_recipe_for_trans=g_scaling_recipe,
        )

        grad_a = (_mx1250_gemm if mx1250 else gemm_fp8_impl)(
            g_row,
            g_row_scale,
            False,
            b_col,
            b_col_scale,
            True,
            ctx.out_dtype,
            False,
            granularity=ctx.config.granularity.value,
            default_backend=_stage_backend(ctx.config, BackendType.FLYDSL),
        )

        grad_b = (_mx1250_gemm if mx1250 else _bgrad_gemm_fp8_impl_wrapper)(
            g_col,
            g_col_scale,
            False,
            a_col,
            a_col_scale,
            True,
            ctx.out_dtype,
            False,
            granularity=ctx.config.granularity.value,
            default_backend=_stage_backend(
                ctx.config, BackendType.HIPBLASLT if ctx.fuse_bgrad_accum else BackendType.FLYDSL
            ),
            inplace_add_to_out=ctx.fuse_bgrad_accum,
            out=ctx.main_grad,
        )

        return (
            grad_a,  # a
            grad_b,  # b
            None,  # a_t
            None,  # b_t
            None,  # trans_a
            None,  # trans_b
            None,  # out_dtype
            None,  # config
            None,  # fuse_bgrad_accum_pattern
        )


def gemm_fp8(
    a: Union[torch.Tensor, QuantizedTensor, QuantizedTensorPair],
    b: Union[torch.Tensor, QuantizedTensor, QuantizedTensorPair],
    trans_a: bool = False,
    trans_b: bool = False,
    out_dtype: Union[torch.dtype, None] = None,
    config: Union[Float8QuantConfig, None] = None,
    fuse_bgrad_accum_pattern: Union[None, str] = None,
    scaling_state: Optional[DelayedScalingState] = None,
) -> torch.Tensor:
    """General matrix multiplication (GEMM) with FP8 quantization, supporting autograd.

    Automatically quantizes inputs to FP8 format during forward and backward passes
    to accelerate training and inference.

    Args:
        a: Input matrix A with shape (M, K), must be 2D tensor
        b: Input matrix B with shape (K, N) or (N, K), must be 2D tensor
        trans_a: Whether to transpose matrix A
        trans_b: Whether to transpose matrix B, if True B shape is (N, K)
        out_dtype: Output data type, defaults to None (auto-inferred)
        config: FP8 quantization config, defaults to None (uses TENSORWISE + E4M3)
        fuse_bgrad_accum_pattern: Enables fusing the weight-gradient accumulation
            into the wgrad GEMM epilogue, so backward writes ``b.main_grad``
            directly instead of returning a gradient the framework then adds.
            ``"megatron"`` is the only supported pattern; ``b`` must carry
            ``main_grad`` / ``grad_added_to_main_grad``. TENSORWISE and
            MX_BLOCKWISE only. Defaults to None (no fusion).
        scaling_state: The ``DelayedScalingState`` of this GEMM, required with a
            ``ScalingStrategy.DELAYED`` config and rejected otherwise, made for the config's
            format. Its scales cast ``a``, ``b`` and the output gradient once each is ready
            (the casts are dynamic until then), and the casts record their amaxes in it for
            the recipe's next ``step()``. ``a`` and ``b`` must be plain tensors.

    Returns:
        torch.Tensor: Output matrix with shape (M, N)

    Scaling Granularity (config.granularity):
        - TENSORWISE
        - ROWWISE
        - BLOCKWISE
        - MX_BLOCKWISE

    FP8 Format (config.format):
        - E4M3
        - E5M2

    torch.compile: a TENSORWISE call on plain tensors, without
    ``fuse_bgrad_accum_pattern``, is traced into the caller's graph. Every other call
    (other granularities, ``QuantizedTensor`` / ``QuantizedTensorPair`` inputs, fused
    gradient accumulation) runs outside it, as a graph break. A DELAYED call is traced with
    its state's tensors as graph inputs; its operands turning ready is a recompile, normally
    one, at the first recipe step.

    Example::

        >>> # Basic usage
        >>> a = torch.randn(128, 512, device='cuda')
        >>> b = torch.randn(512, 256, device='cuda')
        >>> out = gemm_fp8(a, b)
        >>>
        >>> # ROWWISE quantization
        >>> config = Float8QuantConfig(
        ...     format=Format.E4M3,
        ...     granularity=ScalingGranularity.ROWWISE
        ... )
        >>> out = gemm_fp8(a, b, trans_b=True, config=config)

    """
    if config is None:
        config = Float8QuantConfig()
    plain_operands = not isinstance(a, (QuantizedTensor, QuantizedTensorPair)) and not isinstance(
        b, (QuantizedTensor, QuantizedTensorPair)
    )
    if (config.strategy == ScalingStrategy.DELAYED) != (scaling_state is not None):
        raise ValueError(
            "gemm_fp8 takes a scaling_state with a ScalingStrategy.DELAYED config and only then, "
            f"got strategy={config.strategy} and scaling_state={scaling_state!r}"
        )
    if scaling_state is not None and not plain_operands:
        raise ValueError("delayed scaling takes plain tensors: pre-quantized operands carry their own scales")
    if scaling_state is not None and scaling_state.format != config.format:
        raise ValueError(
            f"scaling_state was made for format {scaling_state.format}, "
            f"but the config's format is {config.format}"
        )

    if (
        config.granularity == ScalingGranularity.TENSORWISE
        and fuse_bgrad_accum_pattern is None
        and plain_operands
    ):
        assert a.ndim == 2, "Only 2D tensors are supported"
        assert b.ndim == 2, "Only 2D tensors are supported"
        if out_dtype is None:
            out_dtype = torch.promote_types(a.dtype, b.dtype)
        return FP8GemmTensorFunction.apply(
            a, b, None, None, trans_a, trans_b, out_dtype, config, None, *_delayed_scaling_args(scaling_state)
        )

    return _gemm_fp8_untraced(
        a, b, trans_a, trans_b, out_dtype, config, fuse_bgrad_accum_pattern, scaling_state
    )


@torch._dynamo.disable(
    recursive=True,
    reason=(
        "FP8 GEMM constructs QuantizedTensor wrapper subclasses inside its "
        "autograd.Function.forward and reads their inner tensors (data / scale_inv). "
        "Dynamo cannot recover Python sources for those graph-internal inner tensors."
    ),
)
def _gemm_fp8_untraced(
    a: Union[torch.Tensor, QuantizedTensor, QuantizedTensorPair],
    b: Union[torch.Tensor, QuantizedTensor, QuantizedTensorPair],
    trans_a: bool,
    trans_b: bool,
    out_dtype: Union[torch.dtype, None],
    config: Float8QuantConfig,
    fuse_bgrad_accum_pattern: Union[None, str],
    scaling_state: Optional[DelayedScalingState] = None,
) -> torch.Tensor:
    if isinstance(a, QuantizedTensorPair):
        a_data, a_data_t = a.data, a.data_t
    else:
        a_data, a_data_t = a, None

    if isinstance(b, QuantizedTensorPair):
        b_data, b_data_t = b.data, b.data_t
    else:
        b_data, b_data_t = b, None

    assert a_data.ndim == 2, "Only 2D tensors are supported"
    assert b_data.ndim == 2, "Only 2D tensors are supported"

    if out_dtype is None:
        out_dtype = torch.promote_types(a_data.dtype, b_data.dtype)

    if config.granularity == ScalingGranularity.TENSORWISE:
        return FP8GemmTensorFunction.apply(
            a_data,
            b_data,
            a_data_t,
            b_data_t,
            trans_a,
            trans_b,
            out_dtype,
            config,
            fuse_bgrad_accum_pattern,
            *_delayed_scaling_args(scaling_state),
        )
    elif config.granularity == ScalingGranularity.MX_BLOCKWISE:
        return FP8GemmMXFunction.apply(
            a_data, b_data, a_data_t, b_data_t, trans_a, trans_b, out_dtype, config, fuse_bgrad_accum_pattern
        )

    # The remaining granularities silently ignore the flag rather than fusing, which
    # would leave main_grad unwritten and the weight without a gradient.
    assert fuse_bgrad_accum_pattern is None, (
        f"fuse_bgrad_accum_pattern is not supported for {config.granularity}"
    )
    if config.granularity == ScalingGranularity.ROWWISE:
        return FP8GemmRowFunction.apply(
            a_data, b_data, a_data_t, b_data_t, trans_a, trans_b, out_dtype, config
        )
    elif config.granularity == ScalingGranularity.BLOCKWISE:
        return FP8GemmBlockFunction.apply(
            a_data, b_data, a_data_t, b_data_t, trans_a, trans_b, out_dtype, config
        )
    else:
        raise ValueError(f"Unsupported FP8 ScalingGranularity: {config.granularity}")
