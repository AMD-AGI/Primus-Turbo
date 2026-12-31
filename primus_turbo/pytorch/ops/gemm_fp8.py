###############################################################################
# Copyright (c) 2025, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

from functools import partial
from typing import Optional, Tuple, Union

import torch

from primus_turbo.pytorch.core.backend import (
    BackendType,
)
from primus_turbo.pytorch.core.deferred_wgrad import WgradDefer, prepare_wgrad_sink
from primus_turbo.pytorch.core.delayed_scaling import DelayedScalingState
from primus_turbo.pytorch.core.delayed_scaling_forward import (
    FORWARD_OPERANDS,
    ForwardDelayedScalingState,
    forward_cast_args,
)
from primus_turbo.pytorch.core.low_precision import (
    Float4QuantConfig,
    Float8QuantConfig,
    ScalingGranularity,
    ScalingRecipe,
    ScalingStrategy,
    check_mxfp4_support,
    check_mxfp8_support,
)
from primus_turbo.pytorch.core.quantized_tensor import (
    QuantizedTensor,
    QuantizedTensorPair,
    check_quantized_tensor,
)
from primus_turbo.pytorch.core.utils import is_gfx942, is_gfx950_device, is_gfx1250
from primus_turbo.pytorch.kernels.gemm.gemm_fp4_impl import FP4_GEMM_MAX_OUT_BYTES
from primus_turbo.pytorch.kernels.gemm.gemm_fp8_h16_prequant_impl import (
    FP8H16PrequantizedWeight,
    gemm_fp8_h16_prequant_w_fwd_impl,
    gemm_mxfp4_h16_bwd_prequant_w_impl,
)
from primus_turbo.pytorch.kernels.gemm.gemm_fp8_impl import (
    gemm_fp8_accum_impl,
    gemm_fp8_impl,
    mx1250_gemm_direct,
)
from primus_turbo.pytorch.kernels.gemm.gemm_mxfp4_h16_bwd_impl import (
    _pad_rows,
    _padded_rows,
    gemm_mxfp4_h16_bwd_impl,
)
from primus_turbo.pytorch.kernels.quantization.quantization_fp8_h16_impl import (
    fp8_h16_operands_error,
    quantize_fp8_mxfp4_h16_dual_impl,
)
from primus_turbo.pytorch.kernels.quantization.quantization_impl import quantize_mxfp8_impl
from primus_turbo.pytorch.ops.gemm_fp4 import _FP4_RECIPES, _fp4_mx_backward
from primus_turbo.pytorch.ops.quantization import (
    quantize_fp8,
    quantize_fp8_with_fp4_trans,
    quantize_fp8_with_trans,
)
from primus_turbo.pytorch.ops.utils import (
    MX_A,
    _get_dummy_wgrad,
    _get_fp8_dtype,
    _setup_fused_grad_accum,
    mx1250_recipes,
)

__all__ = ["gemm_fp8", "GEMM_FP8_KEPT_OPS"]

# Keep list for selective activation checkpointing: the forward GEMM of ``gemm_fp8`` as an op name in torch's
# ``namespace::name`` form. A policy that keeps this op's output recomputes only the quantize kernels, not the GEMM.
# Every granularity's forward GEMM runs through the op under torch.compile, and eagerly with one exception: on gfx1250
# the MXFP8 GEMMs call the kernel directly (``mx1250_gemm_direct``) where the dispatcher would pick it, so an eager
# keep policy does not see that GEMM and recomputes it.
GEMM_FP8_KEPT_OPS = ("primus_turbo::gemm_fp8_impl",)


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


def _tensorwise_wgrad(
    a_fp8,
    a_scale_inv,
    g_fp8,
    g_scale_inv,
    *,
    nt_layout,
    trans_a,
    trans_b,
    out_dtype,
    default_backend,
    fuse_bgrad_accum=False,
    main_grad=None,
):
    """The wgrad GEMM of ``FP8GemmTensorFunction``, shared by the immediate backward and a deferred task."""
    granularity = ScalingGranularity.TENSORWISE.value
    if nt_layout:
        return _bgrad_gemm_fp8_impl_wrapper(
            a_fp8,
            a_scale_inv,
            False,
            _transpose_tensorwise(g_fp8),
            g_scale_inv,
            True,
            out_dtype,
            trans_b,
            granularity=granularity,
            default_backend=default_backend,
            inplace_add_to_out=fuse_bgrad_accum,
            out=main_grad,
        )
    return _bgrad_gemm_fp8_impl_wrapper(
        a_fp8,
        a_scale_inv,
        not trans_a,
        g_fp8,
        g_scale_inv,
        False,
        out_dtype,
        trans_b,
        granularity=granularity,
        default_backend=default_backend,
        inplace_add_to_out=fuse_bgrad_accum,
        out=main_grad,
    )


def _push_wgrad(ctx, fn, operands, what):
    """Backward of a deferred call: hand the wgrad computation to the sink as a task."""
    ctx.defer.push(fn, tuple(operands), f"{what} " + " ".join(str(tuple(t.shape)) for t in operands))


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
        defer: Optional[WgradDefer] = None,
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
        ctx.defer = defer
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

        wgrad = partial(
            _tensorwise_wgrad,
            nt_layout=ctx.use_nt_layout_gemm_in_bwd,
            trans_a=ctx.trans_a,
            trans_b=ctx.trans_b,
            out_dtype=ctx.out_dtype,
            default_backend=ctx.default_backend,
        )
        if ctx.defer is not None:
            _push_wgrad(ctx, wgrad, (a_fp8, a_scale_inv, g_fp8, g_scale_inv), "gemm_fp8 tensorwise")
            b_grad = None
        else:
            b_grad = wgrad(
                a_fp8,
                a_scale_inv,
                g_fp8,
                g_scale_inv,
                fuse_bgrad_accum=ctx.fuse_bgrad_accum,
                main_grad=ctx.main_grad,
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
            None,  # defer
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


def _row_wgrad(a_fp8_t, a_t_scale_inv, grad_out, *, trans_a, trans_b, out_dtype, config):
    """The wgrad of ``FP8GemmRowFunction``: grad_out is quantized along axis -2 here (deterministic, no RNG),
    then the TN GEMM. Shared by the immediate backward and a deferred task."""
    grad_out_dtype = _get_fp8_dtype(config.format, False)
    quantized_grad_out_t = QuantizedTensor.quantize(
        grad_out, grad_out_dtype, config.granularity, axis=-2, block_size=config.block_size
    )

    # TN
    return gemm_fp8_impl(
        a_fp8_t,
        a_t_scale_inv,
        not trans_a,
        quantized_grad_out_t.qdata,
        quantized_grad_out_t.scale_inv,
        False,
        out_dtype,
        trans_b,
        granularity=config.granularity.value,
        default_backend=_stage_backend(config, BackendType.TRITON),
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
        defer: Optional[WgradDefer] = None,
    ):
        ctx.defer = defer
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

        wgrad = partial(
            _row_wgrad,
            trans_a=ctx.trans_a,
            trans_b=ctx.trans_b,
            out_dtype=ctx.out_dtype,
            config=ctx.config,
        )
        if ctx.defer is not None:
            _push_wgrad(ctx, wgrad, (a_fp8_t, a_t_scale_inv, grad_out), "gemm_fp8 rowwise")
            b_grad = None
        else:
            b_grad = wgrad(a_fp8_t, a_t_scale_inv, grad_out)

        return (
            a_grad,  # a
            b_grad,  # b
            None,  # a_t
            None,  # b_t
            None,  # trans_a
            None,  # trans_b
            None,  # out_dtype
            None,  # config
            None,  # defer
        )


def _block_wgrad(a_col, a_col_scale, g_col, g_col_scale, *, trans_a, trans_b, out_dtype, config):
    """The wgrad GEMM of ``FP8GemmBlockFunction``, shared by the immediate backward and a deferred task."""
    return gemm_fp8_impl(
        a_col,
        a_col_scale,
        not trans_a,
        g_col,
        g_col_scale,
        False,
        out_dtype,
        trans_b,
        granularity=config.granularity.value,
        default_backend=_stage_backend(config, BackendType.TRITON),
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
        defer: Optional[WgradDefer] = None,
    ):
        ctx.defer = defer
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

        wgrad = partial(
            _block_wgrad,
            trans_a=ctx.trans_a,
            trans_b=ctx.trans_b,
            out_dtype=ctx.out_dtype,
            config=ctx.config,
        )
        if ctx.defer is not None:
            _push_wgrad(ctx, wgrad, (a_col, a_col_scale, g_col, g_col_scale), "gemm_fp8 blockwise")
            grad_b = None
        else:
            grad_b = wgrad(a_col, a_col_scale, g_col, g_col_scale)

        return (
            grad_a,  # a
            grad_b,  # b
            None,  # a_t
            None,  # b_t
            None,  # trans_a
            None,  # trans_b
            None,  # out_dtype
            None,  # config
            None,  # defer
        )


def _mx1250_gemm(a, a_scale_inv, trans_a, b, b_scale_inv, trans_b, out_dtype, trans_c, **kwargs):
    """``_bgrad_gemm_fp8_impl_wrapper`` for the MXFP8 linear's GEMMs on gfx1250: the kernel is called directly where
    the dispatcher would pick it (no torch.library dispatch per call), else through the custom op. The default
    backend is FlyDSL whatever the caller's: hipBLASLt has no correct MX GEMM here."""
    accum = kwargs.get("inplace_add_to_out", False)
    out = kwargs.get("out") if accum else None
    assert not trans_a and trans_b and not trans_c and (out is not None or not accum)
    # allow_overwrite: a fused weight's main_grad has this wgrad as its only writer, so the first write of a step
    # may replace it (PRIMUS_TURBO_WGRAD_ACCUM_OVERWRITE_OUT); the custom op's path always adds.
    res = mx1250_gemm_direct(a, a_scale_inv, b, b_scale_inv, out_dtype, out, allow_overwrite=accum)
    if res is None:
        kwargs["default_backend"] = BackendType.FLYDSL.value
        args = (a, a_scale_inv, trans_a, b, b_scale_inv, trans_b, out_dtype, trans_c)
        return _bgrad_gemm_fp8_impl_wrapper(*args, **kwargs)
    return res if out is None else _get_dummy_wgrad(out.shape, out_dtype)


# The MX GEMM's recipes, built once at import: a ScalingRecipe built inside a compiled region is an opaque object whose
# fields traced code cannot read, while these module constants can be.
_MX_ROWS = ScalingRecipe()
_MX_TILES = ScalingRecipe(use_2d_block=True)
# ``fp4_backward=None`` means this: built at import, like the recipes, for traced code to read.
_DEFAULT_FP4_BACKWARD = Float4QuantConfig()


# M is a row dimension of the forward and dgrad GEMMs and the contraction of wgrad. The MXFP4 backends need it in
# multiples of 16 (hipBLASLt, AITER) or 64 (FlyDSL) as a row dimension, and the column quantizer zero-pads the
# activation's and the gradient's columns to a multiple of 128 itself, which is the wgrad contraction every
# backend gets. So the MXFP4 backward pads the tokens (M) to a multiple of 128 with zero rows before the forward
# quantizes them, and returns the first M rows. The forward rows and the dgrad rows are computed row by row, the
# zero rows add nothing to wgrad, and wgrad contracts over the same 128-padded length as in ``gemm_fp4``. 128
# rather than the 64 FlyDSL needs keeps that length, and so wgrad's summation, the one ``gemm_fp4`` runs.
# Aligned calls are not copied; an unaligned one copies x in forward, grad_out in backward and the output, and
# runs the GEMMs on up to 127 extra rows. (K % 32 is checked by the quantizer.)
_FP4_BACKWARD_TOKEN_ALIGN = 128
# N is the contraction size of dgrad, and the quantizer of the gradient (``grad_out [M, N]``) takes MXFP4
# blocks of 32 along it (a multiple of 32, not 16: N = 272 and N = 1008 fail in the backward).
_FP4_BACKWARD_N_MULTIPLE = 32
# The backward GEMMs write dX [M, K] (M rounded up to 128) and dW [N, K]. An FP4 GEMM output of 2**32 bytes or more
# (2**31 elements of a 16-bit output) is refused by the hipBLASLt and AITER backends (``FP4_GEMM_MAX_OUT_BYTES``), so
# dispatch runs it on FlyDSL. FlyDSL takes raw scales only, so with ``use_preshuffle`` no backend can run such a
# GEMM, and the op refuses the call in forward instead of failing in backward. Operand sizes are not limited:
# grad_out [M, N] past 2**31 elements runs on every backend.


def _padded_tokens(m):
    """The token count the MXFP4 backward runs on: ``m`` rounded up to ``_FP4_BACKWARD_TOKEN_ALIGN``."""
    return (m + _FP4_BACKWARD_TOKEN_ALIGN - 1) // _FP4_BACKWARD_TOKEN_ALIGN * _FP4_BACKWARD_TOKEN_ALIGN


def _pad_tokens(t: torch.Tensor, m_pad) -> torch.Tensor:
    """``t [M, C]`` with zero rows appended up to ``m_pad`` rows (``t`` itself when it has them already)."""
    if t.shape[0] == m_pad:
        return t
    return torch.nn.functional.pad(t, (0, 0, 0, m_pad - t.shape[0]))


def _fp4_backward_sr(config: Float8QuantConfig) -> bool:
    """An MXFP4 backward with stochastic rounding: it draws a host-side seed per call, so, as in ``gemm_fp4``,
    it stays on the untraced path."""
    return config.mxfp4_backward() and config.fp4_backward is not None and config.fp4_backward.use_gradient_sr


def _check_fp4_backward_call(
    a: torch.Tensor,
    b: torch.Tensor,
    trans_a: bool,
    trans_b: bool,
    config: Float8QuantConfig,
    out_dtype: torch.dtype,
    fuse_bgrad_accum_pattern: Optional[str] = None,
) -> None:
    """The forward-time checks of an MXFP4 backward, for a call that will have a backward (grad mode on and an
    operand that needs a gradient). Here, not in the autograd function: grad mode is off inside its forward.
    Eval and no_grad calls have no backward to fail, so they are not held to the backward's shape limits.
    The shapes are read as a [M, K] and b [N, K] only for that layout (trans_a=False, trans_b=True): the MX
    function refuses any other with its own message."""
    if (
        config.mxfp4_backward()
        and not trans_a
        and trans_b
        and torch.is_grad_enabled()
        and (getattr(a, "requires_grad", False) or getattr(b, "requires_grad", False))
        and not isinstance(a, QuantizedTensor)
        and not isinstance(b, QuantizedTensor)
    ):
        fp4_config = config.fp4_backward if config.fp4_backward is not None else _DEFAULT_FP4_BACKWARD
        main_grad = getattr(b, "main_grad", None) if fuse_bgrad_accum_pattern is not None else None
        _check_fp4_backward_servable(
            a,
            b,
            fp4_config.use_preshuffle,
            accum_dtype=None if main_grad is None else main_grad.dtype,
            out_dtype=out_dtype,
        )


def _check_fp4_backward_servable(
    a: torch.Tensor,
    b: torch.Tensor,
    use_preshuffle: bool = False,
    accum_dtype: Optional[torch.dtype] = None,
    out_dtype: Optional[torch.dtype] = None,
) -> None:
    """Raise at forward for a shape whose MXFP4 backward cannot run, instead of in backward.

    Only checked when a gradient is needed (the caller decides: grad mode is off inside ``Function.forward``).
    M is padded to a multiple of ``_FP4_BACKWARD_TOKEN_ALIGN`` (see there), so it needs no check; N must be a
    multiple of 32. With ``use_preshuffle``, dX [M, K] and dW [N, K] (of ``out_dtype``) must stay below
    ``FP4_GEMM_MAX_OUT_BYTES``: only AITER takes preshuffled operands, and it refuses larger outputs. dW must also
    stay below it when it is accumulated into a ``main_grad`` (of ``accum_dtype``) whose dtype is not the output's
    (``out_dtype``, the dW GEMM's dtype): FlyDSL accumulates only into the GEMM's own 16-bit dtype, and hipBLASLt,
    which takes the others, refuses larger outputs (an fp32 ``main_grad`` of 2**30 elements or more). The
    dispatcher judges the rest, and raises "No compatible backend" in backward.
    """
    m, n, k = a.shape[0], b.shape[0], a.shape[1]
    if out_dtype is None:
        out_dtype = torch.promote_types(a.dtype, b.dtype)
    if n % _FP4_BACKWARD_N_MULTIPLE:
        raise ValueError(
            f"gemm_fp8 with an MXFP4 backward needs N to be a multiple of {_FP4_BACKWARD_N_MULTIPLE} "
            f"(its backward cannot run otherwise), got N={n}"
        )
    if (
        accum_dtype is not None
        and n * k * accum_dtype.itemsize >= FP4_GEMM_MAX_OUT_BYTES
        and not (accum_dtype == out_dtype and out_dtype in (torch.bfloat16, torch.float16))
    ):
        raise ValueError(
            f"gemm_fp8 with an MXFP4 backward and fuse_bgrad_accum_pattern cannot accumulate its dW [N, K] = "
            f"{(n, k)}: {n * k} elements, into a {accum_dtype} main_grad with a {out_dtype} output. FlyDSL "
            "accumulates only into a main_grad of the output's 16-bit dtype, and hipBLASLt, which takes the "
            f"others, writes FP4 GEMM outputs of fewer than {FP4_GEMM_MAX_OUT_BYTES} (2**32) bytes. Keep this "
            "weight's main_grad in the output's dtype, or run it without fuse_bgrad_accum_pattern."
        )
    if not use_preshuffle:
        return
    for name, rows in (("dX [M, K]", _padded_tokens(m)), ("dW [N, K]", n)):
        if rows * k * out_dtype.itemsize >= FP4_GEMM_MAX_OUT_BYTES:
            raise ValueError(
                f"gemm_fp8 with an MXFP4 backward and fp4_backward.use_preshuffle=True cannot write its {name} = "
                f"{(rows, k)}: {rows * k} elements of {out_dtype}. Only AITER takes preshuffled operands, and it "
                f"writes FP4 GEMM outputs of fewer than {FP4_GEMM_MAX_OUT_BYTES} (2**32) bytes (2**31 16-bit "
                "elements). Use use_preshuffle=False (FlyDSL runs it), or split the micro-batch."
            )


def _mx_forward_fp4_backward(
    ctx,
    a: Union[torch.Tensor, QuantizedTensor],
    b: Union[torch.Tensor, QuantizedTensor],
    out_dtype: torch.dtype,
    config: Float8QuantConfig,
    fuse_bgrad_accum_pattern: Union[None, str],
) -> torch.Tensor:
    """MXFP8 forward whose backward runs ``gemm_fp4``'s MXFP4 GEMMs (``config.mxfp4_backward()``).

    One read of each operand yields the MXFP8 row copy the forward GEMM uses and the MXFP4 column copy
    ``gemm_fp4`` would have saved (same recipes, from ``_FP4_RECIPES``); only the MXFP4 columns are kept for
    backward. The tokens are padded to ``_FP4_BACKWARD_TOKEN_ALIGN`` first (see there). Raises where MXFP4
    cannot run: there is no fallback to an MXFP8 backward.
    """
    supported_mxfp4_backend, reason = check_mxfp4_support()
    if not supported_mxfp4_backend:
        raise RuntimeError(f"gemm_fp8 with an MXFP4 backward needs MXFP4 support: {reason}")
    if is_gfx1250():
        raise NotImplementedError("gemm_fp8 with an MXFP4 backward is not supported on gfx1250")
    if isinstance(a, QuantizedTensor) or isinstance(b, QuantizedTensor):
        raise NotImplementedError(
            "gemm_fp8 with an MXFP4 backward quantizes its operands itself: pass plain tensors, not QuantizedTensor"
        )
    if a.shape[1] != b.shape[1]:
        raise ValueError(f"a [M, K] and b [N, K] must share K, got {tuple(a.shape)} and {tuple(b.shape)}")

    fp4_config = config.fp4_backward if config.fp4_backward is not None else _DEFAULT_FP4_BACKWARD
    if fuse_bgrad_accum_pattern is not None and fp4_config.use_preshuffle:
        raise ValueError(
            "fuse_bgrad_accum_pattern needs fp4_backward.use_preshuffle=False: the accumulate epilogue "
            "lives in the hipBLASLt and FlyDSL backends, which take raw (non-preshuffled) scales"
        )

    # Pad only a contiguous operand: like gemm_fp4, this path refuses a non-contiguous one (the quantizer
    # raises) rather than copying it, and padding would copy it.
    m = a.shape[0]
    if m == 0:
        raise ValueError("gemm_fp8 with an MXFP4 backward needs at least one token, got a [0, K] activation")
    m_pad = _padded_tokens(m) if a.is_contiguous() else m
    a = _pad_tokens(a, m_pad)

    fp8_dtype = _get_fp8_dtype(config.format, True)
    recipes = _FP4_RECIPES[(fp4_config.use_preshuffle, False)]
    a_row, a_row_scale, a_col, a_col_scale = quantize_fp8_with_fp4_trans(
        a,
        fp8_dtype,
        config.granularity,
        block_size=config.block_size,
        scaling_recipe=_MX_ROWS,
        scaling_recipe_for_trans=recipes["a_t"],
        scale_rounding_mode=fp4_config.scale_rounding_mode,
    )
    b_row, b_row_scale, b_col, b_col_scale = quantize_fp8_with_fp4_trans(
        b,
        fp8_dtype,
        config.granularity,
        block_size=config.block_size,
        scaling_recipe=_MX_TILES,
        scaling_recipe_for_trans=recipes["b_t"],
        scale_rounding_mode=fp4_config.scale_rounding_mode,
    )

    # After the quantizers, which can raise (dtype, K): a failed call must not flag the weight.
    fuse_bgrad_accum, main_grad = _setup_fused_grad_accum(b, fuse_bgrad_accum_pattern)

    # NT layout
    out = gemm_fp8_impl(
        a_row,
        a_row_scale,
        False,
        b_row,
        b_row_scale,
        True,
        out_dtype,
        False,
        granularity=config.granularity.value,
        default_backend=_stage_backend(config, BackendType.FLYDSL),
    )

    ctx.save_for_backward(a_col, a_col_scale, b_col, b_col_scale)
    ctx.out_dtype = out_dtype
    ctx.config = config
    ctx.fp4_config = fp4_config
    ctx.fuse_bgrad_accum = fuse_bgrad_accum
    ctx.main_grad = main_grad
    ctx.tokens, ctx.tokens_padded = m, m_pad

    # A copy, not a view: an in-place op on a view made inside a custom Function raises in autograd, and the
    # padded buffer would otherwise stay alive as long as the output.
    return out if m_pad == m else out[:m].clone()


def _mx_wgrad(
    g_col,
    g_col_scale,
    a_col,
    a_col_scale,
    *,
    out_dtype,
    config,
    fuse_bgrad_accum=False,
    main_grad=None,
):
    """The MXFP8 wgrad GEMM of ``FP8GemmMXFunction``, shared by the immediate backward and a deferred task."""
    return (_mx1250_gemm if is_gfx1250() else _bgrad_gemm_fp8_impl_wrapper)(
        g_col,
        g_col_scale,
        False,
        a_col,
        a_col_scale,
        True,
        out_dtype,
        False,
        granularity=config.granularity.value,
        default_backend=_stage_backend(
            config, BackendType.HIPBLASLT if fuse_bgrad_accum else BackendType.FLYDSL
        ),
        inplace_add_to_out=fuse_bgrad_accum,
        out=main_grad,
    )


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
        defer: Optional[WgradDefer] = None,
    ):
        supported_mxfp8_backend, reason = check_mxfp8_support()
        assert supported_mxfp8_backend, reason
        ctx.defer = defer

        assert trans_a == False and trans_b == True, "trans_a has to be False and trans_b has to be True"

        ctx.fp4_config = None  # the MXFP4 backward sets it
        if config.mxfp4_backward():
            return _mx_forward_fp4_backward(ctx, a, b, out_dtype, config, fuse_bgrad_accum_pattern)

        # gfx1250's MX GEMM reads one operand layout: its recipes, or NotImplementedError before b is marked
        who, fuse = "gemm_fp8 (MX_BLOCKWISE)", fuse_bgrad_accum_pattern
        mx1250 = is_gfx1250() and mx1250_recipes(who, config, out_dtype, a, a_t, b, b_t, fuse=fuse)
        if defer is not None and mx1250:
            raise ValueError(
                "gemm_fp8 (MX_BLOCKWISE): wgrad_sink is not supported on the gfx1250 operand layout "
                "(not validated for a deferred weight gradient)"
            )
        fuse_bgrad_accum, main_grad = _setup_fused_grad_accum(b, fuse_bgrad_accum_pattern)

        # Scale preshuffle is NOT done here: the quant emits raw E8M0 [dim, K//32]
        # scales and each GEMM backend implicitly preshuffles right before its own
        # kernel (FlyDSL fuses it into the gemm launch / turbo 16x4 / hipBLASLt vendor).
        fp8_dtype = _get_fp8_dtype(config.format, True)
        granularity = config.granularity
        block_size = config.block_size

        a_scaling_recipe = _MX_ROWS
        a_t_scaling_recipe, b_scaling_recipe = a_scaling_recipe, _MX_TILES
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

        if ctx.fp4_config is not None:
            # The padded rows' output gradient is zero, so they add nothing to dW; their dX rows are dropped.
            grad_out = _pad_tokens(grad_out.reshape(ctx.tokens, -1).contiguous(), ctx.tokens_padded)
            grad_a, grad_b = _fp4_mx_backward(
                grad_out,
                a_col,
                a_col_scale,
                b_col,
                b_col_scale,
                ctx.out_dtype,
                ctx.fp4_config,
                need_a=ctx.needs_input_grad[0],
                need_b=ctx.needs_input_grad[1],
                fuse_bgrad_accum=ctx.fuse_bgrad_accum,
                main_grad=ctx.main_grad,
                defer=ctx.defer,
            )
            if grad_a is not None and ctx.tokens_padded != ctx.tokens:
                grad_a = grad_a[: ctx.tokens]
            return grad_a, grad_b, None, None, None, None, None, None, None, None

        grad_out_dtype = _get_fp8_dtype(ctx.config.format, False)
        # reshape (not view): the dual-cast quant kernel asserts a contiguous input;
        # a strided grad_out (e.g. a transpose/slice upstream) would trip it.
        grad_out = grad_out.reshape(grad_out.shape[0], -1).contiguous()

        # gfx1250: grad_out's two copies are A operands of its MX GEMMs
        mx1250 = is_gfx1250()
        g_scaling_recipe = MX_A if mx1250 else _MX_ROWS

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

        wgrad = partial(_mx_wgrad, out_dtype=ctx.out_dtype, config=ctx.config)
        if ctx.defer is not None:
            _push_wgrad(ctx, wgrad, (g_col, g_col_scale, a_col, a_col_scale), "gemm_fp8 mxfp8")
            grad_b = None
        else:
            grad_b = wgrad(
                g_col,
                g_col_scale,
                a_col,
                a_col_scale,
                fuse_bgrad_accum=ctx.fuse_bgrad_accum,
                main_grad=ctx.main_grad,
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
            None,  # defer
        )


class FP8GemmTensorMXFP4BwdFunction(torch.autograd.Function):
    """``out = x @ w.T``: a tensorwise FP8 forward (E4M3, one scale per operand) and an MXFP4 backward on the 16-point
    Hadamard (the "h16_all" recipe: the output gradient, the weight and the activation, each rotated along its contraction
    axis, 1x32 blocks, E8M0 scales, round to nearest).

    Each operand is cast and packed by ``quantize_fp8_mxfp4_h16_dual_impl`` with the input or the weight slot of a
    ``ForwardDelayedScalingState``, as ``FP8GemmTensorFunction`` casts its own: with the stored scale once the operand is
    ready (one fused FP8 row pack and MXFP4 column pack), measuring its own amax until then, recording the amax of what it
    casts for the recipe's next ``step()``. The output-gradient slot of the state is not read: the backward casts no gradient
    in FP8. M is zero-padded to 256 rows before the casts and the output is sliced back, so the padded rows cost no amax and
    the activation's column pack covers them as zeros.

    Saved for the backward: the two column packs (the weight's for the data gradient, the activation's for the weight
    gradient), each made only for the gradient that reads it (``ctx.needs_input_grad``), and none without a backward.
    No scale is saved, so a recipe ``step()`` between a forward and its backward changes nothing the backward reads.

    A weight that is an ``FP8H16PrequantizedWeight`` (the gathered packs of an FSDP2 pre-quantized gather) is not packed:
    the forward GEMM reads its FP8 rows and its own scale (``gemm_fp8_h16_prequant_w_fwd_impl``), the backward its column
    planes (``gemm_mxfp4_h16_bwd_prequant_w_impl``), and ``scale_w``, ``amax_w`` and ``ready_w`` are not read. What is saved
    for the backward is then the weight tensor (it holds the planes) and the activation's column pack. Every
    kernel the function reaches is a registered op with a fake, and the state's tensors are plain arguments, so Dynamo traces
    it into the caller's graph (``torch.compile(fullgraph=True)``); an operand turning ready is a recompile.
    """

    @staticmethod
    def forward(
        ctx,
        x: torch.Tensor,
        w: torch.Tensor,
        config: Float8QuantConfig,
        scale_x: Optional[torch.Tensor],
        scale_w: Optional[torch.Tensor],
        amax_x: Optional[torch.Tensor],
        amax_w: Optional[torch.Tensor],
        ready_x: bool,
        ready_w: bool,
        want_grad: bool,
    ):
        m = x.shape[0]
        mp = _padded_rows(m)
        x = _pad_rows(x.contiguous(), mp)
        prequant = isinstance(w, FP8H16PrequantizedWeight)
        ctx.prequant_w = prequant
        # the weight's column pack feeds the data gradient and the activation's the weight gradient
        pack_x = want_grad and ctx.needs_input_grad[1]
        # a ready operand casts with the state's scale; one that is not casts with its own and records its amax beside it
        x_fp8, x_scale_inv, x_col, x_col_s = quantize_fp8_mxfp4_h16_dual_impl(
            x, scale_x if ready_x else None, amax_x, pack_x
        )
        backend = _stage_backend(config, BackendType.FLYDSL)
        if prequant:
            # the weight arrived packed (the gathered FP8 rows and column planes): nothing to pack, and no weight scale of the state to read
            out = gemm_fp8_h16_prequant_w_fwd_impl(x_fp8, x_scale_inv, w, backend)
        else:
            w = w.contiguous()
            w_fp8, w_scale_inv, w_col, w_col_s = quantize_fp8_mxfp4_h16_dual_impl(
                w, scale_w if ready_w else None, amax_w, want_grad and ctx.needs_input_grad[0]
            )
            out = gemm_fp8_impl(
                x_fp8,
                x_scale_inv,
                False,
                w_fp8,
                w_scale_inv,
                True,
                torch.bfloat16,
                False,
                granularity=ScalingGranularity.TENSORWISE.value,
                default_backend=backend,
            )
        if mp != m:
            out = out[:m]
        if want_grad:
            if prequant:
                ctx.save_for_backward(w, x_col, x_col_s)
            else:
                ctx.save_for_backward(w_col, w_col_s, x_col, x_col_s)
        return out

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        want_dgrad, want_wgrad = ctx.needs_input_grad[0], ctx.needs_input_grad[1]
        # the one conversion, here where its cost is visible: the incoming gradient may be an expanded or non-bf16 view
        grad_out = grad_out.to(torch.bfloat16).contiguous()
        if ctx.prequant_w:
            w, x_col, x_col_s = ctx.saved_tensors
            grad_x, grad_w = gemm_mxfp4_h16_bwd_prequant_w_impl(
                grad_out, w, x_col, x_col_s, want_dgrad, want_wgrad
            )
        else:
            w_col, w_col_s, x_col, x_col_s = ctx.saved_tensors
            grad_x, grad_w = gemm_mxfp4_h16_bwd_impl(
                grad_out, w_col, w_col_s, x_col, x_col_s, want_dgrad, want_wgrad
            )
        return (
            grad_x if want_dgrad else None,  # x
            grad_w if want_wgrad else None,  # w
            None,  # config
            None,  # scale_x
            None,  # scale_w
            None,  # amax_x
            None,  # amax_w
            None,  # ready_x
            None,  # ready_w
            None,  # want_grad
        )


@torch.compiler.assume_constant_result  # traced by the MXFP4-backward route; the answer is fixed per device
def _is_gfx950_operand_device(device: torch.device) -> bool:
    return is_gfx950_device(device)


def _gemm_fp8_mxfp4_h16(
    a: Union[torch.Tensor, QuantizedTensor, QuantizedTensorPair],
    b: Union[torch.Tensor, QuantizedTensor, QuantizedTensorPair],
    trans_a: bool,
    trans_b: bool,
    out_dtype: Union[torch.dtype, None],
    config: Float8QuantConfig,
    fuse_bgrad_accum_pattern: Union[None, str],
    scaling_state: Optional[DelayedScalingState],
) -> torch.Tensor:
    """``gemm_fp8`` for a ``TENSORWISE`` config with an MXFP4 backward (``dgrad_format`` / ``wgrad_format`` = ``E2M1_X2``,
    ``DELAYED``, E4M3: all of that is validated by ``Float8QuantConfig``): ``a [M, K] @ b [N, K].T`` on
    ``FP8GemmTensorMXFP4BwdFunction``. ``b`` may be an ``FP8H16PrequantizedWeight`` (the gathered packs of an FSDP2
    pre-quantized gather, ``quantization_fp8_h16_prequant``): it is read as it is and carries its own scale, so the state is
    one made for ``operands=("input",)``, used for the activation only. Every refusal names the argument or the config field
    and comes before anything is packed."""
    if scaling_state is None:
        raise ValueError(
            "gemm_fp8 takes a scaling_state with a ScalingStrategy.DELAYED config and only then, "
            f"got strategy={config.strategy} and scaling_state=None"
        )
    if not isinstance(scaling_state, ForwardDelayedScalingState):
        raise TypeError(
            "gemm_fp8 with an MXFP4 backward (Float8QuantConfig dgrad_format / wgrad_format = E2M1_X2) takes a "
            "ForwardDelayedScalingState (primus_turbo.pytorch.core.make_forward_state(recipe, config, device)) as "
            "scaling_state: the state of DelayedScaling.make_state also holds an output-gradient slot that this "
            f"GEMM never records, got {type(scaling_state).__name__}"
        )
    if scaling_state.format != config.format:
        raise ValueError(
            f"scaling_state was made for format {scaling_state.format}, but the config's format is {config.format}"
        )
    prequant = isinstance(b, FP8H16PrequantizedWeight)
    if prequant:
        if scaling_state.operands != FORWARD_OPERANDS[:1]:
            raise ValueError(
                "an FP8H16PrequantizedWeight carries its own scale, so scaling_state is for the input only: make it with "
                f"make_forward_state(recipe, config, device, operands=('input',)), got operands={scaling_state.operands} (a "
                "weight slot that nothing records into would keep the state on the recipe's waiting list)"
            )
    elif scaling_state.operands != FORWARD_OPERANDS:
        raise ValueError(
            "gemm_fp8 with an MXFP4 backward casts the input and the weight with scaling_state, which was made for "
            f"operands={scaling_state.operands}; an input-only state is for a weight that carries its own scale "
            "(an FP8H16PrequantizedWeight)"
        )
    if isinstance(a, FP8H16PrequantizedWeight):
        raise ValueError(
            "an FP8H16PrequantizedWeight is only the weight operand (b) of the MXFP4 backward, not the activation (a)"
        )
    if isinstance(a, (QuantizedTensor, QuantizedTensorPair)) or isinstance(
        b, (QuantizedTensor, QuantizedTensorPair)
    ):
        raise ValueError(
            "the MXFP4 backward (Float8QuantConfig dgrad_format / wgrad_format = E2M1_X2) takes plain bf16 tensors, or an "
            "FP8H16PrequantizedWeight as the weight: QuantizedTensor / QuantizedTensorPair pre-quantized operands are not "
            "supported"
        )
    if trans_a or not trans_b:
        raise ValueError(
            "the MXFP4 backward (Float8QuantConfig dgrad_format / wgrad_format = E2M1_X2) takes a [M, K] by a [N, K] "
            f"weight: needs trans_a=False and trans_b=True, got trans_a={trans_a}, trans_b={trans_b}."
        )
    if fuse_bgrad_accum_pattern is not None:
        raise ValueError(
            f"fuse_bgrad_accum_pattern={fuse_bgrad_accum_pattern!r} is not supported with an MXFP4 backward "
            "(Float8QuantConfig dgrad_format / wgrad_format = E2M1_X2): its weight gradient is returned, not "
            "accumulated into main_grad."
        )
    if out_dtype is not None and out_dtype != torch.bfloat16:
        raise ValueError(f"the MXFP4 backward (E2M1_X2) has a bf16 output, got out_dtype={out_dtype}")
    if not _is_gfx950_operand_device(a.device):  # the FlyDSL packers and the MXFP4 backward GEMMs
        raise RuntimeError(
            "the MXFP4 backward (Float8QuantConfig dgrad_format / wgrad_format = E2M1_X2) requires a gfx950 device "
            f"(the FlyDSL kernels), got {a.device}."
        )
    if scaling_state.device != a.device:
        raise ValueError(f"scaling_state is on {scaling_state.device} but the operands are on {a.device}")
    err = fp8_h16_operands_error(a, b)
    if err is not None:
        raise ValueError(f"FP8 forward with an MXFP4 backward (Float8QuantConfig E2M1_X2 backward): {err}")

    want_grad = torch.is_grad_enabled() and (a.requires_grad or b.requires_grad)
    return FP8GemmTensorMXFP4BwdFunction.apply(a, b, config, *forward_cast_args(scaling_state), want_grad)


def gemm_fp8(
    a: Union[torch.Tensor, QuantizedTensor, QuantizedTensorPair],
    b: Union[torch.Tensor, QuantizedTensor, QuantizedTensorPair],
    trans_a: bool = False,
    trans_b: bool = False,
    out_dtype: Union[torch.dtype, None] = None,
    config: Union[Float8QuantConfig, None] = None,
    fuse_bgrad_accum_pattern: Union[None, str] = None,
    scaling_state: Optional[DelayedScalingState] = None,
    *,
    wgrad_sink=None,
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
            the recipe's next ``step()``. ``a`` and ``b`` must be plain tensors. With an MXFP4
            backward the output gradient is not cast in FP8 and the state must be a
            ``ForwardDelayedScalingState`` (``make_forward_state``), which holds the input
            and the weight scale only.
        wgrad_sink: Defers the weight gradient (keyword-only; every granularity and the MX_BLOCKWISE MXFP4
            backward; ``ValueError`` with the tensorwise forward on an MXFP4 backward, whose route returns the
            gradient the ordinary way). An object with ``push(task)``: backward quantizes the output gradient
            (ROWWISE: along its last axis only) and runs the dX GEMM as usual but, instead of the dW GEMM, pushes a
            :class:`~primus_turbo.pytorch.core.deferred_wgrad.WgradTask` and returns no gradient for ``b``; the
            task's ``compute()`` runs the same dW call later, with the same operands, and the caller hands the
            result to ``b``. With ROWWISE the task also holds the bf16 output gradient until ``compute()`` or
            ``release()``, because the quantization along the other axis happens inside the task (the other
            granularities hold already-quantized copies, a smaller footprint). ``b`` must be a leaf ``Parameter``
            (``ValueError`` otherwise, also for a ``QuantizedTensor`` / ``QuantizedTensorPair`` weight and with
            ``fuse_bgrad_accum_pattern``). The call runs outside ``torch.compile`` (a graph break). On gfx1250
            an MX_BLOCKWISE call is refused (``ValueError``: its operand layout is not validated for a deferred
            weight gradient). Defaults to None: the ordinary autograd path, unchanged.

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

    MXFP4 backward (``config.dgrad_format == config.wgrad_format == Format.E2M1_X2``, gfx950): the
    MXFP4 recipe follows the forward granularity, and only MX_BLOCKWISE and TENSORWISE (below) have one for now.
    With MX_BLOCKWISE the forward stays MXFP8, and dgrad / wgrad run as ``gemm_fp4``'s MXFP4 GEMMs with its recipes
    (16-point RHT on the wgrad columns, 2-D weight blocks, optional gradient stochastic rounding),
    configured by ``config.fp4_backward``. Only the MXFP4 column copies are saved for backward.
    Constraints of the MX_BLOCKWISE mode: operands are plain, contiguous bfloat16 / float16 tensors (not ``QuantizedTensor``,
    and no float32 as the all-MXFP8 path takes; a non-contiguous operand raises from the
    quantizer (``ValueError`` here, ``AssertionError`` in ``gemm_fp4``) and is not copied, unlike in the
    all-MXFP8 path), N a multiple of 32
    (checked in forward when a gradient is needed; the MXFP4 backward cannot run other sizes), K a multiple
    of 32. Backward outputs (dX [M, K], dW [N, K]) of 2**31 elements or more run on FlyDSL; where it cannot take
    them (``use_preshuffle``, or accumulation into a ``main_grad`` of another dtype than the output, from 2**30
    elements of fp32) the forward raises. Any M of at least
    1 runs: a token count off a multiple of 128 is padded with zero
    rows inside the op; the output is copied back without them, and dX is a view of the padded gradient's
    first M rows. The zero rows contribute exactly zero, and the gradients equal ``gemm_fp4``'s bytes where
    both run the same library (not with ``default_backend=FLYDSL`` at M off a multiple of 64, which
    ``gemm_fp4`` cannot run on FlyDSL). With stochastic rounding they match under the same seed with
    ``use_preshuffle``, and without it for M a multiple of 64: below that ``gemm_fp4`` quantizes a bf16
    gradient with another kernel than the padded op, and the rounding draws differ.
    Other shapes ``gemm_fp4`` cannot run still fail in backward with the dispatcher's
    "No compatible backend". ``config.default_backend`` then covers the forward
    GEMM only; the backward GEMMs read ``config.fp4_backward.default_backend``. An unsupported device
    raises instead of falling back to an MXFP8 backward (gfx942: through the MXFP8 support assert).
    Like ``gemm_fp4``, the backward skips the gradient autograd does not need: with
    ``fuse_bgrad_accum_pattern="megatron"`` a weight that has ``requires_grad=False`` is still flagged
    ``grad_added_to_main_grad`` in forward, and its ``main_grad`` is no longer accumulated into.

    MXFP4 backward on a TENSORWISE forward (``Float8QuantConfig`` allows it with ``ScalingStrategy.DELAYED``, E4M3 and the
    default ``fp4_backward`` only): the forward is a tensorwise E4M3 GEMM cast with the scales of a
    ``ForwardDelayedScalingState`` (``scaling_state=``, made with ``primus_turbo.pytorch.core.make_forward_state``), and
    the backward is the "h16_all" recipe: the output gradient, the weight and the activation each rotated with the
    16-point Hadamard along their contraction axis, 1x32 blocks, E8M0 scales, round to nearest, in two FlyDSL MXFP4 GEMMs.
    Plain bf16 ``a [M, K]`` by ``b [N, K]`` (``trans_a=False``, ``trans_b=True``), a bf16 output, gfx950, N and K
    multiples of 256 and any M of at least 1 (zero-padded to 256 rows inside), no ``fuse_bgrad_accum_pattern``. The
    forward GEMM is FlyDSL unless ``config.default_backend`` names another backend. A call whose operand is not yet ready
    casts it dynamically and records its amax, as a DELAYED call does. ``b`` may also be an ``FP8H16PrequantizedWeight``, the
    gathered FP8 rows and MXFP4 column planes of an FSDP2 pre-quantized gather
    (``primus_turbo.pytorch.ops.fp8_prequant``): the forward reads its FP8 rows and its own scale, the backward its column
    planes, nothing is packed, and the ``scaling_state`` is made for ``operands=("input",)`` and used for the activation only.

    torch.compile: a TENSORWISE call (with an MXFP4 backward too), and an MX_BLOCKWISE call off gfx1250 with bf16 / fp16
    operands and output, on plain tensors and without ``fuse_bgrad_accum_pattern``, is traced
    into the caller's graph, the MX_BLOCKWISE one with an MXFP4 backward too unless it rounds stochastically. Every
    other call (other granularities, gfx1250 MX, MX on other operand or output dtypes,
    ``QuantizedTensor`` / ``QuantizedTensorPair`` inputs, fused gradient accumulation, an MXFP4
    backward with stochastic rounding) runs outside it, as a graph break. A
    DELAYED call is traced with its state's tensors as graph inputs; its operands turning ready is a recompile,
    normally one, at the first recipe step.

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
    if config.mxfp4_backward() and config.granularity == ScalingGranularity.TENSORWISE:
        # The one TENSORWISE forward with an MXFP4 backward (``Float8QuantConfig`` allows it with DELAYED scaling only):
        # its own function and state, not the all-FP8 ``FP8GemmTensorFunction`` below, whose backward would cast the
        # output gradient in FP8.
        if wgrad_sink is not None:
            raise ValueError(
                "gemm_fp8: wgrad_sink is not supported with the tensorwise forward on an MXFP4 backward: that "
                "route returns the weight gradient the ordinary way, so the gradient would not be deferred "
                "(use an MX_BLOCKWISE config for a deferred MXFP4 backward)"
            )
        return _gemm_fp8_mxfp4_h16(
            a, b, trans_a, trans_b, out_dtype, config, fuse_bgrad_accum_pattern, scaling_state
        )
    plain_operands = not isinstance(a, (QuantizedTensor, QuantizedTensorPair)) and not isinstance(
        b, (QuantizedTensor, QuantizedTensorPair)
    )
    if (config.strategy == ScalingStrategy.DELAYED) != (scaling_state is not None):
        raise ValueError(
            "gemm_fp8 takes a scaling_state with a ScalingStrategy.DELAYED config and only then, "
            f"got strategy={config.strategy} and scaling_state={scaling_state!r}"
        )
    if scaling_state is not None and not isinstance(scaling_state, DelayedScalingState):
        raise TypeError(
            "gemm_fp8 takes a DelayedScalingState (made by DelayedScaling.make_state) as scaling_state, "
            f"got {type(scaling_state).__name__}"
        )
    if scaling_state is not None and not plain_operands:
        raise ValueError("delayed scaling takes plain tensors: pre-quantized operands carry their own scales")
    if scaling_state is not None and scaling_state.format != config.format:
        raise ValueError(
            f"scaling_state was made for format {scaling_state.format}, "
            f"but the config's format is {config.format}"
        )

    plain = fuse_bgrad_accum_pattern is None and wgrad_sink is None and plain_operands
    if plain and config.granularity == ScalingGranularity.TENSORWISE:
        assert a.ndim == 2, "Only 2D tensors are supported"
        assert b.ndim == 2, "Only 2D tensors are supported"
        if out_dtype is None:
            out_dtype = torch.promote_types(a.dtype, b.dtype)
        return FP8GemmTensorFunction.apply(
            a,
            b,
            None,
            None,
            trans_a,
            trans_b,
            out_dtype,
            config,
            None,
            None,
            *_delayed_scaling_args(scaling_state),
        )
    if (
        plain
        and config.granularity == ScalingGranularity.MX_BLOCKWISE
        and not is_gfx1250()
        and a.dtype in (torch.bfloat16, torch.float16)
        and b.dtype in (torch.bfloat16, torch.float16)
        and (out_dtype or torch.promote_types(a.dtype, b.dtype)) in (torch.bfloat16, torch.float16)
        and not _fp4_backward_sr(config)
    ):
        # On plain tensors the MX path builds no QuantizedTensor: its quantizes and GEMMs are registered ops, so
        # it stays in the caller's graph. gfx1250 keeps the untraced path, and so does an output dtype the MX
        # GEMMs do not write (the output gradient has that dtype).
        assert a.ndim == 2, "Only 2D tensors are supported"
        assert b.ndim == 2, "Only 2D tensors are supported"
        if out_dtype is None:
            out_dtype = torch.promote_types(a.dtype, b.dtype)
        _check_fp4_backward_call(a, b, trans_a, trans_b, config, out_dtype)
        return FP8GemmMXFunction.apply(a, b, None, None, trans_a, trans_b, out_dtype, config, None, None)

    return _gemm_fp8_untraced(
        a, b, trans_a, trans_b, out_dtype, config, fuse_bgrad_accum_pattern, scaling_state, wgrad_sink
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
    wgrad_sink=None,
) -> torch.Tensor:
    # With a sink: validate first (before anything is quantized or flagged) and apply to a detached weight.
    b, defer = prepare_wgrad_sink(
        wgrad_sink,
        b,
        op="gemm_fp8",
        fuse_bgrad_accum_pattern=fuse_bgrad_accum_pattern,
        quantized_weight=isinstance(b, (QuantizedTensor, QuantizedTensorPair)),
    )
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
            defer,
            *_delayed_scaling_args(scaling_state),
        )
    elif config.granularity == ScalingGranularity.MX_BLOCKWISE:
        _check_fp4_backward_call(
            a_data, b_data, trans_a, trans_b, config, out_dtype, fuse_bgrad_accum_pattern
        )
        return FP8GemmMXFunction.apply(
            a_data,
            b_data,
            a_data_t,
            b_data_t,
            trans_a,
            trans_b,
            out_dtype,
            config,
            fuse_bgrad_accum_pattern,
            defer,
        )

    # The remaining granularities silently ignore the flag rather than fusing, which
    # would leave main_grad unwritten and the weight without a gradient.
    assert fuse_bgrad_accum_pattern is None, (
        f"fuse_bgrad_accum_pattern is not supported for {config.granularity}"
    )
    if config.granularity == ScalingGranularity.ROWWISE:
        return FP8GemmRowFunction.apply(
            a_data, b_data, a_data_t, b_data_t, trans_a, trans_b, out_dtype, config, defer
        )
    elif config.granularity == ScalingGranularity.BLOCKWISE:
        return FP8GemmBlockFunction.apply(
            a_data, b_data, a_data_t, b_data_t, trans_a, trans_b, out_dtype, config, defer
        )
    else:
        raise ValueError(f"Unsupported FP8 ScalingGranularity: {config.granularity}")
