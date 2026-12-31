###############################################################################
# Copyright (c) 2025, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

from typing import Optional, Tuple, Union

import torch

from primus_turbo.common.backend import BackendType
from primus_turbo.common.operand_format import mx
from primus_turbo.pytorch.core import grad_ownership
from primus_turbo.pytorch.core.low_precision import (
    Float8QuantConfig,
    ScalingGranularity,
    ScalingRecipe,
    check_mxfp8_support,
)
from primus_turbo.pytorch.core.quantized_tensor import (
    QuantizedTensor,
    QuantizedTensorPair,
    check_quantized_tensor,
)
from primus_turbo.pytorch.ops.gemm.bf16 import _out_shape
from primus_turbo.pytorch.ops.gemm.dispatch import api as dispatch
from primus_turbo.pytorch.ops.quantization.dispatch import api as quantization_dispatch
from primus_turbo.pytorch.ops.quantization.fp8_fp4 import (
    quantize_fp8,
    quantize_fp8_with_trans,
    quantize_mxfp8_impl,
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
# Every granularity's forward GEMM runs through the op, eagerly and under torch.compile.
GEMM_FP8_KEPT_OPS = ("primus_turbo::gemm_fp8_impl",)


# The products as operators of the "primus_turbo" library: torch.compile traces a call as one node, by the
# shape its fake function returns, and the choice of a kernel is made when the node runs. ``default_backend``: the
# ``BackendType`` value of the backend the user's config wants tried first, None for the operator's own default.


def _preferred(default_backend: Optional[int]) -> Optional[BackendType]:
    return None if default_backend is None else BackendType(default_backend)


def _config_backend(config) -> Optional[int]:
    """The backend the config wants tried first, as the custom ops take it."""
    return None if config.default_backend is None else config.default_backend.value


@torch.library.custom_op("primus_turbo::gemm_fp8_impl", mutates_args=(), device_types="cuda")
def gemm_fp8_impl(
    a: torch.Tensor,
    a_scale_inv: torch.Tensor,
    trans_a: bool,
    b: torch.Tensor,
    b_scale_inv: torch.Tensor,
    trans_b: bool,
    out_dtype: torch.dtype,
    trans_c: bool,
    granularity: int,
    default_backend: Optional[int],
) -> torch.Tensor:
    """``op(a) @ op(b)``, transposed when ``trans_c``."""
    return dispatch.gemm_fp8(
        a,
        a_scale_inv,
        trans_a,
        b,
        b_scale_inv,
        trans_b,
        out_dtype,
        trans_c,
        ScalingGranularity(granularity),
        _preferred(default_backend),
    )


@gemm_fp8_impl.register_fake
def gemm_fp8_impl_meta(
    a: torch.Tensor,
    a_scale_inv: torch.Tensor,
    trans_a: bool,
    b: torch.Tensor,
    b_scale_inv: torch.Tensor,
    trans_b: bool,
    out_dtype: torch.dtype,
    trans_c: bool,
    granularity: int,
    default_backend: Optional[int],
) -> torch.Tensor:
    return torch.empty(*_out_shape(a, trans_a, b, trans_b, trans_c), dtype=out_dtype, device=a.device)


@torch.library.custom_op("primus_turbo::gemm_fp8_accum_impl", mutates_args={"out"}, device_types="cuda")
def gemm_fp8_accum_impl(
    a: torch.Tensor,
    a_scale_inv: torch.Tensor,
    trans_a: bool,
    b: torch.Tensor,
    b_scale_inv: torch.Tensor,
    trans_b: bool,
    out_dtype: torch.dtype,
    trans_c: bool,
    granularity: int,
    out: torch.Tensor,
    default_backend: Optional[int],
    allow_overwrite: bool = False,
) -> None:
    """``out += op(a) @ op(b)``, transposed when ``trans_c``.

    ``allow_overwrite``: ``out`` is a weight's main_grad with this wgrad as its only writer, so the first write of a
    step may replace it (``grad_ownership.first_write_stores``, ``PRIMUS_TURBO_WGRAD_ACCUM_OVERWRITE_OUT``)."""
    may_store = grad_ownership.first_write_stores(out, allow_overwrite)
    stored = dispatch.gemm_fp8_add(
        a,
        a_scale_inv,
        trans_a,
        b,
        b_scale_inv,
        trans_b,
        out_dtype,
        trans_c,
        ScalingGranularity(granularity),
        out,
        _preferred(default_backend),
        may_store=may_store,
    )
    if stored:
        # Recorded after the launch: the consumer skips clearing only the slices that were really replaced.
        grad_ownership.record_overwrite(out, first_write=True)


@gemm_fp8_accum_impl.register_fake
def gemm_fp8_accum_impl_meta(
    a: torch.Tensor,
    a_scale_inv: torch.Tensor,
    trans_a: bool,
    b: torch.Tensor,
    b_scale_inv: torch.Tensor,
    trans_b: bool,
    out_dtype: torch.dtype,
    trans_c: bool,
    granularity: int,
    out: torch.Tensor,
    default_backend: Optional[int],
    allow_overwrite: bool = False,
) -> None:
    shape = _out_shape(a, trans_a, b, trans_b, trans_c)
    assert tuple(out.shape) == shape, f"out shape {tuple(out.shape)} must equal {shape}"


@torch.compiler.assume_constant_result  # traced by the tensorwise path; the answer is fixed per device
def _nt_gradients(trans_a: bool, trans_b: bool) -> bool:
    """Whether the backward of a tensorwise GEMM computes NT products of transposed operands."""
    return not trans_a and trans_b and dispatch.prefers_nt()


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
    default_backend: Optional[int],
    inplace_add_to_out: bool = False,
    out: Optional[torch.Tensor] = None,
    allow_overwrite: bool = False,
    weight_dtype: Optional[torch.dtype] = None,
) -> torch.Tensor:
    """Run the wgrad GEMM, accumulating into ``out`` when asked to (``allow_overwrite``: see
    ``gemm_fp8_accum_impl``).

    Returns the weight gradient for autograd, or a dummy buffer when the wgrad went
    straight into ``out``: forward already flagged the weight, so the training
    framework's own accumulation step stands down. Megatron still expects a tensor
    rather than None there, so its backward hooks stay on the main thread; the
    contents are never read. It is handed back in the weight's own dtype (``weight_dtype``), since a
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
    gemm_fp8_accum_impl(
        *inputs, out=out, default_backend=default_backend, allow_overwrite=allow_overwrite, **options
    )

    return _get_dummy_wgrad(out.shape, weight_dtype)


def _quantize_tensorwise_operand(
    x: Union[torch.Tensor, QuantizedTensor], fp8_dtype: torch.dtype, config: Float8QuantConfig
) -> Tuple[torch.Tensor, torch.Tensor]:
    """``(qdata, scale_inv)`` of a tensorwise GEMM operand, quantizing ``x`` unless it already is."""
    if isinstance(x, QuantizedTensor):
        check_quantized_tensor(x, config)
        return x.qdata, x.scale_inv
    return quantize_fp8(x, fp8_dtype, ScalingGranularity.TENSORWISE)


def _transpose_tensorwise(qdata: torch.Tensor) -> torch.Tensor:
    # One scale for the whole tensor, so transposing the FP8 data is exact.
    return torch.ops.primus_turbo_cpp_extension.transpose_2d(qdata.contiguous(), 0, 1)


class FP8GemmTensorFunction(torch.autograd.Function):
    """Tensorwise FP8 GEMM.

    Operands travel as plain ``(qdata, scale_inv)`` tensors, and only operands that
    arrive pre-quantized are ``QuantizedTensor``s, so Dynamo can trace this function
    when ``a`` and ``b`` are plain tensors (``gemm_fp8`` then leaves it in the graph).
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
    ):
        use_nt_layout_gemm_in_bwd = _nt_gradients(trans_a, trans_b)
        fuse_bgrad_accum, main_grad = _setup_fused_grad_accum(b, fuse_bgrad_accum_pattern)
        fwd_dtype = _get_fp8_dtype(config.format, True)
        default_backend = _config_backend(config)

        a_fp8, a_scale_inv = _quantize_tensorwise_operand(a, fwd_dtype, config)
        b_fp8, b_scale_inv = _quantize_tensorwise_operand(b, fwd_dtype, config)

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
        ctx.save_for_backward(a_fp8, a_scale_inv, b_fp8, b_scale_inv)

        ctx.trans_a = trans_a
        ctx.trans_b = trans_b
        ctx.out_dtype = out_dtype
        ctx.grad_out_dtype = _get_fp8_dtype(config.format, False)
        ctx.default_backend = default_backend
        ctx.use_nt_layout_gemm_in_bwd = use_nt_layout_gemm_in_bwd
        ctx.fuse_bgrad_accum = fuse_bgrad_accum
        ctx.main_grad = main_grad
        ctx.weight_dtype = b.dtype

        return out

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        if not grad_out.is_contiguous():
            grad_out = grad_out.contiguous()

        # The transposed operands under the NT layout, the operands themselves otherwise.
        a_fp8, a_scale_inv, b_fp8, b_scale_inv = ctx.saved_tensors
        granularity = ScalingGranularity.TENSORWISE.value

        g_fp8, g_scale_inv = quantize_fp8(grad_out, ctx.grad_out_dtype, ScalingGranularity.TENSORWISE)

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
                weight_dtype=ctx.weight_dtype,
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
                weight_dtype=ctx.weight_dtype,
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
            default_backend=_config_backend(config),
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
            default_backend=_config_backend(ctx.config),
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
            default_backend=_config_backend(ctx.config),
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
            default_backend=_config_backend(config),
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
            default_backend=_config_backend(ctx.config),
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
            default_backend=_config_backend(ctx.config),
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


# The MX GEMM's recipes, built once at import: a ScalingRecipe built inside a compiled region is an opaque object whose
# fields traced code cannot read, while these module constants can be.
_MX_ROWS = ScalingRecipe()
_MX_TILES = ScalingRecipe(use_2d_block=True)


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

        # an MX GEMM that reads block16 takes these recipes, or NotImplementedError before b is marked
        who, fuse = "gemm_fp8 (MX_BLOCKWISE)", fuse_bgrad_accum_pattern
        block16 = dispatch.mxfp8_operand_format(a.device.index) == mx.BLOCK16
        recipes = block16 and mx1250_recipes(who, config, out_dtype, a, a_t, b, b_t, fuse=fuse)
        fuse_bgrad_accum, main_grad = _setup_fused_grad_accum(b, fuse_bgrad_accum_pattern)

        # The quantize writes E8M0 scales [dim, K//32] in row order; a GEMM that reads them in another order
        # rearranges them itself.
        fp8_dtype = _get_fp8_dtype(config.format, True)
        granularity = config.granularity
        block_size = config.block_size

        a_scaling_recipe = _MX_ROWS
        a_t_scaling_recipe, b_scaling_recipe = a_scaling_recipe, _MX_TILES
        if recipes:
            a_scaling_recipe, a_t_scaling_recipe, b_scaling_recipe = recipes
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
        out = gemm_fp8_impl(
            a_row,
            a_row_scale,
            False,
            b_row,
            b_row_scale,
            True,
            out_dtype,
            False,
            granularity=granularity.value,
            default_backend=_config_backend(config),
        )

        ctx.save_for_backward(a_col, a_col_scale, b_col, b_col_scale)
        ctx.out_dtype = out_dtype
        ctx.config = config
        ctx.fuse_bgrad_accum = fuse_bgrad_accum
        ctx.main_grad = main_grad
        ctx.weight_dtype = b.dtype
        ctx.block16 = block16

        return out

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        a_col, a_col_scale, b_col, b_col_scale = ctx.saved_tensors

        grad_out_dtype = _get_fp8_dtype(ctx.config.format, False)
        # reshape (not view): the dual-cast quant kernel asserts a contiguous input;
        # a strided grad_out (e.g. a transpose/slice upstream) would trip it.
        grad_out = grad_out.reshape(grad_out.shape[0], -1).contiguous()

        # in block16, grad_out's two copies are A operands of the MX GEMMs
        g_scaling_recipe = MX_A if ctx.block16 else _MX_ROWS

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

        grad_a = gemm_fp8_impl(
            g_row,
            g_row_scale,
            False,
            b_col,
            b_col_scale,
            True,
            ctx.out_dtype,
            False,
            granularity=ctx.config.granularity.value,
            default_backend=_config_backend(ctx.config),
        )

        # a fused weight's main_grad has this wgrad as its only writer
        grad_b = _bgrad_gemm_fp8_impl_wrapper(
            g_col,
            g_col_scale,
            False,
            a_col,
            a_col_scale,
            True,
            ctx.out_dtype,
            False,
            granularity=ctx.config.granularity.value,
            default_backend=_config_backend(ctx.config),
            inplace_add_to_out=ctx.fuse_bgrad_accum,
            out=ctx.main_grad,
            allow_overwrite=ctx.fuse_bgrad_accum,
            weight_dtype=ctx.weight_dtype,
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

    torch.compile: a TENSORWISE call, and an MX_BLOCKWISE call with bf16 / fp16 operands and
    output where the MXFP8 GEMM reads row-major operands (not gfx1250's), on plain tensors and
    without ``fuse_bgrad_accum_pattern``, is traced into the caller's graph. Every other call (other granularities,
    MX on block16 operands, MX on other operand or output dtypes,
    ``QuantizedTensor`` / ``QuantizedTensorPair`` inputs, fused gradient accumulation) runs outside it, as a
    graph break.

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

    plain = (
        fuse_bgrad_accum_pattern is None
        and not isinstance(a, (QuantizedTensor, QuantizedTensorPair))
        and not isinstance(b, (QuantizedTensor, QuantizedTensorPair))
    )
    if plain and config.granularity == ScalingGranularity.TENSORWISE:
        assert a.ndim == 2, "Only 2D tensors are supported"
        assert b.ndim == 2, "Only 2D tensors are supported"
        if out_dtype is None:
            out_dtype = torch.promote_types(a.dtype, b.dtype)
        return FP8GemmTensorFunction.apply(a, b, None, None, trans_a, trans_b, out_dtype, config, None)
    if (
        plain
        and config.granularity == ScalingGranularity.MX_BLOCKWISE
        and a.dtype in (torch.bfloat16, torch.float16)
        and b.dtype in (torch.bfloat16, torch.float16)
        and (out_dtype or torch.promote_types(a.dtype, b.dtype)) in (torch.bfloat16, torch.float16)
        and dispatch.mxfp8_operand_format(a.device.index) == mx.ROW_MAJOR
        and quantization_dispatch.dual_quantize_runs()
    ):
        # On plain tensors the MX path builds no QuantizedTensor: its quantizes and GEMMs are registered ops, so
        # it stays in the caller's graph. Its quantizes write row-major operands with the dual quantize: an
        # MX GEMM that reads another format, or a GPU the dual quantize does not run on, keeps the untraced path,
        # and so does an output dtype the MX GEMMs do not write (the output gradient has that dtype).
        assert a.ndim == 2, "Only 2D tensors are supported"
        assert b.ndim == 2, "Only 2D tensors are supported"
        if out_dtype is None:
            out_dtype = torch.promote_types(a.dtype, b.dtype)
        return FP8GemmMXFunction.apply(a, b, None, None, trans_a, trans_b, out_dtype, config, None)

    return _gemm_fp8_untraced(a, b, trans_a, trans_b, out_dtype, config, fuse_bgrad_accum_pattern)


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
            a_data, b_data, a_data_t, b_data_t, trans_a, trans_b, out_dtype, config, fuse_bgrad_accum_pattern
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
