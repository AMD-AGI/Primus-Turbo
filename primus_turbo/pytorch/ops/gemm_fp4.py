###############################################################################
# Copyright (c) 2025, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

from functools import partial
from typing import Optional, Tuple, Union

import torch

from primus_turbo.pytorch.core.backend import BackendType
from primus_turbo.pytorch.core.deferred_wgrad import WgradDefer, prepare_wgrad_sink
from primus_turbo.pytorch.core.low_precision import (
    Float4QuantConfig,
    Format,
    ScalingGranularity,
    ScalingRecipe,
    check_mxfp4_support,
)
from primus_turbo.pytorch.core.quantized_tensor import (
    QuantizedTensor,
    QuantizedTensorPair,
    check_quantized_tensor,
)
from primus_turbo.pytorch.core.utils import is_gfx1250
from primus_turbo.pytorch.kernels.gemm.gemm_fp4_impl import (
    gemm_fp4_accum_impl,
    gemm_fp4_impl,
)
from primus_turbo.pytorch.ops.quantization import quantize_fp4_with_trans
from primus_turbo.pytorch.ops.utils import _get_dummy_wgrad, _setup_fused_grad_accum

__all__ = ["gemm_fp4", "GEMM_FP4_KEPT_OPS"]

# Keep list for selective activation checkpointing: the forward GEMM of ``gemm_fp4`` as an op name in torch's
# ``namespace::name`` form. A policy that keeps this op's output recomputes only the quantize kernels, not the GEMM.
# The forward GEMM runs through the op under torch.compile, and eagerly with one exception: the packed-scale (P3)
# implementation with host dispatch on (``FLUX_FP4_DISPATCH=host_dispatch`` or ``FLUX_FP4_HOST_DISPATCH=1``) skips the
# dispatcher on eager calls, so an eager keep policy does not see that GEMM and recomputes it.
GEMM_FP4_KEPT_OPS = ("primus_turbo::gemm_fp4_impl",)


def _fp4_recipes(preshuffle: bool, gradient_sr: bool) -> dict:
    """The MXFP4 GEMM's six recipes (a, a_t, b, b_t, grad, grad_t) for one (preshuffle, gradient SR) pair."""
    return {
        "a": ScalingRecipe(
            use_2d_block=False, use_sr=False, use_rht=False, shuffle_scale=preshuffle, shuffle_out=False
        ),
        "a_t": ScalingRecipe(
            use_2d_block=False, use_sr=False, use_rht=True, shuffle_scale=preshuffle, shuffle_out=preshuffle
        ),
        "b": ScalingRecipe(
            use_2d_block=True, use_sr=False, use_rht=False, shuffle_scale=preshuffle, shuffle_out=preshuffle
        ),
        "b_t": ScalingRecipe(
            use_2d_block=True, use_sr=False, use_rht=False, shuffle_scale=preshuffle, shuffle_out=preshuffle
        ),
        "g": ScalingRecipe(
            use_2d_block=False, use_sr=gradient_sr, use_rht=False, shuffle_scale=preshuffle, shuffle_out=False
        ),
        "g_t": ScalingRecipe(
            use_2d_block=False, use_sr=gradient_sr, use_rht=True, shuffle_scale=preshuffle, shuffle_out=False
        ),
    }


# Module constants, built at import: traced code can read the fields of a ScalingRecipe built here, not of one built
# inside the compiled region.
_FP4_RECIPES = {(p, sr): _fp4_recipes(p, sr) for p in (False, True) for sr in (False, True)}


def _fp4_gemm_backend(config: Float4QuantConfig) -> int:
    """The ``BackendType`` value ``gemm_fp4``'s GEMMs try first: ``config.default_backend``, else AITER
    for preshuffled operands and HIPBLASLT otherwise."""
    builtin = BackendType.AITER if config.use_preshuffle else BackendType.HIPBLASLT
    return (config.default_backend or builtin).value


def _bgrad_gemm_fp4_impl_wrapper(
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
    preshuffled: bool = False,
    inplace_add_to_out: bool = False,
    out: Optional[torch.Tensor] = None,
    allow_narrow_n_tile: bool = True,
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
        default_backend=default_backend,
        preshuffled=preshuffled,
        allow_narrow_n_tile=allow_narrow_n_tile,
    )

    if not inplace_add_to_out:
        return gemm_fp4_impl(*inputs, **options)

    assert out is not None, "out should not be None when inplace_add_to_out is True"
    gemm_fp4_accum_impl(*inputs, out=out, **options)

    return _get_dummy_wgrad(out.shape, out_dtype)


def _fp4_wgrad(
    g_col,
    g_col_scale,
    a_col,
    a_col_scale,
    *,
    out_dtype,
    config: Float4QuantConfig,
    fuse_bgrad_accum=False,
    main_grad=None,
):
    """The MXFP4 wgrad GEMM of ``_fp4_mx_backward``, shared by the immediate backward and a deferred task."""
    # NOTE: convert TN layout to NT layout because MXFP4 only supports NT layout on hipblaslt.
    return _bgrad_gemm_fp4_impl_wrapper(
        g_col,
        g_col_scale,
        False,
        a_col,
        a_col_scale,
        True,
        out_dtype,
        False,
        granularity=config.granularity.value,
        default_backend=_fp4_gemm_backend(config),
        preshuffled=config.use_preshuffle,
        inplace_add_to_out=fuse_bgrad_accum,
        out=main_grad,
        allow_narrow_n_tile=not config.use_contention_aware_launch,
    )


def _fp4_mx_backward(
    grad_out: torch.Tensor,
    a_col: torch.Tensor,
    a_col_scale: torch.Tensor,
    b_col: torch.Tensor,
    b_col_scale: torch.Tensor,
    out_dtype: torch.dtype,
    config: Float4QuantConfig,
    need_a: bool = True,
    need_b: bool = True,
    fuse_bgrad_accum: bool = False,
    main_grad: Optional[torch.Tensor] = None,
    defer: Optional[WgradDefer] = None,
) -> Tuple[Optional[torch.Tensor], Optional[torch.Tensor]]:
    """The MXFP4 backward shared by ``gemm_fp4`` and the MXFP8-forward / MXFP4-backward path of ``gemm_fp8``.

    ``a_col`` / ``b_col`` (and their scales) are the column copies the forward saved, quantized with
    ``_FP4_RECIPES[...]["a_t"]`` / ``["b_t"]``. ``grad_out`` is quantized once (rows plain, columns with the
    RHT, stochastic rounding with ``config.use_gradient_sr``); dgrad runs when ``need_a``, wgrad when
    ``need_b``. Returns ``(grad_a, grad_b)``, ``None`` for a gradient that is not needed. With ``defer``
    the wgrad GEMM is not run: its operands go to ``defer.sink`` as a task and ``grad_b`` is ``None``.
    """
    grad_out_dtype = FP4GemmMXFunction.get_fp4_dtype(config.format)

    grad_out = grad_out.view(grad_out.shape[0], -1).contiguous()

    preshuffle = config.use_preshuffle
    default_backend = _fp4_gemm_backend(config)
    recipes = _FP4_RECIPES[(preshuffle, bool(config.use_gradient_sr))]

    g_row, g_row_scale, g_col, g_col_scale = quantize_fp4_with_trans(
        grad_out,
        grad_out_dtype,
        config.granularity,
        block_size=config.block_size,
        scaling_recipe=recipes["g"],
        scaling_recipe_for_trans=recipes["g_t"],
        scale_rounding_mode=config.scale_rounding_mode,
    )

    grad_a = grad_b = None

    if need_a:
        # NOTE: convert NN layout to NT layout because MXFP4 only supports NT layout on hipblaslt.
        grad_a = gemm_fp4_impl(
            g_row,
            g_row_scale,
            False,
            b_col,
            b_col_scale,
            True,
            out_dtype,
            False,
            granularity=config.granularity.value,
            default_backend=default_backend,
            preshuffled=preshuffle,
            allow_narrow_n_tile=not config.use_contention_aware_launch,
        )

    if need_b:
        wgrad = partial(_fp4_wgrad, out_dtype=out_dtype, config=config)
        if defer is not None:
            operands = (g_col, g_col_scale, a_col, a_col_scale)
            defer.push(wgrad, operands, "gemm_fp4 " + " ".join(str(tuple(t.shape)) for t in operands))
        else:
            grad_b = wgrad(
                g_col, g_col_scale, a_col, a_col_scale, fuse_bgrad_accum=fuse_bgrad_accum, main_grad=main_grad
            )

    return grad_a, grad_b


class FP4GemmMXFunction(torch.autograd.Function):
    """
    MXFP4 scaling recipe reference: https://arxiv.org/pdf/2509.25149
    """

    @staticmethod
    def get_fp4_dtype(format: Format):
        if format == Format.E2M1_X2:
            return torch.float4_e2m1fn_x2
        else:
            raise ValueError(f"Unsupported FP4 format: {format}")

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
        config: Float4QuantConfig,
        fuse_bgrad_accum_pattern: Union[None, str] = None,
        defer: Optional[WgradDefer] = None,
    ):
        supported_mxfp4_backend, reason = check_mxfp4_support()
        assert supported_mxfp4_backend, reason
        if defer is not None and is_gfx1250():
            raise ValueError(
                "gemm_fp4: wgrad_sink is not supported on gfx1250 (not validated for a deferred weight gradient)"
            )
        ctx.defer = defer

        fuse_bgrad_accum, main_grad = _setup_fused_grad_accum(b, fuse_bgrad_accum_pattern)

        dest_dtype = FP4GemmMXFunction.get_fp4_dtype(
            config.format,
        )

        preshuffle = config.use_preshuffle

        recipes = _FP4_RECIPES[(preshuffle, False)]
        a_scaling_recipe, a_t_scaling_recipe = recipes["a"], recipes["a_t"]
        if isinstance(a, QuantizedTensor):
            check_quantized_tensor(a, config, scaling_recipe=a_scaling_recipe)
            a_row, a_row_scale = a.qdata, a.scale_inv
            if a_t is None:
                a_t = QuantizedTensor.quantize(
                    a.dequantize(),
                    a.real_dtype,
                    config.granularity,
                    axis=-2,
                    block_size=config.block_size,
                    scaling_recipe=a_t_scaling_recipe,
                    scale_rounding_mode=config.scale_rounding_mode,
                )
            else:
                check_quantized_tensor(a_t, config, axis=-2, scaling_recipe=a_t_scaling_recipe)
            a_col, a_col_scale = a_t.qdata, a_t.scale_inv
        else:
            a_row, a_row_scale, a_col, a_col_scale = quantize_fp4_with_trans(
                a,
                dest_dtype,
                config.granularity,
                block_size=config.block_size,
                scaling_recipe=a_scaling_recipe,
                scaling_recipe_for_trans=a_t_scaling_recipe,
                scale_rounding_mode=config.scale_rounding_mode,
            )

        b_scaling_recipe, b_t_scaling_recipe = recipes["b"], recipes["b_t"]
        if isinstance(b, QuantizedTensor):
            check_quantized_tensor(b, config, scaling_recipe=b_scaling_recipe)
            b_row, b_row_scale = b.qdata, b.scale_inv
            if b_t is None:
                b_t = QuantizedTensor.quantize(
                    b.dequantize(),
                    b.real_dtype,
                    config.granularity,
                    axis=-2,
                    block_size=config.block_size,
                    scaling_recipe=b_t_scaling_recipe,
                    scale_rounding_mode=config.scale_rounding_mode,
                )
            else:
                check_quantized_tensor(b_t, config, axis=-2, scaling_recipe=b_t_scaling_recipe)
            b_col, b_col_scale = b_t.qdata, b_t.scale_inv
        else:
            b_row, b_row_scale, b_col, b_col_scale = quantize_fp4_with_trans(
                b,
                dest_dtype,
                config.granularity,
                block_size=config.block_size,
                scaling_recipe=b_scaling_recipe,
                scaling_recipe_for_trans=b_t_scaling_recipe,
                scale_rounding_mode=config.scale_rounding_mode,
            )

        # NT layout
        out = gemm_fp4_impl(
            a_row,
            a_row_scale,
            False,
            b_row,
            b_row_scale,
            True,
            out_dtype,
            False,
            granularity=config.granularity.value,
            default_backend=_fp4_gemm_backend(config),
            preshuffled=preshuffle,
            allow_narrow_n_tile=not config.use_contention_aware_launch,
        )

        ctx.save_for_backward(a_col, a_col_scale, b_col, b_col_scale)

        ctx.trans_a = trans_a
        ctx.trans_b = trans_b
        ctx.out_dtype = out_dtype
        ctx.config = config
        ctx.fuse_bgrad_accum = fuse_bgrad_accum
        ctx.main_grad = main_grad

        return out

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        a_col, a_col_scale, b_col, b_col_scale = ctx.saved_tensors

        grad_a, grad_b = _fp4_mx_backward(
            grad_out,
            a_col,
            a_col_scale,
            b_col,
            b_col_scale,
            ctx.out_dtype,
            ctx.config,
            need_a=ctx.needs_input_grad[0],
            need_b=ctx.needs_input_grad[1],
            fuse_bgrad_accum=ctx.fuse_bgrad_accum,
            main_grad=ctx.main_grad,
            defer=ctx.defer,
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


@torch._dynamo.disable(
    recursive=True,
    reason=(
        "FP4 GEMM on QuantizedTensor / QuantizedTensorPair inputs reads their inner tensors (data / scale_inv) "
        "inside its autograd.Function.forward; Dynamo cannot recover Python sources for those graph-internal "
        "inner tensors. Stochastic rounding draws a host-side seed per call. Fused gradient accumulation and "
        "gfx1250 also stay outside the graph."
    ),
)
def _gemm_fp4_untraced(
    a, b, trans_a, trans_b, out_dtype, config, fuse_bgrad_accum_pattern, wgrad_sink=None
) -> torch.Tensor:
    # With a sink: validate first (before anything is quantized) and apply to a detached weight.
    b, defer = prepare_wgrad_sink(
        wgrad_sink,
        b,
        op="gemm_fp4",
        fuse_bgrad_accum_pattern=fuse_bgrad_accum_pattern,
        quantized_weight=isinstance(b, (QuantizedTensor, QuantizedTensorPair)),
    )
    return _gemm_fp4_dispatch(a, b, trans_a, trans_b, out_dtype, config, fuse_bgrad_accum_pattern, defer)


def gemm_fp4(
    a: Union[torch.Tensor, QuantizedTensor, QuantizedTensorPair],
    b: Union[torch.Tensor, QuantizedTensor, QuantizedTensorPair],
    trans_a: bool = False,
    trans_b: bool = False,
    out_dtype: Union[torch.dtype, None] = None,
    config: Union[Float4QuantConfig, None] = None,
    fuse_bgrad_accum_pattern: Union[None, str] = None,
    *,
    wgrad_sink=None,
) -> torch.Tensor:
    """General matrix multiplication (GEMM) with FP4 quantization, supporting autograd.

    Automatically quantizes inputs to FP4 format during forward and backward passes
    to accelerate training and inference. When ``a`` or ``b`` is already a
    :class:`QuantizedTensor`, its quantized data / scale is reused directly,
    skipping the forward-direction quantization. If a :class:`QuantizedTensorPair`
    wrapper is passed instead, the optional ``data_t`` field is also forwarded
    and reused as the col-wise / RHT transpose cache for backward.

    Pre-quantized input contract:
        When passing a pre-quantized :class:`QuantizedTensor` (or
        :class:`QuantizedTensorPair`), the caller's :class:`ScalingRecipe`
        must match what ``FP4GemmMXFunction`` constructs internally; this
        is checked by :func:`check_quantized_tensor` via strict equality.
        Under the AITER backend the recipe includes
        ``shuffle_scale`` / ``shuffle_out`` flags derived from
        Recommended pattern::

            a_recipe = ScalingRecipe(
                use_2d_block=False, use_sr=False, use_rht=False,
                shuffle_scale=preshuffle, shuffle_out=False,
            )
            b_recipe = ScalingRecipe(
                use_2d_block=True, use_sr=False, use_rht=False,
                shuffle_scale=preshuffle, shuffle_out=preshuffle,
            )

    Args:
        a: Input matrix a with shape (M, K), must be 2D tensor. The A matrix should be activaton.
            Can also be a pre-quantized :class:`QuantizedTensor` (forward only)
            or a :class:`QuantizedTensorPair` carrying both ``data`` and the
            backward-direction ``data_t``.
        b: Input matrix b with shape (K, N) or (N, K), must be 2D tensor. The B matrix should be weight.
            Same pre-quantized variants as ``a`` are accepted.
        trans_a: Whether to transpose matrix a
        trans_b: Whether to transpose matrix b, if True b shape is (N, K)
        out_dtype: Output data type, defaults to None (auto-inferred)
        config: FP4 quantization config
        fuse_bgrad_accum_pattern: Enables fusing the weight-gradient accumulation
            into the wgrad GEMM epilogue, so backward writes ``b.main_grad``
            directly instead of returning a gradient the framework then adds.
            ``"megatron"`` is the only supported pattern; ``b`` must carry
            ``main_grad`` / ``grad_added_to_main_grad``. The accumulate epilogue is
            carried by the hipBLASLt and FlyDSL backends, so this requires
            ``use_preshuffle=False``. hipBLASLt accumulates into an fp32 / bf16 / fp16
            ``main_grad``; FlyDSL needs it in the weight's own dtype (its store is
            16-bit). Defaults to None (no fusion).
        wgrad_sink: Defers the weight gradient (keyword-only). An object with ``push(task)``: backward quantizes
            the output gradient and runs the dX GEMM as usual but, instead of the dW GEMM, pushes a
            :class:`~primus_turbo.pytorch.core.deferred_wgrad.WgradTask` and returns no gradient for ``b``;
            the task's ``compute()`` runs the same dW call later and the caller hands the result to ``b``.
            ``b`` must be a leaf ``Parameter`` (``ValueError`` otherwise, also for a ``QuantizedTensor`` /
            ``QuantizedTensorPair`` weight and with ``fuse_bgrad_accum_pattern``). The call runs outside
            ``torch.compile`` (a graph break). On gfx1250 a sink is refused (``ValueError``: a deferred weight
            gradient is not validated there). Defaults to None: the ordinary autograd path, unchanged.

    Returns:
        torch.Tensor: Output matrix with shape (M, N)

    Scaling Granularity (config.granularity):
        - MX_BLOCKWISE

    FP4 Format (config.format):
        - E2M1_X2

    torch.compile: a call on plain bf16 / fp16 tensors with a bf16 / fp16 output, without
    ``fuse_bgrad_accum_pattern`` or ``use_gradient_sr`` and off gfx1250, is traced into the
    caller's graph (preshuffled operands included). Every other call (``QuantizedTensor`` /
    ``QuantizedTensorPair`` inputs, fused gradient accumulation, stochastic rounding, gfx1250,
    other dtypes) runs outside it, as a graph break.

    Example::

        >>> # Basic usage
        >>> a = torch.randn(128, 512, device='cuda')
        >>> b = torch.randn(512, 256, device='cuda')
        >>> out = gemm_fp4(a, b)
        >>>
        >>> # ROWWISE quantization
        >>> config = Float4QuantConfig()
        >>> out = gemm_fp4(a, b, trans_b=True, config=config)

    """
    if config is None:
        config = Float4QuantConfig()
    plain = not isinstance(a, (QuantizedTensor, QuantizedTensorPair)) and not isinstance(
        b, (QuantizedTensor, QuantizedTensorPair)
    )
    half = (torch.bfloat16, torch.float16)
    if (
        plain
        and config.granularity == ScalingGranularity.MX_BLOCKWISE
        and fuse_bgrad_accum_pattern is None
        and wgrad_sink is None
        and not config.use_gradient_sr
        and not is_gfx1250()
        and a.dtype in half
        and b.dtype in half
        and (out_dtype or torch.promote_types(a.dtype, b.dtype)) in half
    ):
        # On plain tensors without stochastic rounding the MX path builds no QuantizedTensor: its quantizes and GEMMs
        # are registered ops (the FlyDSL dual quantize under compile, the HIP one, gemm_fp4_impl), so it stays in the
        # caller's graph.
        return _gemm_fp4_dispatch(a, b, trans_a, trans_b, out_dtype, config, fuse_bgrad_accum_pattern)
    return _gemm_fp4_untraced(a, b, trans_a, trans_b, out_dtype, config, fuse_bgrad_accum_pattern, wgrad_sink)


def _gemm_fp4_dispatch(
    a, b, trans_a, trans_b, out_dtype, config, fuse_bgrad_accum_pattern, defer=None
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

    assert not (fuse_bgrad_accum_pattern is not None and config.use_preshuffle), (
        "fuse_bgrad_accum_pattern requires use_preshuffle=False: the FP4 beta=1 wgrad epilogue "
        "lives in the hipBLASLt and FlyDSL backends, both of which take raw (non-preshuffled) "
        "E8M0 scales; the AITER preshuffled path has no accumulate epilogue."
    )

    if config.granularity == ScalingGranularity.MX_BLOCKWISE:
        return FP4GemmMXFunction.apply(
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
    else:
        raise ValueError(f"Unsupported FP4 ScalingGranularity: {config.granularity}")
