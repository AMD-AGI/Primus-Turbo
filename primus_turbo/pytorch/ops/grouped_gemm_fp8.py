###############################################################################
# Copyright (c) 2025, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

from typing import Optional, Union

import torch

from primus_turbo.common.operand_format import mx
from primus_turbo.dispatch.grouped_gemm import _fp8 as dispatch_fp8
from primus_turbo.dispatch.grouped_gemm.api import group_offs_from_lens
from primus_turbo.pytorch.core import grad_ownership
from primus_turbo.pytorch.core.low_precision import (
    Float8QuantConfig,
    ScalingGranularity,
    ScalingRecipe,
    check_mxfp8_support,
    float8_e4m3,
    float8_e5m2,
)
from primus_turbo.pytorch.core.quantized_tensor import (
    QuantizedTensor,
    QuantizedTensorPair,
    check_quantized_tensor,
)
from primus_turbo.pytorch.ops.quantization import (
    grouped_quantize_fp8_with_trans,
    quantize_fp8_with_trans,
)
from primus_turbo.pytorch.ops.utils import (
    MX_A,
    _ensure_contiguous_grad_out,
    _get_dummy_wgrad,
    _get_fp8_dtype,
    _setup_fused_grad_accum,
    mx1250_recipes,
)

__all__ = [
    "grouped_gemm_fp8",
]


_torch_custom_op_wrapper = torch.library.custom_op
_FP8_DTYPES = (float8_e4m3, float8_e5m2)
_OUT_DTYPES = (torch.float16, torch.bfloat16)


# The products as operators of the "primus_turbo" library: torch.compile traces a call as one node, by the
# shape its fake function returns, and the choice of a kernel is made when the node runs.


@_torch_custom_op_wrapper("primus_turbo::grouped_gemm_fp8_impl", mutates_args=(), device_types="cuda")
def grouped_gemm_fp8_impl(
    a: torch.Tensor,
    b: torch.Tensor,
    a_scales: torch.Tensor,
    b_scales: torch.Tensor,
    group_lens: torch.Tensor,
    group_offs: torch.Tensor,
    trans_a: bool,
    trans_b: bool,
    out_dtype: torch.dtype,
    granularity: int,
    num_cu: int | None,
    group_offs_out: torch.Tensor | None = None,
    b_k_blocked: bool = False,
) -> torch.Tensor:
    """``out[rows of g] = a[rows of g] @ op(b[g])``: the forward, and the gradient of ``a``."""
    return dispatch_fp8.grouped_gemm_fp8(
        a,
        b,
        a_scales,
        b_scales,
        group_lens,
        group_offs,
        trans_a,
        trans_b,
        out_dtype,
        ScalingGranularity(granularity),
        num_cu,
        group_offs_out,
        b_k_blocked,
    )


@grouped_gemm_fp8_impl.register_fake
def grouped_gemm_fp8_impl_meta(
    a: torch.Tensor,
    b: torch.Tensor,
    a_scales: torch.Tensor,
    b_scales: torch.Tensor,
    group_lens: torch.Tensor,
    group_offs: torch.Tensor,
    trans_a: bool,
    trans_b: bool,
    out_dtype: torch.dtype,
    granularity: int,
    num_cu: int | None,
    group_offs_out: torch.Tensor | None = None,
    b_k_blocked: bool = False,
) -> torch.Tensor:
    assert a.dim() == 2, f"a must be 2D, got {a.shape}"
    assert b.dim() == 3, f"b must be 3D, got {b.shape}"
    assert a.dtype in _FP8_DTYPES, f"a must be fp8, got {a.dtype}"
    assert b.dtype in _FP8_DTYPES, f"b must be fp8, got {b.dtype}"
    assert out_dtype in _OUT_DTYPES, f"out_dtype must be float16 or bfloat16, got {out_dtype}"
    assert trans_a == False, "Only trans_a=False is supported."

    m = a.shape[1] if trans_a else a.shape[0]
    n = b.shape[-2] if trans_b else b.shape[-1]
    return torch.empty((m, n), device=a.device, dtype=out_dtype)


@_torch_custom_op_wrapper(
    "primus_turbo::grouped_gemm_fp8_variable_k_impl", mutates_args=(), device_types="cuda"
)
def grouped_gemm_fp8_variable_k_impl(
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
) -> torch.Tensor:
    """One product per group, over its own contraction length: the gradient of the weights."""
    return dispatch_fp8.grouped_gemm_fp8_variable_k(
        a,
        b,
        a_scales,
        b_scales,
        group_lens,
        group_offs,
        trans_a,
        trans_b,
        trans_c,
        out_dtype,
        ScalingGranularity(granularity),
        num_cu,
    )


@grouped_gemm_fp8_variable_k_impl.register_fake
def grouped_gemm_fp8_variable_k_impl_meta(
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
) -> torch.Tensor:
    assert a.dim() == 2, f"a must be 2D, got {a.shape}"
    assert b.dim() == 2, f"b must be 2D, got {b.shape}"
    assert a.dtype in _FP8_DTYPES, f"a must be fp8, got {a.dtype}"
    assert b.dtype in _FP8_DTYPES, f"b must be fp8, got {b.dtype}"
    assert out_dtype in _OUT_DTYPES, f"out_dtype must be float16 or bfloat16, got {out_dtype}"

    bs = group_lens.shape[0]
    if ScalingGranularity(granularity) == ScalingGranularity.MX_BLOCKWISE:
        # MX wgrad: C[g] (OUT_M, OUT_N) = lhs[:,g] @ rhs[:,g]^T, lhs/rhs swapped by
        # trans_c (matches the eager path). Output (G, OUT_M, OUT_N).
        lhs, rhs = (b, a) if trans_c else (a, b)
        return torch.empty((bs, lhs.shape[0], rhs.shape[0]), device=a.device, dtype=out_dtype)

    assert trans_a and not trans_b, "Only trans_a=True and trans_b=False are supported."
    m = a.shape[1] if trans_a else a.shape[0]
    n = b.shape[-2] if trans_b else b.shape[-1]
    if trans_c:
        m, n = n, m
    return torch.empty((bs, m, n), device=a.device, dtype=out_dtype)


@_torch_custom_op_wrapper(
    "primus_turbo::grouped_gemm_fp8_variable_k_accum_impl", mutates_args={"out"}, device_types="cuda"
)
def grouped_gemm_fp8_variable_k_accum_impl(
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
    out: torch.Tensor,
    allow_overwrite: bool = False,
) -> None:
    """``grouped_gemm_fp8_variable_k_impl`` added to ``out``.

    ``allow_overwrite``: the caller is the only writer of ``out`` in a step, so the step's first write may replace
    what ``out`` holds (see ``grouped_gemm_variable_k_accum_impl``, the bf16 op). ``grouped_gemm_fp8`` does not ask
    for it."""
    may_store = grad_ownership.first_write_stores(out, allow_overwrite)
    stored = dispatch_fp8.grouped_gemm_fp8_variable_k_into(
        a,
        b,
        a_scales,
        b_scales,
        group_lens,
        group_offs,
        trans_a,
        trans_b,
        trans_c,
        out_dtype,
        ScalingGranularity(granularity),
        out,
        num_cu,
        may_store=may_store,
    )
    if stored:
        grad_ownership.record_overwrite(out, first_write=True)


@grouped_gemm_fp8_variable_k_accum_impl.register_fake
def grouped_gemm_fp8_variable_k_accum_impl_meta(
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
    out: torch.Tensor,
    allow_overwrite: bool = False,
) -> None:
    assert a.dim() == 2, f"a must be 2D, got {a.shape}"
    assert b.dim() == 2, f"b must be 2D, got {b.shape}"
    assert out.dim() == 3, f"out must be 3D, got {out.shape}"
    return None


def _grouped_gemm_fp8_variable_k_impl_wrapper(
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
    num_cu: Optional[int],
    inplace_add_to_out: bool = False,
    out: Optional[torch.Tensor] = None,
) -> Optional[torch.Tensor]:
    """Run the variable-K wgrad GEMM, accumulating into ``out`` when asked. Returns the
    weight grad, or a dummy buffer (weight dtype, never read) when it accumulated in
    place -- forward flagged the weight so the framework's own accum stands down.
    """
    inputs = (a, b, a_scales, b_scales, group_lens, group_offs)
    options = dict(
        trans_a=trans_a,
        trans_b=trans_b,
        trans_c=trans_c,
        out_dtype=out_dtype,
        granularity=granularity,
        num_cu=num_cu,
    )

    if not inplace_add_to_out:
        return grouped_gemm_fp8_variable_k_impl(*inputs, **options)

    assert out is not None, "out is required when inplace_add_to_out is True"
    grouped_gemm_fp8_variable_k_accum_impl(*inputs, out=out, **options)
    return _get_dummy_wgrad(out.shape, out_dtype)


class FP8GroupedGemmRowFunc(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        a: Union[torch.Tensor, QuantizedTensor],
        b: Union[torch.Tensor, QuantizedTensor],
        a_t: Optional[QuantizedTensor],
        b_t: Optional[QuantizedTensor],
        group_lens: torch.Tensor,  # [B,] int64
        group_offs: torch.Tensor,  # [B + 1,] int64
        trans_b: bool,
        out_dtype: torch.dtype,
        config: Float8QuantConfig,
        num_cu: int | None,
    ):
        assert config.granularity == ScalingGranularity.ROWWISE

        # --- A side: [total_m, k] grouped activation, row-wise scale on axis=-1 (K) ---
        if isinstance(a, QuantizedTensor):
            assert a._is_grouped_tensor, "A QuantizedTensor input must be a grouped tensor"
            check_quantized_tensor(a, config, axis=-1)
            quantized_a = a
            group_offs = a.group_offs
        else:
            a_dtype = _get_fp8_dtype(config.format, True)
            quantized_a = QuantizedTensor.quantize(
                a,
                a_dtype,
                config.granularity,
                axis=-1,
                block_size=config.block_size,
                group_lens=group_lens,
            )

        # --- B side: 3D weight, row axis is K-direction, col axis is N-direction ---
        # trans_b=True  -> layout [G, N, K]: K is axis=-1, N is axis=-2
        # trans_b=False -> layout [G, K, N]: K is axis=-2, N is axis=-1
        b_row_axis = -1 if trans_b else -2
        b_col_axis = -2 if trans_b else -1
        if isinstance(b, QuantizedTensor):
            assert not b._is_grouped_tensor, "B QuantizedTensor input must not be a grouped tensor"
            check_quantized_tensor(b, config, axis=b_row_axis)
            quantized_b = b
        else:
            b_dtype = _get_fp8_dtype(config.format, True)
            quantized_b = QuantizedTensor.quantize(
                b,
                b_dtype,
                config.granularity,
                axis=b_row_axis,
                block_size=config.block_size,
            )

        out = grouped_gemm_fp8_impl(
            quantized_a.qdata,
            quantized_b.qdata,
            quantized_a.scale_inv,
            quantized_b.scale_inv,
            group_lens,
            group_offs,
            trans_a=False,
            trans_b=trans_b,
            out_dtype=out_dtype,
            granularity=config.granularity.value,
            num_cu=num_cu,
        )

        # Col-wise trans cache for backward. If the caller pre-quantized this
        # and passed it via ``a_t`` / ``b_t``, reuse it directly; otherwise
        # derive it (dequantize + re-quantize along the other axis), mirroring
        # FP8GemmRowFunction in gemm_fp8.py.
        if a_t is not None:
            quantized_a_t = a_t
        else:
            quantized_a_t = QuantizedTensor.quantize(
                quantized_a.dequantize(),
                quantized_a.real_dtype,
                config.granularity,
                axis=-2,
                block_size=config.block_size,
                group_lens=group_lens,
            )

        if b_t is not None:
            quantized_b_t = b_t
        else:
            quantized_b_t = QuantizedTensor.quantize(
                quantized_b.dequantize(),
                quantized_b.real_dtype,
                config.granularity,
                axis=b_col_axis,
                block_size=config.block_size,
            )

        ctx.save_for_backward(
            quantized_a_t.qdata,
            quantized_b_t.qdata,
            quantized_a_t.scale_inv,
            quantized_b_t.scale_inv,
            group_lens,
            group_offs,
        )
        ctx.trans_a = False
        ctx.trans_b = trans_b
        ctx.config = config
        ctx.out_dtype = out_dtype
        ctx.num_cu = num_cu
        return out

    @staticmethod
    def backward(ctx, grad_out):
        grad_out = _ensure_contiguous_grad_out(grad_out)
        a_fp8_col, b_fp8_col, a_scale_inv_col, b_scale_inv_col, group_lens, group_offs = ctx.saved_tensors

        grad_out_dtype = _get_fp8_dtype(ctx.config.format, False)

        # grad_out row-wise (axis=-1) for grad_a
        quantized_grad_out = QuantizedTensor.quantize(
            grad_out,
            grad_out_dtype,
            ctx.config.granularity,
            axis=-1,
            block_size=ctx.config.block_size,
            group_lens=group_lens,
        )

        grad_a = grouped_gemm_fp8_impl(
            quantized_grad_out.qdata,
            b_fp8_col,
            quantized_grad_out.scale_inv,
            b_scale_inv_col,
            group_lens,
            group_offs,
            trans_a=False,
            trans_b=not ctx.trans_b,
            out_dtype=ctx.out_dtype,
            granularity=ctx.config.granularity.value,
            num_cu=ctx.num_cu,
        )

        # grad_out col-wise (axis=-2) for grad_b
        quantized_grad_out_t = QuantizedTensor.quantize(
            grad_out,
            grad_out_dtype,
            ctx.config.granularity,
            axis=-2,
            block_size=ctx.config.block_size,
            group_lens=group_lens,
        )

        grad_b = _grouped_gemm_fp8_variable_k_impl_wrapper(
            a_fp8_col,
            quantized_grad_out_t.qdata,
            a_scale_inv_col,
            quantized_grad_out_t.scale_inv,
            group_lens,
            group_offs,
            trans_a=not ctx.trans_a,
            trans_b=False,
            trans_c=ctx.trans_b,
            out_dtype=ctx.out_dtype,
            granularity=ctx.config.granularity.value,
            num_cu=ctx.num_cu,
        )

        return (
            grad_a,  # a
            grad_b,  # b
            None,  # a_t
            None,  # b_t
            None,  # group_lens
            None,  # group_offs
            None,  # trans_b
            None,  # out_dtype
            None,  # config
            None,  # num_cu
        )


class FP8GroupedGemmTensorFunc(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        a: Union[torch.Tensor, QuantizedTensor],
        b: Union[torch.Tensor, QuantizedTensor],
        a_t: Optional[QuantizedTensor],  # not used
        b_t: Optional[QuantizedTensor],  # not used
        group_lens: torch.Tensor,  # [B,] int64
        group_offs: torch.Tensor,  # [B + 1,] int64
        trans_b: bool,
        out_dtype: torch.dtype,
        config: Float8QuantConfig,
        num_cu: int | None,
        fuse_bgrad_accum_pattern: Union[None, str] = None,
    ):
        fuse_bgrad_accum, main_grad = _setup_fused_grad_accum(b, fuse_bgrad_accum_pattern)

        assert config.granularity == ScalingGranularity.TENSORWISE

        if isinstance(a, QuantizedTensor):
            assert a._is_grouped_tensor, "A QuantizedTensor input must be a grouped tensor"
            check_quantized_tensor(a, config)
            quantized_a = a
            group_offs = a.group_offs
        else:
            a_dtype = _get_fp8_dtype(config.format, True)
            quantized_a = QuantizedTensor.quantize(
                a,
                a_dtype,
                config.granularity,
                axis=-1,
                block_size=config.block_size,
                group_lens=group_lens,
            )
            if group_offs is None:
                group_offs = group_offs_from_lens(group_lens)

        if isinstance(b, QuantizedTensor):
            assert not b._is_grouped_tensor, "B QuantizedTensor input must not be a grouped tensor"
            check_quantized_tensor(b, config)
            quantized_b = b
        else:
            b_dtype = _get_fp8_dtype(config.format, True)
            quantized_b = QuantizedTensor.quantize(
                b,
                b_dtype,
                config.granularity,
                axis=-1,
                block_size=config.block_size,
            )

        for name, x in (("a", quantized_a), ("b", quantized_b)):
            if x.qdata.shape != x.shape:
                raise ValueError(
                    f"grouped_gemm_fp8 (TENSORWISE) reads operands without padding; {name} is {tuple(x.shape)} "
                    f"stored as {tuple(x.qdata.shape)}. Quantize it without pad_align_last / pad_align_penultimate."
                )

        out = grouped_gemm_fp8_impl(
            quantized_a.qdata,
            quantized_b.qdata,
            quantized_a.scale_inv,
            quantized_b.scale_inv,
            group_lens,
            group_offs,
            trans_a=False,
            trans_b=trans_b,
            out_dtype=out_dtype,
            granularity=config.granularity.value,
            num_cu=num_cu,
        )

        ctx.save_for_backward(
            quantized_a.qdata,
            quantized_b.qdata,
            quantized_a.scale_inv,
            quantized_b.scale_inv,
            group_lens,
            group_offs,
        )
        ctx.trans_a = False
        ctx.trans_b = trans_b
        ctx.config = config
        ctx.out_dtype = out_dtype
        ctx.num_cu = num_cu
        ctx.fuse_bgrad_accum = fuse_bgrad_accum
        # Kept off save_for_backward on purpose: the wgrad GEMM writes into this
        # buffer in place, which would bump the version counter that saved tensors
        # are checked against.
        ctx.main_grad = main_grad

        return out

    @staticmethod
    def backward(ctx, grad_out):
        grad_out = _ensure_contiguous_grad_out(grad_out)
        a_fp8, b_fp8, a_scale_inv, b_scale_inv, group_lens, group_offs = ctx.saved_tensors

        grad_out_dtype = _get_fp8_dtype(ctx.config.format, False)
        quantized_grad_out = QuantizedTensor.quantize(
            grad_out,
            grad_out_dtype,
            ctx.config.granularity,
            axis=-1,
            block_size=ctx.config.block_size,
            group_lens=group_lens,
        )
        go_qdata, go_scale_inv = quantized_grad_out.qdata, quantized_grad_out.scale_inv

        grad_a = grouped_gemm_fp8_impl(
            go_qdata,
            b_fp8,
            go_scale_inv,
            b_scale_inv,
            group_lens,
            group_offs,
            trans_a=False,
            trans_b=not ctx.trans_b,
            out_dtype=ctx.out_dtype,
            granularity=ctx.config.granularity.value,
            num_cu=ctx.num_cu,
        )

        grad_b = _grouped_gemm_fp8_variable_k_impl_wrapper(
            a_fp8,
            go_qdata,
            a_scale_inv,
            go_scale_inv,
            group_lens,
            group_offs,
            trans_a=not ctx.trans_a,
            trans_b=False,
            trans_c=ctx.trans_b,
            out_dtype=ctx.out_dtype,
            granularity=ctx.config.granularity.value,
            num_cu=ctx.num_cu,
            inplace_add_to_out=ctx.fuse_bgrad_accum,
            out=ctx.main_grad,
        )

        return (
            grad_a,  # a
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
        )


class FP8GroupedGemmMXFunc(torch.autograd.Function):
    """MXFP8 grouped GEMM autograd (MX_BLOCKWISE).

    A / grad_out use grouped dual-quant (padded
    per-group M, dense E8M0 scale); B uses per-group dual-quant.  fwd / dgrad
    read the padded layout (group_offs_padded_rowwise); the output is
    over-allocated to the padded rows, group_offs_out packs each group tight,
    and the caller slices [:total_m].  wgrad output (G, N, K) is
    padding-independent.
    """

    @staticmethod
    def forward(
        ctx,
        a: Union[torch.Tensor, QuantizedTensor],
        b: Union[torch.Tensor, QuantizedTensor],
        a_t: Optional[QuantizedTensor],
        b_t: Optional[QuantizedTensor],
        group_lens: torch.Tensor,  # [B,] int64
        group_offs: torch.Tensor,  # [B + 1,] int64
        trans_b: bool,
        out_dtype: torch.dtype,
        config: Float8QuantConfig,
        num_cu: int | None,
        fuse_bgrad_accum_pattern: Union[None, str] = None,
    ):
        # MX GEMMs that read block16 take these recipes, or NotImplementedError before b is marked (with a fuse
        # pattern: also for a main_grad they cannot add into)
        who, fuse = "grouped_gemm_fp8 (MX_BLOCKWISE)", fuse_bgrad_accum_pattern
        block16 = dispatch_fp8.mxfp8_operand_format(a.device.index) == mx.BLOCK16
        recipes = block16 and mx1250_recipes(who, config, out_dtype, a, a_t, b, b_t, fuse=fuse)
        fuse_bgrad_accum, main_grad = _setup_fused_grad_accum(b, fuse_bgrad_accum_pattern)

        supported_mxfp8_backend, reason = check_mxfp8_support()
        assert supported_mxfp8_backend, reason

        assert config.granularity == ScalingGranularity.MX_BLOCKWISE
        assert a.ndim == 2 and b.ndim == 3
        assert trans_b, "MXFP8 grouped GEMM only supports trans_b=True (NT layout)."

        a_dtype = b_dtype = _get_fp8_dtype(config.format, True)

        a_scaling_recipe = ScalingRecipe()
        a_t_scaling_recipe, b_scaling_recipe = a_scaling_recipe, ScalingRecipe(use_2d_block=True)
        if recipes:
            a_scaling_recipe, a_t_scaling_recipe, b_scaling_recipe = recipes
        if not isinstance(a, QuantizedTensor):
            # NOTE: If a is not a QuantizedTensor use grouped_quantize_fp8_with_trans to avoid call dequantize.
            (
                a_fp8_row,
                a_scale_row,
                a_fp8_col,
                a_scale_col,
                _,
                group_offs_padded_rowwise,
                _,
                _,
            ) = grouped_quantize_fp8_with_trans(
                a,
                a_dtype,
                config.granularity,
                group_lens,
                group_offs,
                block_size=config.block_size,
                scaling_recipe=a_scaling_recipe,
                scaling_recipe_for_trans=a_t_scaling_recipe,
            )
        else:
            quantized_a = a
            check_quantized_tensor(quantized_a, config, axis=-1, scaling_recipe=a_scaling_recipe)

            if a_t is None:
                quantized_a_t = QuantizedTensor.quantize(
                    quantized_a.dequantize(),
                    quantized_a.real_dtype,
                    config.granularity,
                    axis=-2,
                    block_size=config.block_size,
                    scaling_recipe=a_t_scaling_recipe,
                    group_lens=group_lens,
                )
            else:
                assert isinstance(a_t, QuantizedTensor)
                quantized_a_t = a_t

            a_fp8_row = quantized_a.qdata
            a_scale_row = quantized_a.scale_inv
            a_fp8_col = quantized_a_t.qdata
            a_scale_col = quantized_a_t.scale_inv

            group_offs_padded_rowwise = quantized_a.group_offs

        if not isinstance(b, QuantizedTensor):
            # NOTE: If b is not a QuantizedTensor use quantize_fp8_with_trans to avoid call dequantize.

            b_fp8_row, b_scale_row, b_fp8_col, b_scale_col = quantize_fp8_with_trans(
                b,
                b_dtype,
                config.granularity,
                block_size=config.block_size,
                scaling_recipe=b_scaling_recipe,
                scaling_recipe_for_trans=b_scaling_recipe,
            )
            b_row_k_blocked = b_col_k_blocked = False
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
                    scaling_recipe=b_scaling_recipe,
                )
            else:
                assert isinstance(b_t, QuantizedTensor)
                quantized_b_t = b_t

            b_fp8_row = quantized_b.qdata
            b_scale_row = quantized_b.scale_inv
            b_fp8_col = quantized_b_t.qdata
            b_scale_col = quantized_b_t.scale_inv
            b_row_k_blocked = quantized_b.k_blocked
            b_col_k_blocked = quantized_b_t.k_blocked

        total_m = int(a.size(0))
        # fwd: read rowwise-padded layout (group_offs_padded_rowwise); the output
        # is over-allocated to the padded rows, group_offs_out packs each group
        # tight, then slice [:total_m] back to the user-visible shape.
        out = grouped_gemm_fp8_impl(
            a_fp8_row,
            b_fp8_row,
            a_scale_row,
            b_scale_row,
            group_lens,
            group_offs_padded_rowwise,
            trans_a=False,
            trans_b=True,
            out_dtype=out_dtype,
            granularity=ScalingGranularity.MX_BLOCKWISE.value,
            num_cu=num_cu,
            group_offs_out=group_offs,
            b_k_blocked=b_row_k_blocked,
        )
        out = out[:total_m]

        ctx.save_for_backward(
            a_fp8_col,
            a_scale_col,
            b_fp8_col,
            b_scale_col,
            group_lens,
            group_offs,
        )
        ctx.config = config
        ctx.out_dtype = out_dtype
        ctx.num_cu = num_cu
        ctx.total_m = total_m
        ctx.b_col_k_blocked = b_col_k_blocked
        ctx.fuse_bgrad_accum = fuse_bgrad_accum
        ctx.main_grad = main_grad
        ctx.block16 = block16
        return out

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        grad_out = _ensure_contiguous_grad_out(grad_out)
        (a_fp8_col, a_scale_col, b_fp8_col, b_scale_col, group_lens, group_offs) = ctx.saved_tensors
        grad_out_dtype = _get_fp8_dtype(ctx.config.format, False)
        # in block16, grad_out's two copies are A operands of the MX GEMMs
        grad_out_scaling_recipe = MX_A if ctx.block16 else ScalingRecipe()

        (
            grad_out_fp8_row,
            grad_out_scale_row,
            grad_out_t_fp8,
            grad_out_t_scale,
            _,
            group_offs_padded_rowwise,
            group_lens_padded_colwise,
            group_offs_padded_colwise,
        ) = grouped_quantize_fp8_with_trans(
            grad_out,
            grad_out_dtype,
            ctx.config.granularity,
            group_lens,
            group_offs,
            block_size=ctx.config.block_size,
            scaling_recipe=grad_out_scaling_recipe,
            scaling_recipe_for_trans=grad_out_scaling_recipe,
        )

        # dgrad: grad_a = grad_out @ b_col^T  (same single NT op as fwd)
        grad_a = grouped_gemm_fp8_impl(
            grad_out_fp8_row,
            b_fp8_col,
            grad_out_scale_row,
            b_scale_col,
            group_lens,
            group_offs_padded_rowwise,
            trans_a=False,
            trans_b=True,
            out_dtype=ctx.out_dtype,
            granularity=ScalingGranularity.MX_BLOCKWISE.value,
            num_cu=ctx.num_cu,
            group_offs_out=group_offs,
            b_k_blocked=ctx.b_col_k_blocked,
        )
        grad_a = grad_a[: ctx.total_m]

        # wgrad: grad_b[g] = grad_out_col[g] @ a_col[g]^T  (variable-K over colwise-128 M_g)
        grad_b = _grouped_gemm_fp8_variable_k_impl_wrapper(
            grad_out_t_fp8,
            a_fp8_col,
            grad_out_t_scale,
            a_scale_col,
            group_lens_padded_colwise,
            group_offs_padded_colwise,
            trans_a=False,
            trans_b=False,
            trans_c=False,
            out_dtype=ctx.out_dtype,
            granularity=ScalingGranularity.MX_BLOCKWISE.value,
            num_cu=ctx.num_cu,
            inplace_add_to_out=ctx.fuse_bgrad_accum,
            out=ctx.main_grad,
        )
        # NT-only: wgrad already produces grad_b as (G, N, K) matching b.
        return (
            grad_a,  # a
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
        )


@torch._dynamo.disable(
    recursive=True,
    reason=(
        "Grouped FP8 GEMM constructs (Grouped)QuantizedTensor wrapper subclasses "
        "inside its autograd.Function.forward and reads their inner tensors "
        "(data / scale_inv / group_lens / group_offs). Dynamo cannot recover Python "
        "sources for those graph-internal inner tensors, tripping gb0116 "
        "('SourcelessBuilder.create cannot wrap FakeTensor'). "
    ),
)
def grouped_gemm_fp8(
    a: Union[torch.Tensor, QuantizedTensor, QuantizedTensorPair],
    b: Union[torch.Tensor, QuantizedTensor, QuantizedTensorPair],
    group_lens: torch.Tensor,
    group_offs: Union[torch.Tensor, None] = None,
    trans_b: bool = True,
    out_dtype: Union[torch.dtype, None] = None,
    config: Union[Float8QuantConfig, None] = None,
    num_cu: int | None = None,
    fuse_bgrad_accum_pattern: Union[None, str] = None,
) -> torch.Tensor:
    """Grouped GEMM with FP8 quantization.

    This function automatically quantizes input tensors to FP8 based on the config,
    performs grouped matrix multiplication, and returns the result in the original dtype.

    Args:
        a: Input tensor A with shape [bs * m, k] (float16 or bfloat16).
            Can also be a pre-quantized :class:`QuantizedTensor` (grouped), or
            a :class:`QuantizedTensorPair` carrying both ``data`` (row-wise) and
            the backward-direction ``data_t`` (col-wise) for ROWWISE granularity.
        b: Input tensor B with shape [bs, k, n] or [bs, n, k] if trans_b (float16 or bfloat16).
            Same pre-quantized variants as ``a`` are accepted.
        group_lens: Group lengths tensor [bs] (int64)
        trans_b: Whether B is transposed (default: True)
        out_dtype: Output dtype (default: None, inferred from input dtypes)
        config: FP8 quantization config. If None, uses default (TENSORWISE, E4M3, DYNAMIC)
        num_cu: Cap on the number of compute units the grouped GEMM may use
            (limits the persistent-kernel grid). If None, uses all CUs on the device.
            For MXFP8 a hint: a kernel that cannot cap its grid runs on every CU.
        fuse_bgrad_accum_pattern: ``"megatron"`` adds the weight gradient into ``b.main_grad`` in the backward pass.
            TENSORWISE and MX_BLOCKWISE only.

    Returns:
        Output tensor with shape [m, n] (same dtype as input)
    """
    if config is None:
        config = Float8QuantConfig()
    if config.default_backend is not None:
        raise ValueError(
            "Float8QuantConfig.default_backend is read by the dense FP8 GEMMs only; "
            "grouped_gemm_fp8 picks its backends per stage. Use a config without it, or "
            "set_grouped_gemm_backend() / PRIMUS_TURBO_GROUPED_GEMM_BACKEND."
        )
    if config.dgrad_format is not None or config.wgrad_format is not None or config.fp4_backward is not None:
        raise ValueError(
            "Float8QuantConfig.dgrad_format / wgrad_format / fp4_backward (the MXFP4 backward) are read by "
            "the dense gemm_fp8 only; grouped_gemm_fp8 would run an MXFP8 backward. Use a config without them for "
            "the grouped layers."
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

    if config.granularity == ScalingGranularity.TENSORWISE:
        # TENSORWISE has a single scalar scale (no col-wise trans cache needed);
        # the inner ``data_t`` is ignored if provided.
        return FP8GroupedGemmTensorFunc.apply(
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
        )
    elif config.granularity == ScalingGranularity.ROWWISE:
        if fuse_bgrad_accum_pattern is not None:
            raise NotImplementedError(
                "grouped_gemm_fp8 (ROWWISE): no backend adds the weight gradient into main_grad. Use "
                "fuse_bgrad_accum_pattern=None, which leaves the accumulation to autograd."
            )
        return FP8GroupedGemmRowFunc.apply(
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
        )
    elif config.granularity == ScalingGranularity.MX_BLOCKWISE:
        return FP8GroupedGemmMXFunc.apply(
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
        )
    else:
        raise ValueError(
            "grouped_gemm_fp8 takes the granularities TENSORWISE, ROWWISE and MX_BLOCKWISE, not "
            f"{config.granularity.name}"
        )
