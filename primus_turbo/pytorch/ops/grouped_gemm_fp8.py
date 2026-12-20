###############################################################################
# Copyright (c) 2025, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

from typing import Optional, Union

import torch

from primus_turbo.pytorch.core import fp8blk_weight_cache
from primus_turbo.pytorch.core.backend import (
    BackendType,
)
from primus_turbo.pytorch.core.low_precision import (
    Float8QuantConfig,
    ScalingGranularity,
    ScalingRecipe,
    check_mxfp8_support,
    mxfp8_weight_scaling_recipe,
)
from primus_turbo.pytorch.core.quantized_tensor import (
    QuantizedTensor,
    QuantizedTensorPair,
    check_quantized_tensor,
)
from primus_turbo.pytorch.core.utils import is_gfx950
from primus_turbo.pytorch.kernels.grouped_gemm.grouped_gemm_fp8_impl import (
    grouped_gemm_fp8_impl,
    grouped_gemm_fp8_variable_k_accum_impl,
    grouped_gemm_fp8_variable_k_impl,
)
from primus_turbo.pytorch.kernels.grouped_gemm.grouped_gemm_utils import (
    group_offs_from_lens,
)
from primus_turbo.pytorch.kernels.quantization.quantization_impl import (
    quant_fp8_blockwise_for_weight_impl,
    quant_fp8_blockwise_segment_m_row_col_impl,
)
from primus_turbo.pytorch.ops.quantization import (
    grouped_quantize_fp8_with_trans,
    quantize_fp8_with_trans,
)
from primus_turbo.pytorch.ops.utils import (
    _ensure_contiguous_grad_out,
    _get_dummy_wgrad,
    _get_fp8_dtype,
    _setup_fused_grad_accum,
)

__all__ = [
    "grouped_gemm_fp8",
]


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
    default_backend: int,
    inplace_add_to_out: bool = False,
    out: Optional[torch.Tensor] = None,
    m_real: Optional[int] = None,
    n_real: Optional[int] = None,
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
        default_backend=default_backend,
    )

    if not inplace_add_to_out:
        return grouped_gemm_fp8_variable_k_impl(*inputs, m_real=m_real, n_real=n_real, **options)

    assert out is not None, "out is required when inplace_add_to_out is True"
    grouped_gemm_fp8_variable_k_accum_impl(*inputs, out=out, m_real=m_real, n_real=n_real, **options)
    return _get_dummy_wgrad(out.shape, out_dtype)


class FP8GroupedGemmBlockFunc(torch.autograd.Function):
    """BLOCKWISE grouped GEMM autograd"""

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

        assert config.granularity == ScalingGranularity.BLOCKWISE
        assert config.block_size in [128], "Only block_size 128 is supported currently."
        if isinstance(a, QuantizedTensor):
            # TODO(ruibin): grouped BLOCKWISE emits fused pre-shuffled row / segment-padded col scales, from the quant kernel, it is not compatible with the QuantizedTensor."
            raise NotImplementedError(
                "FP8GroupedGemmBlockFunc does not support a pre-quantized activation `a`"
            )
        assert a.ndim == 2, "Input tensor must be 2-dimensional."
        assert b.ndim == 3, "Weight tensor must be 3-dimensional."
        assert group_lens.size(0) == b.size(0), "group_lens size must match b size(0)."
        assert out_dtype in [torch.float16, torch.bfloat16]

        a_dtype = _get_fp8_dtype(config.format, True)
        b_dtype = _get_fp8_dtype(config.format, True)

        # --- A side: fused row + segment-padded col grouped quant in one bf16 read.
        gemm_n = b.size(-2) if trans_b else b.size(-1)
        a_fp8_row, a_fp8_col, a_scale_row, a_scale_col, _, _ = quant_fp8_blockwise_segment_m_row_col_impl(
            a, a_dtype, config.block_size, group_lens, group_offs, gemm_other_dim=gemm_n
        )

        # --- B side: 2D-block weight, reused unchanged in fwd + bwd. If the caller
        # pre-quantized it as a QuantizedTensor, reuse its buffers directly. ---
        b_scaling_recipe = ScalingRecipe(use_2d_block=True)
        wc = None if isinstance(b, QuantizedTensor) else fp8blk_weight_cache.lookup(b, b_dtype)
        if isinstance(b, QuantizedTensor):
            check_quantized_tensor(b, config, scaling_recipe=b_scaling_recipe)
            b_fp8, b_scale = b.qdata, b.scale_inv
        elif wc is not None:  # PRIMUS_TURBO_FP8_WCACHE: quantized by the optimizer step
            b_fp8, b_scale = wc.w, wc.scale_inv
        else:
            b_fp8, b_scale = quant_fp8_blockwise_for_weight_impl(b, b_dtype, block_size=config.block_size)

        out = grouped_gemm_fp8_impl(
            a_fp8_row,
            b_fp8,
            a_scale_row,
            b_scale,
            group_lens,
            group_offs,
            trans_a=False,
            trans_b=trans_b,
            out_dtype=out_dtype,
            granularity=config.granularity.value,
            num_cu=num_cu,
            default_backend=BackendType.TRITON.value,
        )

        ctx.save_for_backward(
            a_fp8_col,
            a_scale_col,
            b_fp8,
            b_scale,
            group_lens,
            group_offs,
        )
        ctx.trans_a = False
        ctx.trans_b = trans_b
        ctx.config = config
        ctx.out_dtype = out_dtype
        ctx.num_cu = num_cu
        ctx.fuse_bgrad_accum = fuse_bgrad_accum
        ctx.main_grad = main_grad

        return out

    @staticmethod
    def backward(ctx, grad_out):
        grad_out = _ensure_contiguous_grad_out(grad_out)

        (
            a_fp8_col,
            a_scale_col,
            b_fp8,
            b_scale,
            group_lens,
            group_offs,
        ) = ctx.saved_tensors
        block_size = ctx.config.block_size
        grad_out_dtype = _get_fp8_dtype(ctx.config.format, False)

        # --- grad_out: fused row + segment-padded col grouped quant in one bf16 read.
        gemm_k = b_fp8.size(-1) if ctx.trans_b else b_fp8.size(-2)
        (
            grad_out_fp8_row,
            grad_out_fp8_col,
            grad_out_scale_row,
            grad_out_scale_col,
            var_k_group_lens,
            var_k_group_offs,
        ) = quant_fp8_blockwise_segment_m_row_col_impl(
            grad_out, grad_out_dtype, block_size, group_lens, group_offs, gemm_other_dim=gemm_k
        )

        # grad_a: grad_out @ b^T
        grad_a = grouped_gemm_fp8_impl(
            grad_out_fp8_row,
            b_fp8,
            grad_out_scale_row,
            b_scale,
            group_lens,
            group_offs,
            trans_a=False,
            trans_b=not ctx.trans_b,
            out_dtype=ctx.out_dtype,
            granularity=ctx.config.granularity.value,
            num_cu=ctx.num_cu,
            default_backend=BackendType.TRITON.value,
        )

        grad_b = _grouped_gemm_fp8_variable_k_impl_wrapper(
            a_fp8_col,
            grad_out_fp8_col,
            a_scale_col,
            grad_out_scale_col,
            var_k_group_lens,
            var_k_group_offs,
            trans_a=not ctx.trans_a,
            trans_b=False,
            trans_c=ctx.trans_b,
            out_dtype=ctx.out_dtype,
            granularity=ctx.config.granularity.value,
            num_cu=ctx.num_cu,
            default_backend=BackendType.TRITON.value,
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
        fuse_bgrad_accum_pattern: Union[None, str] = None,
    ):
        fuse_bgrad_accum, main_grad = _setup_fused_grad_accum(b, fuse_bgrad_accum_pattern)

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
            default_backend=BackendType.TRITON.value,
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
        ctx.fuse_bgrad_accum = fuse_bgrad_accum
        ctx.main_grad = main_grad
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
            default_backend=BackendType.TRITON.value,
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
            default_backend=BackendType.TRITON.value,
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

        # Opt-in pad zero-fills K->Kp and weight N->Np; n_real recovers the tight output.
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
                pad_align_last=128,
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
                pad_align_last=128,
                pad_align_penultimate=128,
            )

        k_real = quantized_a.shape[-1]
        real_N = quantized_b.shape[-2] if trans_b else quantized_b.shape[-1]
        n_pitch = quantized_b.qdata.shape[-2] if trans_b else quantized_b.qdata.shape[-1]
        n_real = real_N if real_N != n_pitch else None
        default_backend = BackendType.FLYDSL.value if is_gfx950() else BackendType.TRITON.value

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
            default_backend=default_backend,
            maybe_pre_sync=True,
            n_real=n_real,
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
        ctx.k_real = k_real
        ctx.n_real = real_N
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

        k_real = ctx.k_real
        n_real = ctx.n_real
        k_pitch = a_fp8.shape[-1]
        n_pitch = b_fp8.shape[-2] if ctx.trans_b else b_fp8.shape[-1]
        default_backend = BackendType.FLYDSL.value if is_gfx950() else BackendType.TRITON.value

        grad_out_dtype = _get_fp8_dtype(ctx.config.format, False)
        quantized_grad_out = QuantizedTensor.quantize(
            grad_out,
            grad_out_dtype,
            ctx.config.granularity,
            axis=-1,
            block_size=ctx.config.block_size,
            group_lens=group_lens,
            pad_align_last=128,
        )
        go_qdata, go_scale_inv = quantized_grad_out.qdata, quantized_grad_out.scale_inv
        assert go_qdata.shape[-1] == n_pitch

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
            default_backend=default_backend,
            n_real=(k_real if k_real != k_pitch else None),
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
            default_backend=default_backend,
            inplace_add_to_out=ctx.fuse_bgrad_accum,
            out=ctx.main_grad,
            m_real=(n_real if n_real != n_pitch else None),
            n_real=(k_real if k_real != k_pitch else None),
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
    """MXFP8 grouped GEMM autograd (MX_BLOCKWISE), Triton backend.

    Same interface as the hip path; only the backend differs
    (default_backend=TRITON).  A / grad_out use grouped dual-quant (padded
    per-group M, dense E8M0 scale); B uses per-group dual-quant.  fwd / dgrad
    read the padded layout (group_offs_padded_rowwise); the output is
    over-allocated to the padded rows, group_offs_out packs each group tight,
    and the caller slices [:total_m].  wgrad output (G, N, K) is
    padding-independent.  When hip MX kernels land, only default_backend
    needs to flip to TURBO.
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
        fuse_bgrad_accum, main_grad = _setup_fused_grad_accum(b, fuse_bgrad_accum_pattern)

        supported_mxfp8_backend, reason = check_mxfp8_support()
        assert supported_mxfp8_backend, reason

        assert config.granularity == ScalingGranularity.MX_BLOCKWISE
        assert a.ndim == 2 and b.ndim == 3
        assert trans_b, "MXFP8 grouped GEMM only supports trans_b=True (NT layout)."

        a_dtype = b_dtype = _get_fp8_dtype(config.format, True)

        from primus_turbo.pytorch.ops import scheme2 as _s2

        _hs_a = _hs_b = None
        if _s2.producer() and (_s2.GROUPED_ROWS or _s2.GROUPED_ALT):  # sign-scheme fused S3: signs written by the quantizers
            _R, _A = _s2.GROUPED_ROWS, _s2.GROUPED_ALT
            _c0 = _s2.peek_call()
            _pr = _s2.bwd_calls(_c0)
            _kw = _s2.key(_pr[1], "B") if _pr else None  # a colwise = wgrad B operand
            _th = bool(_R and _pr)
            _kb, _kd, _thd = _s2.fwd_bkeys(_c0, _pr, _R)  # b rowwise (fwd B) / b colwise (dgrad B) keys
            _hs_a = _s2.hip_signs((_s2.key(_c0, "A"), _R, _A), (_kw, _th, False))
            _hs_b = _s2.hip_signs((_kb, _R, False), (_kd, _thd, False))

        a_scaling_recipe = ScalingRecipe()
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
            ) = _s2.signed_call(_hs_a, grouped_quantize_fp8_with_trans,
                a,
                a_dtype,
                config.granularity,
                group_lens,
                group_offs,
                block_size=config.block_size,
                scaling_recipe=a_scaling_recipe,
                scaling_recipe_for_trans=a_scaling_recipe,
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
                    scaling_recipe=a_scaling_recipe,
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

        # Expert weights: 1x32 blocks along K in both copies (row-wise: fwd, column-wise: dgrad), as in TE;
        # PRIMUS_TURBO_MXFP8_WEIGHT_2D_BLOCK=1 restores the shared 32x32 tile scale.
        b_scaling_recipe = mxfp8_weight_scaling_recipe()
        if not isinstance(b, QuantizedTensor):
            # NOTE: If b is not a QuantizedTensor use quantize_fp8_with_trans to avoid call dequantize.

            _wst = _s2.wstash_take(b, _hs_b)  # sign-scheme fused S3: later micro-batch of the step -> re-signed stash
            if _wst is not None:
                b_fp8_row, b_scale_row, b_fp8_col, b_scale_col = _wst
            else:
                b_fp8_row, b_scale_row, b_fp8_col, b_scale_col = _s2.signed_call(_hs_b, quantize_fp8_with_trans,
                    b,
                    b_dtype,
                    config.granularity,
                    block_size=config.block_size,
                    scaling_recipe=b_scaling_recipe,
                    scaling_recipe_for_trans=b_scaling_recipe,
                )
                _s2.wstash_put(b, (b_fp8_row, b_scale_row, b_fp8_col, b_scale_col), _hs_b)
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

        _s2.note("grouped_fwd", a_fp8_row.shape, b_fp8_row.shape)
        a_g, b_g = a_fp8_row, b_fp8_row
        _GR, _GA = _s2.GROUPED_ROWS, _s2.GROUPED_ALT
        _c = None
        # Sign schemes. rows (S2): M = tokens (padded rowwise layout -> tight token index), N = expert out features
        # (same signs for all experts). alt (S1): sigma(k // 128) on A along K + C-neg compile of the Triton kernel.
        _nb = None
        if _GR or _GA:
            _s2.need_ocp_fp8("grouped FP8 GEMM fwd", a_fp8_row, b_fp8_row)
            if b_row_k_blocked:
                raise ValueError(f"numbug sign scheme {_s2.SCHEME}: the k-blocked expert-weight layout is not "
                                 "supported")
            _c = _s2.next_call()
            ctx.nb_wpos = _s2.reg_call(_c, "fwd")  # weight-key policy (NUMBUG_S3_WKEY=step)
            _bm, _bn = _s2.key(_c, "A"), _s2.key(_c, "B")
            if _s2.FUSED:  # operands signed by the quantizers (re-signed here if not), output sign in the epilogue
                _nb = _s2.grouped_nb(_bm, _bn, _GR, _GA, glob=_s2.epi_glob(a_fp8_row.shape[1]) if _GA else 0, ops=0,
                                     role="fwd")
                _wa = _s2.tag(_bm, _GR, _GA)
                _ha = _s2.tag_of(_hs_a, "row")
                _map = (_s2.pad_row_map(total_m, a_fp8_row.shape[0], group_offs_padded_rowwise, group_offs, group_lens)
                        if (_GR and _ha != _wa) else None)
                a_g = _s2.resign(a_fp8_row, _ha, _wa, 0, _map)
                b_g = _s2.resign(b_fp8_row, _s2.tag_of(_hs_b, "row"), _s2.tag(_bn, _GR, False), 1)
            else:
                _map = (_s2.pad_row_map(total_m, a_fp8_row.shape[0], group_offs_padded_rowwise, group_offs, group_lens)
                        if _GR else None)
                a_g = _s2.flip_rows(a_fp8_row, _bm, 0, _map, rows=_GR, alt=_GA)
                b_g = _s2.flip_rows(b_fp8_row, _bn, 1) if _GR else b_fp8_row
        # fwd: read rowwise-padded layout (group_offs_padded_rowwise); the output
        # is over-allocated to the padded rows, group_offs_out packs each group
        # tight, then slice [:total_m] back to the user-visible shape.
        with _s2.grouped_launch(_GA, "_grouped_mxfp8_persistent_gemm_kernel", _nb) as _kh:
          out = grouped_gemm_fp8_impl(
            a_g,
            b_g,
            a_scale_row,
            b_scale_row,
            group_lens,
            group_offs_padded_rowwise,
            trans_a=False,
            trans_b=True,
            out_dtype=out_dtype,
            granularity=ScalingGranularity.MX_BLOCKWISE.value,
            num_cu=num_cu,
            default_backend=BackendType.FLYDSL.value,
            group_offs_out=group_offs,
            b_k_blocked=b_row_k_blocked,
        )
        out = out[:total_m]
        if (_GR or _GA) and _nb is None:
            _s2.unsign_(out, _bm, _bn, rows=_GR, glob=_s2.epi_glob(a_fp8_row.shape[1]) if _GA else 0)
        _lay, _gn = _s2.gemm_id("grouped", "fwd")
        if _s2.INJ != 0.0:  # optional output perturbation for sensitivity tests (same kernel / layout / out dtype, plain compile)
            with _s2.grouped_launch(False, "_grouped_mxfp8_persistent_gemm_kernel"):
                _ab = grouped_gemm_fp8_impl(
                    _s2.abs8(a_fp8_row), _s2.abs8(b_fp8_row), a_scale_row, b_scale_row, group_lens,
                    group_offs_padded_rowwise, trans_a=False, trans_b=True, out_dtype=out_dtype,
                    granularity=ScalingGranularity.MX_BLOCKWISE.value, num_cu=num_cu,
                    default_backend=BackendType.FLYDSL.value, group_offs_out=group_offs, b_k_blocked=b_row_k_blocked,
                )[:total_m]
            _s2.inject_(out, _ab, _gn, "fwd")
            del _ab
        _s2.nanchk("grouped/fwd", out, (a_fp8_row, b_fp8_row), (a_scale_row, b_scale_row), f"lens {group_lens.tolist()}")
        _s2.record("grouped", "fwd", _kh.backend, total_m, b_fp8_row.shape[1], a_fp8_row.shape[1], _GR, _GA,
                   _c, total_m, b_fp8_row.shape[1], a_fp8_row.device, layer=_lay, gemm=_gn)
        _s2.probe_gnt(grouped_gemm_fp8_impl, a_fp8_row, a_scale_row, b_fp8_row, b_scale_row, out, group_lens,
                      group_offs_padded_rowwise,
                      dict(trans_a=False, trans_b=True, out_dtype=out_dtype,
                           granularity=ScalingGranularity.MX_BLOCKWISE.value, num_cu=num_cu,
                           default_backend=BackendType.FLYDSL.value), "fwd", _lay, _gn,
                      have=(_s2.tag_of(_hs_a, "row"), _s2.tag_of(_hs_b, "row")))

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
        ctx.nb_tags = ((_s2.tag_of(_hs_a, "col"), _s2.tag_of(_hs_b, "col")) if (_s2.FUSED and (_GR or _GA)) else None)
        ctx.b_col_k_blocked = b_col_k_blocked
        ctx.fuse_bgrad_accum = fuse_bgrad_accum
        ctx.main_grad = main_grad
        return out

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        grad_out = _ensure_contiguous_grad_out(grad_out)
        (a_fp8_col, a_scale_col, b_fp8_col, b_scale_col, group_lens, group_offs) = ctx.saved_tensors
        grad_out_dtype = _get_fp8_dtype(ctx.config.format, False)
        from primus_turbo.pytorch.ops import scheme2 as _s2

        _s2.note_backward()
        _hs_g = None
        if _s2.producer() and (_s2.GROUPED_ROWS or _s2.GROUPED_ALT):
            _R, _A = _s2.GROUPED_ROWS, _s2.GROUPED_ALT
            _cd0 = _s2.peek_call()
            _hs_g = _s2.hip_signs((_s2.key(_cd0, "A"), _R, _A), (_s2.key(_cd0 + 1, "A"), _R, _A))

        (
            grad_out_fp8_row,
            grad_out_scale_row,
            grad_out_t_fp8,
            grad_out_t_scale,
            _,
            group_offs_padded_rowwise,
            group_lens_padded_colwise,
            group_offs_padded_colwise,
        ) = _s2.signed_call(_hs_g, grouped_quantize_fp8_with_trans,
            grad_out,
            grad_out_dtype,
            ctx.config.granularity,
            group_lens,
            group_offs,
            block_size=ctx.config.block_size,
            scaling_recipe=ScalingRecipe(),
            scaling_recipe_for_trans=ScalingRecipe(),
        )

        _s2.note("grouped_dgrad", grad_out_fp8_row.shape, b_fp8_col.shape)
        _s2.note("grouped_wgrad", grad_out_t_fp8.shape, a_fp8_col.shape)
        go_g, bc_g, got_g, ac_g = grad_out_fp8_row, b_fp8_col, grad_out_t_fp8, a_fp8_col
        _GR, _GA = _s2.GROUPED_ROWS, _s2.GROUPED_ALT
        _cd = _cw = None
        _nbd = _nbw = None
        # Sign schemes. dgrad: M = tokens, N = expert in features, K = expert out features; wgrad: M = out, N = in
        # features, K = tokens (colwise-padded, each group a multiple of 128; sigma by global 128-block, per-group
        # output sign).
        if _GR or _GA:
            _s2.need_ocp_fp8("grouped FP8 GEMM dgrad / wgrad", grad_out_fp8_row, b_fp8_col, grad_out_t_fp8, a_fp8_col)
            if ctx.b_col_k_blocked:
                raise ValueError(f"numbug sign scheme {_s2.SCHEME}: the k-blocked expert-weight layout is not "
                                 "supported")
            if ctx.fuse_bgrad_accum:  # beta = 1 variable-K wgrad: the old main_grad would enter before the output sign
                raise ValueError(f"numbug sign scheme {_s2.SCHEME}: grouped MoE wgrad with gradient-accumulation "
                                 "fusion (beta = 1 into main_grad, fuse_bgrad_accum_pattern) is not supported; turn "
                                 "the expert wgrad accumulation fusion off")
            _cd = _s2.next_call()
            _s2.reg_call(_cd, "dgrad", wpos=getattr(ctx, "nb_wpos", None))
            _dm, _dn = _s2.key(_cd, "A"), _s2.key(_cd, "B")
            _cw = _s2.next_call()
            _wm, _wn = _s2.key(_cw, "A"), _s2.key(_cw, "B")
            if _s2.FUSED:  # operands signed by the quantizers (re-signed here if not), output signs in the epilogues
                _nbd = _s2.grouped_nb(_dm, _dn, _GR, _GA, glob=_s2.epi_glob(grad_out_fp8_row.shape[1]) if _GA else 0,
                                      ops=0, role="dgrad")
                _nbw = _s2.grouped_nb(_wm, _wn, _GR, _GA, gglob=True, ops=0, role="wgrad")
                _tg = ctx.nb_tags if getattr(ctx, "nb_tags", None) is not None else (None, None)
                _wd = _s2.tag(_dm, _GR, _GA)
                _hd = _s2.tag_of(_hs_g, "row")
                _map = (_s2.pad_row_map(ctx.total_m, grad_out_fp8_row.shape[0], group_offs_padded_rowwise, group_offs,
                                        group_lens) if (_GR and _hd != _wd) else None)
                go_g = _s2.resign(grad_out_fp8_row, _hd, _wd, 0, _map)
                bc_g = _s2.resign(b_fp8_col, _tg[1], _s2.tag(_dn, _GR, False), 1)
                got_g = _s2.resign(grad_out_t_fp8, _s2.tag_of(_hs_g, "col"), _s2.tag(_wm, _GR, _GA), 0)
                ac_g = _s2.resign(a_fp8_col, _tg[0], _s2.tag(_wn, _GR, False), 0)
            else:
                _map = (_s2.pad_row_map(ctx.total_m, grad_out_fp8_row.shape[0], group_offs_padded_rowwise, group_offs,
                                        group_lens) if _GR else None)
                go_g = _s2.flip_rows(grad_out_fp8_row, _dm, 0, _map, rows=_GR, alt=_GA)
                bc_g = _s2.flip_rows(b_fp8_col, _dn, 1) if _GR else b_fp8_col
                got_g = _s2.flip_rows(grad_out_t_fp8, _wm, 0, rows=_GR, alt=_GA)
                ac_g = _s2.flip_rows(a_fp8_col, _wn, 0) if _GR else a_fp8_col
        _dev = grad_out_fp8_row.device
        # dgrad: grad_a = grad_out @ b_col^T  (same single NT op as fwd)
        with _s2.grouped_launch(_GA, "_grouped_mxfp8_persistent_gemm_kernel", _nbd) as _kh:
          grad_a = grouped_gemm_fp8_impl(
            go_g,
            bc_g,
            grad_out_scale_row,
            b_scale_col,
            group_lens,
            group_offs_padded_rowwise,
            trans_a=False,
            trans_b=True,
            out_dtype=ctx.out_dtype,
            granularity=ScalingGranularity.MX_BLOCKWISE.value,
            num_cu=ctx.num_cu,
            default_backend=BackendType.FLYDSL.value,
            group_offs_out=group_offs,
            b_k_blocked=ctx.b_col_k_blocked,
        )
        grad_a = grad_a[: ctx.total_m]
        if (_GR or _GA) and _nbd is None:
            _s2.unsign_(grad_a, _dm, _dn, rows=_GR, glob=_s2.epi_glob(grad_out_fp8_row.shape[1]) if _GA else 0)
        _lay, _gn = _s2.gemm_id("grouped", "dgrad")
        if _s2.INJ != 0.0:  # output perturbation
            with _s2.grouped_launch(False, "_grouped_mxfp8_persistent_gemm_kernel"):
                _ab = grouped_gemm_fp8_impl(
                    _s2.abs8(grad_out_fp8_row), _s2.abs8(b_fp8_col), grad_out_scale_row, b_scale_col, group_lens,
                    group_offs_padded_rowwise, trans_a=False, trans_b=True, out_dtype=ctx.out_dtype,
                    granularity=ScalingGranularity.MX_BLOCKWISE.value, num_cu=ctx.num_cu,
                    default_backend=BackendType.FLYDSL.value, group_offs_out=group_offs,
                    b_k_blocked=ctx.b_col_k_blocked,
                )[: ctx.total_m]
            _s2.inject_(grad_a, _ab, _gn, "dgrad")
            del _ab
        _s2.nanchk("grouped/dgrad", grad_a, (grad_out_fp8_row, b_fp8_col), (grad_out_scale_row, b_scale_col), f"lens {group_lens.tolist()}")
        _s2.record("grouped", "dgrad", _kh.backend, ctx.total_m, b_fp8_col.shape[1], grad_out_fp8_row.shape[1], _GR,
                   _GA, _cd, ctx.total_m, b_fp8_col.shape[1], _dev, layer=_lay, gemm=_gn)
        _s2.probe_gnt(grouped_gemm_fp8_impl, grad_out_fp8_row, grad_out_scale_row, b_fp8_col, b_scale_col, grad_a,
                      group_lens, group_offs_padded_rowwise,
                      dict(trans_a=False, trans_b=True, out_dtype=ctx.out_dtype,
                           granularity=ScalingGranularity.MX_BLOCKWISE.value, num_cu=ctx.num_cu,
                           default_backend=BackendType.FLYDSL.value), "dgrad", _lay, _gn,
                      have=(_s2.tag_of(_hs_g, "row"), (getattr(ctx, "nb_tags", None) or (None, None))[1]))

        # wgrad: grad_b[g] = grad_out_col[g] @ a_col[g]^T  (variable-K over colwise-128 M_g)
        # FlyDSL on both paths: its beta=1 epilogue accumulates into a bf16/fp16/fp32
        # main_grad (fp32 is what Megatron allocates by default).
        _wkw = dict(trans_a=False, trans_b=False, trans_c=False, out_dtype=ctx.out_dtype,
                    granularity=ScalingGranularity.MX_BLOCKWISE.value, num_cu=ctx.num_cu,
                    default_backend=BackendType.FLYDSL.value)
        with _s2.grouped_launch(_GA, "_grouped_mxfp8_variable_k_gemm_kernel", _nbw) as _kh:
          grad_b = _grouped_gemm_fp8_variable_k_impl_wrapper(
            got_g,
            ac_g,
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
            default_backend=BackendType.FLYDSL.value,
            inplace_add_to_out=ctx.fuse_bgrad_accum,
            out=ctx.main_grad,
        )
        if (_GR or _GA) and _nbw is None:
            _s2.unsign_(grad_b, _wm, _wn, rows=_GR,
                        gglob=_s2.wgrad_gglob(group_offs_padded_colwise, grad_b.shape[0]) if _GA else None)
        if _s2.INJ != 0.0:  # output perturbation (name from the position counter, without consuming it)
            if ctx.fuse_bgrad_accum:
                raise ValueError("numbug NUMBUG_INJECT: no fused expert wgrad accumulation")
            _gn_w = _s2.peek_gemm_id("grouped", "wgrad")[1]
            with _s2.grouped_launch(False, "_grouped_mxfp8_variable_k_gemm_kernel"):
                _ab = _grouped_gemm_fp8_variable_k_impl_wrapper(
                    _s2.abs8(grad_out_t_fp8), _s2.abs8(a_fp8_col), grad_out_t_scale, a_scale_col,
                    group_lens_padded_colwise, group_offs_padded_colwise, trans_a=False, trans_b=False,
                    trans_c=False, out_dtype=ctx.out_dtype, granularity=ScalingGranularity.MX_BLOCKWISE.value,
                    num_cu=ctx.num_cu, default_backend=BackendType.FLYDSL.value,
                )
            _s2.inject_(grad_b, _ab, _gn_w, "wgrad")
            del _ab
        _s2.nanchk("grouped/wgrad", grad_b, (grad_out_t_fp8, a_fp8_col), (grad_out_t_scale, a_scale_col), f"lens {group_lens.tolist()} padlens {group_lens_padded_colwise.tolist()}")
        _lay, _gn = _s2.gemm_id("grouped", "wgrad")
        _s2.record("grouped", "wgrad", _kh.backend, grad_out_t_fp8.shape[0], a_fp8_col.shape[0],
                   grad_out_t_fp8.shape[1], _GR, _GA, _cw, grad_out_t_fp8.shape[0], a_fp8_col.shape[0], _dev,
                   layer=_lay, gemm=_gn)
        _s2.probe_gwg(_grouped_gemm_fp8_variable_k_impl_wrapper, grad_out_t_fp8, a_fp8_col, grad_out_t_scale,
                      a_scale_col, group_lens_padded_colwise, group_offs_padded_colwise, _wkw, grad_b, _lay, _gn,
                      have=(_s2.tag_of(_hs_g, "col"), (getattr(ctx, "nb_tags", None) or (None, None))[0]))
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

    Returns:
        Output tensor with shape [m, n] (same dtype as input)
    """
    if config is None:
        config = Float8QuantConfig()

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
            fuse_bgrad_accum_pattern,
        )
    elif config.granularity == ScalingGranularity.BLOCKWISE:
        # BLOCKWISE accepts a pre-quantized 2D-block weight (``b``); the activation
        # ``a`` must stay a raw tensor (fused pre-shuffled quant). ``a_data_t`` /
        # ``b_data_t`` are unused by ``FP8GroupedGemmBlockFunc``.
        return FP8GroupedGemmBlockFunc.apply(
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
        raise ValueError(f"Unsupported FP8 ScalingGranularity: {config.granularity}")
