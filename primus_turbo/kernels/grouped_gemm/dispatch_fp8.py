###############################################################################
# Copyright (c) 2025, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""The grouped GEMM for FP8 operands (tensorwise, rowwise and MXFP8 scales), one GEMM per expert of a mixture of
experts: which kernel runs a call. The operands come quantized, as codes and inverse scales.

- :func:`grouped_gemm_fp8`: ``out[rows of g] = a[rows of g] @ op(b[g])``, the forward and the gradient of ``a``;
- :func:`grouped_gemm_fp8_variable_k`: one product per group over its own contraction length, the gradient of
  the weights;
- :func:`grouped_gemm_fp8_variable_k_into`: the same, added to ``out``, or stored where the caller allows it.

``kernels/grouped_gemm/dispatch.py`` is the bf16 counterpart. One expert is not special here: its rows run through
the same kernels.
"""

import torch

from primus_turbo.common.backend import BackendChoice, BackendType, GlobalBackendManager, PrecisionType
from primus_turbo.common.device import arch_of, build_ck, is_gfx950, is_gfx1250
from primus_turbo.common.low_precision import ScalingGranularity, float8_e4m3, float8_e5m2
from primus_turbo.common.mxfp8 import mx1250_only_flydsl, mx1250_operands_ok, mx1250_out_ok
from primus_turbo.common.triton.grouped_rows.output_tail import grouped_gemm_output_tail_kernel
from primus_turbo.kernels._dispatch import BackendEntry, KernelBackend, TuneCache, written_buffer_key
from primus_turbo.kernels.grouped_gemm.dispatch import HIPBLASLT_WAITS, GroupedDispatcher, library_default

__all__ = [
    "adds_mx_into",
    "grouped_gemm_fp8",
    "grouped_gemm_fp8_variable_k",
    "grouped_gemm_fp8_variable_k_into",
]


def _default(a: torch.Tensor, granularity: ScalingGranularity, accumulate: bool = False) -> BackendChoice:
    """The default backend: the FlyDSL Cells for MXFP8, which no other backend runs, and a library elsewhere."""
    if granularity == ScalingGranularity.MX_BLOCKWISE:
        return BackendChoice(backend=BackendType.FLYDSL)
    return BackendChoice(backend=library_default(arch_of(a.device.index), accumulate))


_COMMON_SUPPORTED_DTYPES = (
    (float8_e4m3, float8_e4m3, torch.float16),
    (float8_e4m3, float8_e4m3, torch.bfloat16),
    (float8_e5m2, float8_e5m2, torch.float16),
    (float8_e5m2, float8_e5m2, torch.bfloat16),
)

_HYBRID_SUPPORTED_DTYPES = (
    (float8_e4m3, float8_e5m2, torch.float16),
    (float8_e4m3, float8_e5m2, torch.bfloat16),
    (float8_e5m2, float8_e4m3, torch.float16),
    (float8_e5m2, float8_e4m3, torch.bfloat16),
)


class GroupedGEMMFP8CKBackend(KernelBackend):
    SUPPORTED_GRANULARITIES = {
        ScalingGranularity.TENSORWISE,
        ScalingGranularity.ROWWISE,
    }

    SUPPORTED_DTYPES = set(_COMMON_SUPPORTED_DTYPES + _HYBRID_SUPPORTED_DTYPES)

    @staticmethod
    def can_handle(
        a: torch.Tensor,
        b: torch.Tensor,
        a_scales: torch.Tensor,
        b_scales: torch.Tensor,
        group_lens: torch.Tensor,
        group_offs: torch.Tensor,
        trans_a: bool,
        trans_b: bool,
        out_dtype: torch.dtype,
        granularity: ScalingGranularity,
        num_cu: int | None,
        **kwargs,
    ) -> bool:
        supported = True
        # check the CK backend was compiled into this build
        supported &= build_ck()
        supported &= not is_gfx1250()
        supported &= a.dim() == 2 and b.dim() == 3
        supported &= (a.dtype, b.dtype, out_dtype) in GroupedGEMMFP8CKBackend.SUPPORTED_DTYPES
        supported &= granularity in GroupedGEMMFP8CKBackend.SUPPORTED_GRANULARITIES
        supported &= not trans_a
        return supported

    @staticmethod
    def execute(
        a: torch.Tensor,
        b: torch.Tensor,
        a_scales: torch.Tensor,
        b_scales: torch.Tensor,
        group_lens: torch.Tensor,
        group_offs: torch.Tensor,
        trans_a: bool,
        trans_b: bool,
        out_dtype: torch.dtype,
        granularity: ScalingGranularity,
        num_cu: int | None,
        **kwargs,
    ):
        return torch.ops.primus_turbo_cpp_extension.ck_grouped_gemm_fp8(
            a,
            b,
            a_scales,
            b_scales,
            group_lens,
            group_offs,
            trans_a,
            trans_b,
            out_dtype,
            granularity.name,
            num_cu,
        )


class GroupedGEMMFP8VariableKCKBackend(KernelBackend):
    SUPPORTED_GRANULARITIES = {
        ScalingGranularity.TENSORWISE,
        ScalingGranularity.ROWWISE,
    }

    SUPPORTED_DTYPES = set(_COMMON_SUPPORTED_DTYPES + _HYBRID_SUPPORTED_DTYPES)

    @staticmethod
    def can_handle(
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
        granularity: ScalingGranularity,
        num_cu: int | None,
        inplace_add_to_out: bool = False,
        **kwargs,
    ) -> bool:
        supported = True
        # This backend has no beta=1 accumulate epilogue.
        supported &= not inplace_add_to_out
        # check the CK backend was compiled into this build
        supported &= build_ck()
        supported &= not is_gfx1250()
        supported &= a.dim() == 2 and b.dim() == 2
        supported &= (a.dtype, b.dtype, out_dtype) in GroupedGEMMFP8VariableKCKBackend.SUPPORTED_DTYPES
        supported &= granularity in GroupedGEMMFP8VariableKCKBackend.SUPPORTED_GRANULARITIES
        supported &= trans_a and not trans_b
        return supported

    @staticmethod
    def execute(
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
        granularity: ScalingGranularity,
        num_cu: int | None,
        **kwargs,
    ):
        if trans_c:
            lhs, rhs = b, a
            lhs_scales, rhs_scales = b_scales, a_scales
            trans_lhs, trans_rhs = not trans_b, not trans_a
        else:
            lhs, rhs = a, b
            lhs_scales, rhs_scales = a_scales, b_scales
            trans_lhs, trans_rhs = trans_a, trans_b
        return torch.ops.primus_turbo_cpp_extension.ck_grouped_gemm_fp8_variable_k(
            lhs,
            rhs,
            lhs_scales,
            rhs_scales,
            group_lens,
            group_offs,
            trans_lhs,
            trans_rhs,
            out_dtype,
            granularity.name,
            num_cu,
        )


class GroupedGEMMFP8HipblasltBackend(KernelBackend):
    SUPPORTED_GRANULARITIES = {
        ScalingGranularity.TENSORWISE,
    }

    SUPPORTED_DTYPES = set(_COMMON_SUPPORTED_DTYPES + _HYBRID_SUPPORTED_DTYPES)

    @staticmethod
    def can_handle(
        a: torch.Tensor,
        b: torch.Tensor,
        a_scales: torch.Tensor,
        b_scales: torch.Tensor,
        group_lens: torch.Tensor,
        group_offs: torch.Tensor,
        trans_a: bool,
        trans_b: bool,
        out_dtype: torch.dtype,
        granularity: ScalingGranularity,
        num_cu: int | None,
        **kwargs,
    ) -> bool:
        supported = True
        supported &= a.dim() == 2 and b.dim() == 3
        supported &= (a.dtype, b.dtype, out_dtype) in GroupedGEMMFP8HipblasltBackend.SUPPORTED_DTYPES
        supported &= granularity in GroupedGEMMFP8HipblasltBackend.SUPPORTED_GRANULARITIES
        supported &= not trans_a
        return supported

    @staticmethod
    def execute(
        a: torch.Tensor,
        b: torch.Tensor,
        a_scales: torch.Tensor,
        b_scales: torch.Tensor,
        group_lens: torch.Tensor,
        group_offs: torch.Tensor,
        trans_a: bool,
        trans_b: bool,
        out_dtype: torch.dtype,
        granularity: ScalingGranularity,
        num_cu: int | None,
        **kwargs,
    ):
        return torch.ops.primus_turbo_cpp_extension.hipblaslt_grouped_gemm_fp8(
            a,
            b,
            a_scales,
            b_scales,
            group_lens,
            group_offs,
            trans_a,
            trans_b,
            out_dtype,
            granularity.name,
            HIPBLASLT_WAITS,
        )


class GroupedGEMMFP8VariableKHipblasltBackend(KernelBackend):
    SUPPORTED_GRANULARITIES = {
        ScalingGranularity.TENSORWISE,
    }

    SUPPORTED_DTYPES = set(_COMMON_SUPPORTED_DTYPES + _HYBRID_SUPPORTED_DTYPES)

    @staticmethod
    def can_handle(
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
        granularity: ScalingGranularity,
        num_cu: int | None,
        inplace_add_to_out: bool = False,
        out: torch.Tensor | None = None,
        **kwargs,
    ) -> bool:
        supported = True
        supported &= a.dim() == 2 and b.dim() == 2
        supported &= (a.dtype, b.dtype, out_dtype) in GroupedGEMMFP8VariableKHipblasltBackend.SUPPORTED_DTYPES
        supported &= granularity in GroupedGEMMFP8VariableKHipblasltBackend.SUPPORTED_GRANULARITIES
        supported &= trans_a and not trans_b

        if inplace_add_to_out:
            supported &= out is not None and out.is_contiguous()
            supported &= out is not None and out.dtype in (
                torch.float32,
                torch.bfloat16,
                torch.float16,
            )

        return supported

    @staticmethod
    def execute(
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
        granularity: ScalingGranularity,
        num_cu: int | None,
        inplace_add_to_out: bool = False,
        out: torch.Tensor | None = None,
        **kwargs,
    ):
        if trans_c:
            lhs, rhs = b, a
            lhs_scales, rhs_scales = b_scales, a_scales
            trans_lhs, trans_rhs = not trans_b, not trans_a
        else:
            lhs, rhs = a, b
            lhs_scales, rhs_scales = a_scales, b_scales
            trans_lhs, trans_rhs = trans_a, trans_b
        beta = 1.0 if inplace_add_to_out else 0.0
        out = torch.ops.primus_turbo_cpp_extension.hipblaslt_grouped_gemm_fp8(
            lhs,
            rhs,
            lhs_scales,
            rhs_scales,
            group_lens,
            group_offs,
            trans_lhs,
            trans_rhs,
            out_dtype,
            granularity.name,
            HIPBLASLT_WAITS,
            beta,
            out,
        )
        return False if inplace_add_to_out else out


def _scale_layout(a_scales, b_scales) -> tuple:
    """The scales' ranks, for the tune caches' keys: equal shapes and dtypes come in two MX layouts on gfx1250 (raw
    scales, and the packed rank-4 ones its FlyDSL kernels alone read), and a cached choice runs without
    ``can_handle``."""
    return getattr(a_scales, "ndim", None), getattr(b_scales, "ndim", None)


# The Kernel Cells that run the grouped MXFP8 GEMMs on gfx1250: forward and dgrad, wgrad
_MX1250_NT_CELL = "grouped_gemm/gfx1250/mxfp8_nt_grouped_m_tdm_flydsl"
_MX1250_VARIABLE_K_CELL = "grouped_gemm/gfx1250/mxfp8_variable_k_tdm_flydsl"


def _mx1250_grouped_ok(a, a_scales, b, b_scales, group_offs, out_dtype) -> bool:
    """Whether gfx1250's ``_MX1250_NT_CELL`` takes this fwd / dgrad: ``a [M, K]`` read under
    ``group_offs``, ``b [G, N, K]``, both in gfx1250's MX GEMM layout (N % 32 == 0 for b's packed scales), a bf16
    result written tight."""
    if a.dim() != 2 or b.dim() != 3:
        return False
    ok = mx1250_operands_ok(a, a_scales, b, b_scales, (b.shape[0],)) and b.shape[1] % 32 == 0
    ok = ok and group_offs.dtype == torch.int64
    return ok and mx1250_out_ok((a.shape[0], b.shape[1]), out_dtype, False, None)


def _mx1250_variable_k_ok(
    a, a_scales, b, b_scales, trans_c, group_offs, out_dtype, inplace_add_to_out, out
) -> bool:
    """Whether gfx1250's ``_MX1250_VARIABLE_K_CELL`` takes this wgrad: ``out[g] (+)= lhs[:, T_g] @
    rhs[:, T_g]^T`` of the column copies ``[rows, T]`` (``trans_c`` swaps them) in gfx1250's MX GEMM layout, T_g
    from ``group_offs`` (multiples of 128); a bf16 result, or beta=1 into a bf16 / fp32 ``out``."""
    lhs, lhs_scales, rhs, rhs_scales = (b, b_scales, a, a_scales) if trans_c else (a, a_scales, b, b_scales)
    if lhs.dim() != 2 or rhs.dim() != 2:
        return False
    ok = mx1250_operands_ok(lhs, lhs_scales, rhs, rhs_scales) and group_offs.dtype == torch.int64
    shape = (group_offs.numel() - 1, lhs.shape[0], rhs.shape[0])
    return ok and mx1250_out_ok(shape, out_dtype, inplace_add_to_out, out)


class GroupedGEMMFP8FlyDSLBackend(KernelBackend):
    """The MXFP8 grouped GEMM of the forward and the dgrad (NT, E8M0 scales per 1x32): FlyDSL Kernel Cells on gfx950
    and gfx1250."""

    SUPPORTED_DTYPES = set(_COMMON_SUPPORTED_DTYPES + _HYBRID_SUPPORTED_DTYPES)

    MX950_CELL = "grouped_gemm/gfx950/mxfp8_nt_grouped_m_flydsl"

    @staticmethod
    def kernel_id(**kwargs) -> str | None:
        if is_gfx1250():
            return _MX1250_NT_CELL
        return GroupedGEMMFP8FlyDSLBackend.MX950_CELL if is_gfx950() else None

    @staticmethod
    def can_handle(
        a: torch.Tensor,
        b: torch.Tensor,
        a_scales: torch.Tensor,
        b_scales: torch.Tensor,
        group_lens: torch.Tensor,
        group_offs: torch.Tensor,
        trans_a: bool,
        trans_b: bool,
        out_dtype: torch.dtype,
        granularity: ScalingGranularity,
        num_cu: int | None,
        **kwargs,
    ) -> bool:
        if granularity != ScalingGranularity.MX_BLOCKWISE or trans_a or not trans_b:
            return False
        if is_gfx1250():
            return _mx1250_grouped_ok(a, a_scales, b, b_scales, group_offs, out_dtype)
        supported = is_gfx950() and a.dim() == 2 and b.dim() == 3
        supported &= (a.dtype, b.dtype, out_dtype) in GroupedGEMMFP8FlyDSLBackend.SUPPORTED_DTYPES
        supported &= a.shape[1] % 128 == 0 and a.shape[1] >= 256
        return supported

    @staticmethod
    def execute(
        a: torch.Tensor,
        b: torch.Tensor,
        a_scales: torch.Tensor,
        b_scales: torch.Tensor,
        group_lens: torch.Tensor,
        group_offs: torch.Tensor,
        trans_a: bool,
        trans_b: bool,
        out_dtype: torch.dtype,
        granularity: ScalingGranularity,
        num_cu: int | None,
        **kwargs,
    ):
        # a is read under group_offs, the result written tight under group_offs_out
        offs_out = group_offs if kwargs.get("group_offs_out") is None else kwargs["group_offs_out"]
        out = torch.empty((a.shape[0], b.shape[1]), dtype=out_dtype, device=a.device)
        if is_gfx1250():
            from primus_turbo.kernels.grouped_gemm.gfx1250.mxfp8_nt_grouped_m_tdm_flydsl.src.entry import (
                grouped_gemm_nt_into,
            )

            grouped_gemm_nt_into(a, a_scales, b, b_scales, group_offs, offs_out, out)
            return out
        from primus_turbo.kernels.grouped_gemm.gfx950.mxfp8_nt_grouped_m_flydsl.src.entry import (
            grouped_gemm_nt_into,
        )

        grouped_gemm_nt_into(
            a.contiguous(),
            a_scales.contiguous(),
            b.contiguous(),
            b_scales.contiguous(),
            group_offs.to(torch.int64),
            offs_out.to(torch.int64),
            out,
            num_cu,
            kwargs.get("b_k_blocked", False),
        )
        return out


class GroupedGEMMFP8KernelDispatcher(GroupedDispatcher):
    _backends = {
        BackendType.CK: BackendEntry(GroupedGEMMFP8CKBackend),
        BackendType.HIPBLASLT: BackendEntry(GroupedGEMMFP8HipblasltBackend, autotune=False),
        BackendType.FLYDSL: BackendEntry(GroupedGEMMFP8FlyDSLBackend),
    }
    _cache = TuneCache(1024)

    @classmethod
    def make_key(
        cls,
        a,
        b,
        a_scales,
        b_scales,
        group_lens,
        group_offs,
        trans_a,
        trans_b,
        out_dtype,
        granularity,
        num_cu,
        **kwargs,
    ):
        bs = b.shape[0]
        m = a.shape[1] if trans_a else a.shape[0]
        n = b.shape[-2] if trans_b else b.shape[-1]
        k = a.shape[0] if trans_a else a.shape[1]
        b_k_blocked = kwargs.get("b_k_blocked", False)
        # bs, m, n, k, a.dtype, b.dtype, out_dtype, trans_a, trans_b, trans_c, granularity, b layout, scale layout
        key = (bs, m, n, k, a.dtype, b.dtype, out_dtype, trans_a, trans_b, False, granularity, b_k_blocked)
        return (*key, _scale_layout(a_scales, b_scales))


class GroupedGEMMFP8VariableKFlyDSLBackend(KernelBackend):
    """The MXFP8 grouped GEMM of the wgrad: ``C[g] = lhs[:, cols of g] @ rhs[:, cols of g]^T``, the contraction length
    varying per group. FlyDSL Kernel Cells on gfx950 and gfx1250."""

    SUPPORTED_DTYPES = set(_COMMON_SUPPORTED_DTYPES + _HYBRID_SUPPORTED_DTYPES)

    MX950_CELL = "grouped_gemm/gfx950/mxfp8_nt_variable_k_flydsl"

    @staticmethod
    def kernel_id(**kwargs) -> str | None:
        if is_gfx1250():
            return _MX1250_VARIABLE_K_CELL
        return GroupedGEMMFP8VariableKFlyDSLBackend.MX950_CELL if is_gfx950() else None

    @staticmethod
    def can_handle(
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
        granularity: ScalingGranularity,
        num_cu: int | None,
        inplace_add_to_out: bool = False,
        out: torch.Tensor | None = None,
        **kwargs,
    ) -> bool:
        if granularity != ScalingGranularity.MX_BLOCKWISE or trans_a or trans_b:
            return False
        if is_gfx1250():
            return _mx1250_variable_k_ok(
                a, a_scales, b, b_scales, trans_c, group_offs, out_dtype, inplace_add_to_out, out
            )
        supported = is_gfx950() and a.dim() == 2 and b.dim() == 2
        if inplace_add_to_out:
            supported &= out is not None and out.dtype in (torch.bfloat16, torch.float16, torch.float32)
        supported &= (a.dtype, b.dtype, out_dtype) in GroupedGEMMFP8VariableKFlyDSLBackend.SUPPORTED_DTYPES
        supported &= a.shape[1] % 128 == 0
        return supported

    @staticmethod
    def execute(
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
        granularity: ScalingGranularity,
        num_cu: int | None,
        inplace_add_to_out: bool = False,
        out: torch.Tensor | None = None,
        may_store: bool = False,
        **kwargs,
    ):
        # trans_c swaps which operand is lhs (output transpose)
        lhs, lhs_scales, rhs, rhs_scales = (
            (b, b_scales, a, a_scales) if trans_c else (a, a_scales, b, b_scales)
        )
        if not inplace_add_to_out:
            shape = (group_offs.numel() - 1, lhs.shape[0], rhs.shape[0])
            out = torch.empty(shape, dtype=out_dtype, device=lhs.device)

        if is_gfx1250():
            from primus_turbo.kernels.grouped_gemm.gfx1250.mxfp8_variable_k_tdm_flydsl.src.entry import (
                grouped_gemm_variable_k_into,
            )

            operands = (lhs, lhs_scales, rhs, rhs_scales, group_offs)
            if not inplace_add_to_out:
                grouped_gemm_variable_k_into(*operands, out)
                return out
            # The first fused write of a step stores the whole fp32 ``out`` (an empty expert's slice
            # becomes zero) without reading it back; the later ones accumulate.
            store = may_store and out.dtype == torch.float32
            grouped_gemm_variable_k_into(*operands, out, accumulate=not store)
            return store

        from primus_turbo.kernels.grouped_gemm.gfx950.mxfp8_nt_variable_k_flydsl.src.entry import (
            grouped_gemm_nt_into,
        )

        grouped_gemm_nt_into(
            lhs.contiguous(),
            lhs_scales.contiguous(),
            rhs.contiguous(),
            rhs_scales.contiguous(),
            group_offs.to(torch.int64),
            out,
            accumulate=inplace_add_to_out,
        )
        return False if inplace_add_to_out else out


class GroupedGEMMFP8VariableKKernelDispatcher(GroupedDispatcher):
    _backends = {
        BackendType.CK: BackendEntry(GroupedGEMMFP8VariableKCKBackend),
        BackendType.HIPBLASLT: BackendEntry(GroupedGEMMFP8VariableKHipblasltBackend),
        BackendType.FLYDSL: BackendEntry(GroupedGEMMFP8VariableKFlyDSLBackend),
    }
    _cache = TuneCache(1024)

    @staticmethod
    def _grouped_length(kwargs):
        """The rows of ``a``, or its columns for the column copies of the MX formats."""
        return int(kwargs["a"].size(0 if kwargs["trans_a"] else 1))

    @classmethod
    def make_key(
        cls,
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
        granularity,
        num_cu,
        inplace_add_to_out=False,
        out=None,
        **kwargs,
    ):
        bs = group_lens.shape[0]
        m = a.shape[1] if trans_a else a.shape[0]
        n = b.shape[-2] if trans_b else b.shape[-1]
        k = a.shape[0] if trans_a else a.shape[1]
        if trans_c:
            m, n = n, m
        key = (bs, m, n, k, a.dtype, b.dtype, out_dtype, trans_a, trans_b, trans_c, granularity)
        return (*key, _scale_layout(a_scales, b_scales), written_buffer_key(inplace_add_to_out, out))


# ---- the calls ----


def _pinned() -> BackendChoice | None:
    return GlobalBackendManager.get_grouped_gemm_backend(PrecisionType.FP8)


def adds_mx_into(out: torch.Tensor) -> bool:
    """The dense GEMM's ``adds_mx_into`` (``pytorch/ops/gemm/dispatch.py``) for the grouped GEMM: the same outs, with this operator's
    settings."""
    return mx1250_only_flydsl(_pinned()) and mx1250_out_ok(out.shape, None, True, out)


def grouped_gemm_fp8(
    a: torch.Tensor,
    b: torch.Tensor,
    a_scales: torch.Tensor,
    b_scales: torch.Tensor,
    group_lens: torch.Tensor,
    group_offs: torch.Tensor,
    trans_a: bool,
    trans_b: bool,
    out_dtype: torch.dtype,
    granularity: ScalingGranularity,
    num_cu: int | None = None,
    group_offs_out: torch.Tensor | None = None,
    b_k_blocked: bool = False,
) -> torch.Tensor:
    """``out[rows of g] = a[rows of g] @ op(b[g])``: ``a`` ``[M, K]``, ``b`` ``[G, N, K]`` when ``trans_b``, else
    ``[G, K, N]``; ``out`` ``[M, N]``, zero in the rows past the last group.

    ``group_offs_out``: where each group starts in ``out``, when ``a`` is padded per group and ``out`` is not (MXFP8).
    ``b_k_blocked``: ``b``'s codes are stored in blocks along K, a layout of gfx950's MXFP8 Cell."""
    out = GroupedGEMMFP8KernelDispatcher.dispatch(
        _default(a, granularity),
        _pinned(),
        a=a,
        b=b,
        a_scales=a_scales,
        b_scales=b_scales,
        group_lens=group_lens,
        group_offs=group_offs,
        trans_a=trans_a,
        trans_b=trans_b,
        out_dtype=out_dtype,
        granularity=granularity,
        num_cu=num_cu,
        group_offs_out=group_offs_out,
        b_k_blocked=b_k_blocked,
    )
    # Over-allocated output: zero the unwritten tail past the tight write bound (group_offs_out for MX, group_offs
    # otherwise), so the caller's [:total_m] slice never exposes uninitialized rows.
    return grouped_gemm_output_tail_kernel(out, group_offs_out if group_offs_out is not None else group_offs)


def grouped_gemm_fp8_variable_k(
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
    granularity: ScalingGranularity,
    num_cu: int | None = None,
) -> torch.Tensor:
    """``out[g] = op(a of g) @ op(b of g)``, each transposed when ``trans_c``: ``a`` and ``b`` hold the units each group
    contracts over, as rows (``trans_a``, not ``trans_b``: ``a.T @ b``) or, for MXFP8, as columns (neither:
    ``a @ b.T``)."""
    return GroupedGEMMFP8VariableKKernelDispatcher.dispatch(
        _default(a, granularity),
        _pinned(),
        a=a,
        b=b,
        a_scales=a_scales,
        b_scales=b_scales,
        group_lens=group_lens,
        group_offs=group_offs,
        trans_a=trans_a,
        trans_b=trans_b,
        trans_c=trans_c,
        out_dtype=out_dtype,
        granularity=granularity,
        num_cu=num_cu,
    )


def grouped_gemm_fp8_variable_k_into(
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
    granularity: ScalingGranularity,
    out: torch.Tensor,
    num_cu: int | None = None,
    may_store: bool = False,
) -> bool:
    """:func:`grouped_gemm_fp8_variable_k` added to ``out``, in one kernel.

    ``may_store``: ``out`` holds nothing the caller needs, so a kernel may store the product instead, which saves
    reading ``out``. Returns whether it did: ``True`` says that every element of ``out`` was replaced, ``False``
    that the product was added to what was there. Only gfx1250's MXFP8 Cell stores, and no other backend takes the
    layout of its operands, so every write of one ``out`` runs there."""
    return GroupedGEMMFP8VariableKKernelDispatcher.dispatch(
        _default(a, granularity, accumulate=True),
        _pinned(),
        a=a,
        b=b,
        a_scales=a_scales,
        b_scales=b_scales,
        group_lens=group_lens,
        group_offs=group_offs,
        trans_a=trans_a,
        trans_b=trans_b,
        trans_c=trans_c,
        out_dtype=out_dtype,
        granularity=granularity,
        num_cu=num_cu,
        inplace_add_to_out=True,
        out=out,
        may_store=may_store,
    )
