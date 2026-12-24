###############################################################################
# Copyright (c) 2025, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

import torch

from primus_turbo.pytorch.core import grad_ownership
from primus_turbo.pytorch.core.backend import (
    BackendChoice,
    BackendEntry,
    BackendType,
    GlobalBackendManager,
    KernelBackend,
    PrecisionType,
    TuneCache,
)
from primus_turbo.pytorch.core.low_precision import (
    Float8QuantConfig,
    ScalingGranularity,
    ScalingRecipe,
    float8_e4m3,
    float8_e5m2,
)
from primus_turbo.pytorch.core.utils import (
    build_ck,
    is_gfx942,
    is_gfx950,
    is_gfx1250,
)
from primus_turbo.pytorch.kernels.gemm.gemm_fp8_impl import (
    mx1250_operands_ok,
    mx1250_out_ok,
)
from primus_turbo.pytorch.kernels.grouped_gemm.grouped_gemm_utils import (
    BaseGroupedGEMMKernelDispatcher,
    BaseGroupedGEMMVariableKKernelDispatcher,
)
from primus_turbo.triton.grouped_gemm.grouped_gemm_fp8_kernel import (
    grouped_gemm_fp8_blockwise_triton_kernel,
    grouped_gemm_fp8_blockwise_variable_k_triton_kernel,
    grouped_gemm_fp8_rowwise_triton_kernel,
    grouped_gemm_fp8_rowwise_variable_k_triton_kernel,
    grouped_gemm_fp8_tensorwise_triton_kernel,
    grouped_gemm_fp8_tensorwise_variable_k_triton_kernel,
    grouped_gemm_mxfp8_triton_kernel,
    grouped_gemm_mxfp8_variable_k_triton_kernel,
)
from primus_turbo.triton.grouped_gemm.grouped_gemm_helper import (
    grouped_gemm_output_tail_kernel,
)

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
    # BLOCKWISE intentionally excluded: the Triton path (with pshuffled scales +
    # HIP fused quant) is the production blockwise backend; CK adds no value here.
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
        # Writes the full operand pitch, so it can't shrink to a tight output; decline only when asked.
        n_real = kwargs.get("n_real", None)
        if n_real is not None:
            n_operand = b.shape[-2] if trans_b else b.shape[-1]
            supported &= n_real == n_operand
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
    # BLOCKWISE intentionally excluded: variable-K BLOCKWISE wgrad runs on Triton.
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
        mr = kwargs.get("m_real", None)
        nr = kwargs.get("n_real", None)
        if mr is not None or nr is not None:
            m = a.shape[1] if trans_a else a.shape[0]
            n = b.shape[-2] if trans_b else b.shape[-1]
            if trans_c:
                m, n = n, m
            supported &= (mr is None or mr == m) and (nr is None or nr == n)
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
        n_real = kwargs.get("n_real", None)
        if n_real is not None:
            n_operand = b.shape[-2] if trans_b else b.shape[-1]
            supported &= n_real == n_operand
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
        maybe_pre_sync: bool = False,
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
            maybe_pre_sync,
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
        mr = kwargs.get("m_real", None)
        nr = kwargs.get("n_real", None)
        if mr is not None or nr is not None:
            m = a.shape[1] if trans_a else a.shape[0]
            n = b.shape[-2] if trans_b else b.shape[-1]
            if trans_c:
                m, n = n, m
            supported &= (mr is None or mr == m) and (nr is None or nr == n)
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
        maybe_pre_sync: bool = False,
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
        return torch.ops.primus_turbo_cpp_extension.hipblaslt_grouped_gemm_fp8(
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
            maybe_pre_sync,
            beta,
            out,
        )


class GroupedGEMMFP8TritonBackend(KernelBackend):
    """Triton persistent-kernel backend for FP8 grouped GEMM (CPU-sync-free).

    Supports:
      - TENSORWISE: per-tensor scaling, including HYBRID format
      - ROWWISE: per-row/per-col vector scaling
      - BLOCKWISE: block-wise scaling (2D B_scales per group)
    """

    SUPPORTED_GRANULARITIES = {
        ScalingGranularity.TENSORWISE,
        ScalingGranularity.ROWWISE,
        ScalingGranularity.BLOCKWISE,
        ScalingGranularity.MX_BLOCKWISE,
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
        supported &= granularity in GroupedGEMMFP8TritonBackend.SUPPORTED_GRANULARITIES
        supported &= not trans_a
        if granularity != ScalingGranularity.MX_BLOCKWISE:
            supported &= (a.dtype, b.dtype, out_dtype) in GroupedGEMMFP8TritonBackend.SUPPORTED_DTYPES
        else:
            # MXFP8: both operands must be fp8 (e4m3/e5m2) — the kernel infers the
            # format from a.dtype — and the layout is NT only (trans_b=True).
            supported &= not is_gfx942()
            # gfx1250's MX GEMM layout (packed scales, rank 4) is read by its FlyDSL kernels only
            supported &= not (a_scales.dim() == 4 and is_gfx1250())
            supported &= a.dtype in (float8_e4m3, float8_e5m2)
            supported &= b.dtype in (float8_e4m3, float8_e5m2)
            supported &= out_dtype in (torch.float16, torch.bfloat16)
            supported &= trans_b
            # Only the FlyDSL kernel reads a K-blocked B.
            supported &= not kwargs.get("b_k_blocked", False)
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
        if granularity == ScalingGranularity.MX_BLOCKWISE:
            # b is (G, N, K) NT.  group_offs = padded read offsets; group_offs_out
            # = real write offsets (output over-allocated to padded rows, sliced
            # by the caller).
            N = b.shape[-2]
            K = b.shape[-1]
            group_offs_out = kwargs.get("group_offs_out", None)
            return grouped_gemm_mxfp8_triton_kernel(
                a,
                a_scales,
                b,
                b_scales,
                group_offs,
                N,
                K,
                group_offs_out=group_offs_out,
                out_dtype=out_dtype,
                num_cu=num_cu,
            )
        if granularity == ScalingGranularity.BLOCKWISE:
            return grouped_gemm_fp8_blockwise_triton_kernel(
                a,
                b,
                a_scales,
                b_scales,
                group_offs,
                trans_b=trans_b,
                out_dtype=out_dtype,
            )
        elif granularity == ScalingGranularity.ROWWISE:
            return grouped_gemm_fp8_rowwise_triton_kernel(
                a,
                b,
                a_scales,
                b_scales,
                group_offs,
                trans_b=trans_b,
                out_dtype=out_dtype,
            )
        return grouped_gemm_fp8_tensorwise_triton_kernel(
            a,
            b,
            a_scales,
            b_scales,
            group_offs,
            trans_b=trans_b,
            out_dtype=out_dtype,
            n_real=kwargs.get("n_real", None),
        )


def _scale_layout(a_scales, b_scales) -> tuple:
    """The scales' ranks, for the tune caches' keys: equal shapes and dtypes come in two MX layouts on gfx1250 (raw
    scales, and the packed rank-4 ones its FlyDSL kernels alone read), and a cached choice runs without
    ``can_handle``."""
    return getattr(a_scales, "ndim", None), getattr(b_scales, "ndim", None)


# The Kernel Cells that run the grouped MXFP8 GEMMs on gfx1250: forward and dgrad, wgrad
_MX1250_NT_CELL = "grouped_gemm/gfx1250/mxfp8_nt_grouped_m_tdm_flydsl"
_MX1250_VARIABLE_K_CELL = "grouped_gemm/gfx1250/mxfp8_variable_k_tdm_flydsl"


def _mx1250_grouped_ok(a, a_scales, b, b_scales, group_offs, out_dtype, kwargs) -> bool:
    """Whether gfx1250's ``_MX1250_NT_CELL`` takes this fwd / dgrad: ``a [M, K]`` read under
    ``group_offs``, ``b [G, N, K]``, both in gfx1250's MX GEMM layout (N % 32 == 0 for b's packed scales), a bf16
    result written tight."""
    if a.dim() != 2 or b.dim() != 3:
        return False
    ok = mx1250_operands_ok(a, a_scales, b, b_scales, (b.shape[0],)) and b.shape[1] % 32 == 0
    ok = ok and group_offs.dtype == torch.int64 and kwargs.get("n_real") is None
    return ok and mx1250_out_ok((a.shape[0], b.shape[1]), out_dtype, False, None)


def _mx1250_variable_k_ok(
    a, a_scales, b, b_scales, trans_c, group_offs, out_dtype, inplace_add_to_out, out, kwargs
) -> bool:
    """Whether gfx1250's ``_MX1250_VARIABLE_K_CELL`` takes this wgrad: ``out[g] (+)= lhs[:, T_g] @
    rhs[:, T_g]^T`` of the column copies ``[rows, T]`` (``trans_c`` swaps them) in gfx1250's MX GEMM layout, T_g
    from ``group_offs`` (multiples of 128); a bf16 result, or beta=1 into a bf16 / fp32 ``out``."""
    lhs, lhs_scales, rhs, rhs_scales = (b, b_scales, a, a_scales) if trans_c else (a, a_scales, b, b_scales)
    if lhs.dim() != 2 or rhs.dim() != 2:
        return False
    ok = mx1250_operands_ok(lhs, lhs_scales, rhs, rhs_scales) and group_offs.dtype == torch.int64
    ok = ok and kwargs.get("m_real") is None and kwargs.get("n_real") is None
    shape = (group_offs.numel() - 1, lhs.shape[0], rhs.shape[0])
    return ok and mx1250_out_ok(shape, out_dtype, inplace_add_to_out, out)


class GroupedGEMMFP8FlyDSLBackend(KernelBackend):
    """FlyDSL fp8 grouped GEMM backend (gfx950); on gfx1250, MX_BLOCKWISE only.

    M-grouped operator. Granularities:
      - TENSORWISE: forward (trans_b=True, NT) + dgrad (trans_b=False, NN).
      - MX_BLOCKWISE: NT only (trans_b=True), per-1x32 raw E8M0 scales.
    Uses the FlyDSL mfma[_scale]_f32_16x16x128_f8f6f4 kernel (gfx950-only).
    """

    SUPPORTED_GRANULARITIES = {ScalingGranularity.TENSORWISE, ScalingGranularity.MX_BLOCKWISE}
    SUPPORTED_DTYPES = set(_COMMON_SUPPORTED_DTYPES + _HYBRID_SUPPORTED_DTYPES)

    MX950_CELL = "grouped_gemm/gfx950/mxfp8_nt_grouped_m_flydsl"

    @staticmethod
    def kernel_id(granularity: ScalingGranularity, **kwargs) -> str | None:
        """The Kernel Cell of the MXFP8 GEMM; the other formats are not Cells."""
        if granularity != ScalingGranularity.MX_BLOCKWISE:
            return None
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
        if granularity == ScalingGranularity.MX_BLOCKWISE and is_gfx1250():
            nt = not trans_a and trans_b
            return nt and _mx1250_grouped_ok(a, a_scales, b, b_scales, group_offs, out_dtype, kwargs)
        supported = True
        supported &= a.dim() == 2 and b.dim() == 3
        supported &= (a.dtype, b.dtype, out_dtype) in GroupedGEMMFP8FlyDSLBackend.SUPPORTED_DTYPES
        supported &= granularity in GroupedGEMMFP8FlyDSLBackend.SUPPORTED_GRANULARITIES
        supported &= not trans_a
        # gfx950 (CDNA4) only: kernel uses mfma[_scale]_f32_16x16x128_f8f6f4.
        supported &= is_gfx950()

        if granularity == ScalingGranularity.MX_BLOCKWISE:
            # NT only; per-1x32 raw E8M0 scales; K % 128 == 0 and K >= 256.
            supported &= trans_b
            supported &= a.shape[1] % 128 == 0 and a.shape[1] >= 256
            return supported

        # TENSORWISE: per-tensor scalar scales; contraction K >= 129.
        supported &= a_scales.numel() == 1 and b_scales.numel() == 1
        supported &= a.shape[1] >= 129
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
        from primus_turbo.flydsl.grouped_gemm.grouped_gemm_fp8_kernel import (
            grouped_gemm_fp8_tensorwise_flydsl_kernel,
        )

        if granularity == ScalingGranularity.MX_BLOCKWISE and is_gfx1250():
            from primus_turbo.kernels.grouped_gemm.gfx1250.mxfp8_nt_grouped_m_tdm_flydsl.src.entry import (
                grouped_gemm_nt_into,
            )

            # a is read under group_offs, the result written tight under group_offs_out
            offs_out = group_offs if kwargs.get("group_offs_out") is None else kwargs["group_offs_out"]
            out = torch.empty((a.shape[0], b.shape[1]), dtype=out_dtype, device=a.device)
            grouped_gemm_nt_into(a, a_scales, b, b_scales, group_offs, offs_out, out)
            return out
        if granularity == ScalingGranularity.MX_BLOCKWISE:
            from primus_turbo.flydsl.grouped_gemm.grouped_gemm_mxfp8_kernel import (
                grouped_gemm_mxfp8_flydsl_kernel,
            )

            N = b.shape[-2]
            K = b.shape[-1]
            group_offs_out = kwargs.get("group_offs_out", None)
            return grouped_gemm_mxfp8_flydsl_kernel(
                a,
                a_scales,
                b,
                b_scales,
                group_offs,
                N,
                K,
                group_offs_out,
                out_dtype=out_dtype,
                num_cu=num_cu,
                b_k_blocked=kwargs.get("b_k_blocked", False),
            )

        return grouped_gemm_fp8_tensorwise_flydsl_kernel(
            a,
            b,
            a_scales,
            b_scales,
            group_offs,
            trans_b=trans_b,
            out_dtype=out_dtype,
            num_cu=num_cu,
            n_real=kwargs.get("n_real", None),
        )


class GroupedGEMMFP8KernelDispatcher(BaseGroupedGEMMKernelDispatcher):
    _backends = {
        BackendType.CK: BackendEntry(GroupedGEMMFP8CKBackend),
        BackendType.HIPBLASLT: BackendEntry(GroupedGEMMFP8HipblasltBackend, autotune=False),
        BackendType.TRITON: BackendEntry(GroupedGEMMFP8TritonBackend),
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


class GroupedGEMMFP8VariableKTritonBackend(KernelBackend):
    """Triton persistent-kernel backend for FP8 variable-K grouped GEMM (backward).

    Supports:
      - TENSORWISE: per-tensor scaling, including HYBRID format
      - ROWWISE: per-row/per-col vector scaling
      - BLOCKWISE: 1D+1D block-wise scaling (TN/CRR layout)
    """

    SUPPORTED_GRANULARITIES = {
        ScalingGranularity.TENSORWISE,
        ScalingGranularity.ROWWISE,
        ScalingGranularity.BLOCKWISE,
        ScalingGranularity.MX_BLOCKWISE,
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
        supported &= a.dim() == 2 and b.dim() == 2
        supported &= granularity in GroupedGEMMFP8VariableKTritonBackend.SUPPORTED_GRANULARITIES
        if inplace_add_to_out:
            supported &= granularity in (
                ScalingGranularity.TENSORWISE,
                ScalingGranularity.MX_BLOCKWISE,
            )
        if granularity != ScalingGranularity.MX_BLOCKWISE:
            supported &= (
                a.dtype,
                b.dtype,
                out_dtype,
            ) in GroupedGEMMFP8VariableKTritonBackend.SUPPORTED_DTYPES
            supported &= trans_a and not trans_b
        else:
            # MXFP8 variable-K wgrad: both operands fp8 (e4m3/e5m2), and the kernel
            # expects the non-transposed (OUT_M, M_total) / (OUT_N, M_total) layout.
            supported &= not is_gfx942()
            supported &= not (a_scales.dim() == 4 and is_gfx1250())  # gfx1250's MX GEMM layout, as above
            supported &= a.dtype in (float8_e4m3, float8_e5m2)
            supported &= b.dtype in (float8_e4m3, float8_e5m2)
            supported &= out_dtype in (torch.float16, torch.bfloat16)
            supported &= not trans_a and not trans_b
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
        else:
            lhs, rhs = a, b
            lhs_scales, rhs_scales = a_scales, b_scales

        beta = 1.0 if inplace_add_to_out else 0.0

        if granularity == ScalingGranularity.MX_BLOCKWISE:
            # wgrad: C[g](OUT_M,OUT_N) = lhs[:,g](OUT_M,M_g) @ rhs[:,g](OUT_N,M_g)^T
            # lhs = grad_out_col (OUT_M=N, M_total), rhs = a_col (OUT_N=K, M_total).
            # group_offs = padded per-group offsets along M.
            OUT_M = lhs.shape[0]
            OUT_N = rhs.shape[0]
            G = group_lens.shape[0]
            return grouped_gemm_mxfp8_variable_k_triton_kernel(
                lhs,
                lhs_scales,
                rhs,
                rhs_scales,
                group_offs,
                OUT_M,
                OUT_N,
                G,
                out_dtype=out_dtype,
                num_cu=num_cu,
                out=out,
                beta=beta,
            )
        if granularity == ScalingGranularity.BLOCKWISE:
            return grouped_gemm_fp8_blockwise_variable_k_triton_kernel(
                lhs,
                rhs,
                lhs_scales,
                rhs_scales,
                group_offs,
                out_dtype=out_dtype,
                out=out,
                beta=beta,
            )
        elif granularity == ScalingGranularity.ROWWISE:
            return grouped_gemm_fp8_rowwise_variable_k_triton_kernel(
                lhs,
                rhs,
                lhs_scales,
                rhs_scales,
                group_offs,
                out_dtype=out_dtype,
                out=out,
                beta=beta,
            )
        return grouped_gemm_fp8_tensorwise_variable_k_triton_kernel(
            lhs,
            rhs,
            lhs_scales,
            rhs_scales,
            group_offs,
            out_dtype=out_dtype,
            out=out,
            beta=beta,
            m_real=kwargs.get("m_real", None),
            n_real=kwargs.get("n_real", None),
        )


class GroupedGEMMFP8VariableKFlyDSLBackend(KernelBackend):
    """FlyDSL fp8 variable-K grouped GEMM backend (gfx950); on gfx1250, MX_BLOCKWISE only.

    wgrad: C[g] = lhs[offs[g]:offs[g+1]]^T @ rhs[offs[g]:offs[g+1]], contraction
    = m_g (variable per group) via a runtime scf.for K-loop. Supports TENSORWISE
    (trans_a=True, TN) and MX_BLOCKWISE (non-transposed operands, TN) via the
    FlyDSL mfma[_scale]_f32_16x16x128_f8f6f4 TN kernel (gfx950-only).
    """

    SUPPORTED_GRANULARITIES = {ScalingGranularity.TENSORWISE, ScalingGranularity.MX_BLOCKWISE}
    SUPPORTED_DTYPES = set(_COMMON_SUPPORTED_DTYPES + _HYBRID_SUPPORTED_DTYPES)

    MX950_CELL = "grouped_gemm/gfx950/mxfp8_nt_variable_k_flydsl"

    @staticmethod
    def kernel_id(granularity: ScalingGranularity, **kwargs) -> str | None:
        """The Kernel Cell of the MXFP8 GEMM; the other formats are not Cells."""
        if granularity != ScalingGranularity.MX_BLOCKWISE:
            return None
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
        if granularity == ScalingGranularity.MX_BLOCKWISE and is_gfx1250():
            return not (trans_a or trans_b) and _mx1250_variable_k_ok(
                a, a_scales, b, b_scales, trans_c, group_offs, out_dtype, inplace_add_to_out, out, kwargs
            )
        supported = True
        if inplace_add_to_out:
            supported &= out is not None and out.dtype in (torch.bfloat16, torch.float16, torch.float32)
        supported &= a.dim() == 2 and b.dim() == 2
        supported &= (a.dtype, b.dtype, out_dtype) in GroupedGEMMFP8VariableKFlyDSLBackend.SUPPORTED_DTYPES
        supported &= granularity in GroupedGEMMFP8VariableKFlyDSLBackend.SUPPORTED_GRANULARITIES
        # gfx950 (CDNA4) only: kernel uses mfma[_scale]_f32_16x16x128_f8f6f4.
        supported &= is_gfx950()

        if granularity == ScalingGranularity.MX_BLOCKWISE:
            # MXFP8 wgrad: non-transposed operands (TN), contraction M_total % 128 == 0.
            supported &= (not trans_a) and (not trans_b)
            supported &= a.shape[1] % 128 == 0
            return supported

        # TENSORWISE: variable-K contraction along shared rows; per-tensor scalars.
        supported &= trans_a and not trans_b
        supported &= a_scales.numel() == 1 and b_scales.numel() == 1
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
        from primus_turbo.flydsl.grouped_gemm.grouped_gemm_fp8_kernel import (
            grouped_gemm_fp8_variable_k_tensorwise_flydsl_kernel,
        )

        # trans_c swaps which operand is lhs (output transpose): out[g] = lhs[g]^T @ rhs[g].
        if trans_c:
            lhs, rhs = b, a
            lhs_scales, rhs_scales = b_scales, a_scales
        else:
            lhs, rhs = a, b
            lhs_scales, rhs_scales = a_scales, b_scales

        if granularity == ScalingGranularity.MX_BLOCKWISE and is_gfx1250():
            from primus_turbo.kernels.grouped_gemm.gfx1250.mxfp8_variable_k_tdm_flydsl.src.entry import (
                grouped_gemm_variable_k_into,
            )

            operands = (lhs, lhs_scales, rhs, rhs_scales, group_offs)
            if not inplace_add_to_out:
                shape = (group_offs.numel() - 1, lhs.shape[0], rhs.shape[0])
                out = torch.empty(shape, dtype=out_dtype, device=lhs.device)
                grouped_gemm_variable_k_into(*operands, out)
                return out
            # The first fused write of a step stores the whole fp32 ``out`` (an empty expert's slice
            # becomes zero) without reading it back; the later ones accumulate.
            overwrite = grad_ownership.first_write_stores(out, kwargs.get("allow_overwrite", False))
            grouped_gemm_variable_k_into(*operands, out, accumulate=not overwrite)
            if overwrite:
                # Recorded at the producer, after the launch: the consumer skips clearing only
                # the slices that were really replaced.
                grad_ownership.record_overwrite(out, first_write=True)
            return out

        beta = 1.0 if inplace_add_to_out else 0.0
        accum_out = out if inplace_add_to_out else None

        # m_real/n_real shrink the C extents from the padded operand pitch to the tight output.
        m_real = kwargs.get("m_real", None)
        n_real = kwargs.get("n_real", None)
        c_tight = m_real is not None or n_real is not None
        store_dtype = accum_out.dtype if accum_out is not None else out_dtype

        if granularity == ScalingGranularity.MX_BLOCKWISE:
            from primus_turbo.flydsl.grouped_gemm.grouped_gemm_mxfp8_kernel import (
                grouped_gemm_mxfp8_variable_k_flydsl_kernel,
            )

            OUT_M = lhs.shape[0]
            OUT_N = rhs.shape[0]
            G = group_lens.shape[0]
            return grouped_gemm_mxfp8_variable_k_flydsl_kernel(
                lhs,
                lhs_scales,
                rhs,
                rhs_scales,
                group_offs,
                OUT_M,
                OUT_N,
                G,
                out_dtype=store_dtype,
                num_cu=num_cu,
                beta=beta,
                out=accum_out,
            )

        return grouped_gemm_fp8_variable_k_tensorwise_flydsl_kernel(
            lhs,
            rhs,
            lhs_scales,
            rhs_scales,
            group_offs,
            out_dtype=store_dtype,
            num_cu=num_cu,
            beta=beta,
            out=accum_out,
            m_real=m_real,
            n_real=n_real,
            c_tight=c_tight,
        )


class GroupedGEMMFP8VariableKKernelDispatcher(BaseGroupedGEMMVariableKKernelDispatcher):
    _backends = {
        BackendType.CK: BackendEntry(GroupedGEMMFP8VariableKCKBackend),
        BackendType.HIPBLASLT: BackendEntry(GroupedGEMMFP8VariableKHipblasltBackend),
        BackendType.TRITON: BackendEntry(GroupedGEMMFP8VariableKTritonBackend),
        BackendType.FLYDSL: BackendEntry(GroupedGEMMFP8VariableKFlyDSLBackend),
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
        trans_c,
        out_dtype,
        granularity,
        num_cu,
        **kwargs,
    ):
        bs = group_lens.shape[0]
        m = a.shape[1] if trans_a else a.shape[0]
        n = b.shape[-2] if trans_b else b.shape[-1]
        k = a.shape[0] if trans_a else a.shape[1]
        if trans_c:
            m, n = n, m
        key = (bs, m, n, k, a.dtype, b.dtype, out_dtype, trans_a, trans_b, trans_c, granularity)
        return (*key, _scale_layout(a_scales, b_scales))


_torch_custom_op_wrapper = torch.library.custom_op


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
    default_backend: int,
    maybe_pre_sync: bool = False,
    group_offs_out: torch.Tensor | None = None,
    n_real: int | None = None,
    b_k_blocked: bool = False,
) -> torch.Tensor:
    default_backend_choice = BackendChoice(backend=BackendType(default_backend))
    user_backend_choice = GlobalBackendManager.get_grouped_gemm_backend(PrecisionType.FP8)
    granularity_enum = ScalingGranularity(granularity)

    kwargs = dict(
        a=a,
        b=b,
        a_scales=a_scales,
        b_scales=b_scales,
        group_lens=group_lens,
        group_offs=group_offs,
        trans_a=trans_a,
        trans_b=trans_b,
        out_dtype=out_dtype,
        granularity=granularity_enum,
        num_cu=num_cu,
        maybe_pre_sync=maybe_pre_sync,
        group_offs_out=group_offs_out,
        n_real=n_real,
        b_k_blocked=b_k_blocked,
    )

    out = GroupedGEMMFP8KernelDispatcher.dispatch(default_backend_choice, user_backend_choice, **kwargs)
    # Over-allocated output: zero the unwritten tail past the tight write bound
    # (group_offs_out for MX; group_offs otherwise) so the caller's [:total_m]
    # slice never exposes uninitialized rows.
    out = grouped_gemm_output_tail_kernel(out, group_offs_out if group_offs_out is not None else group_offs)
    return out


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
    default_backend: int,
    maybe_pre_sync: bool = False,
    m_real: int | None = None,
    n_real: int | None = None,
) -> torch.Tensor:
    default_backend_choice = BackendChoice(backend=BackendType(default_backend))
    user_backend_choice = GlobalBackendManager.get_grouped_gemm_backend(PrecisionType.FP8)
    granularity_enum = ScalingGranularity(granularity)

    kwargs = dict(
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
        granularity=granularity_enum,
        num_cu=num_cu,
        maybe_pre_sync=maybe_pre_sync,
        m_real=m_real,
        n_real=n_real,
    )

    return GroupedGEMMFP8VariableKKernelDispatcher.dispatch(
        default_backend_choice, user_backend_choice, **kwargs
    )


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
    default_backend: int,
    out: torch.Tensor,
    maybe_pre_sync: bool = False,
    m_real: int | None = None,
    n_real: int | None = None,
    allow_overwrite: bool = False,
) -> None:
    """Variable-K grouped FP8 GEMM that accumulates into ``out`` instead of returning.

    Computes ``out += A^T @ B`` per group, folding the accumulation into the GEMM
    epilogue (beta=1).

    When the expert-wgrad caller opts in (``allow_overwrite``) and
    ``PRIMUS_TURBO_WGRAD_ACCUM_OVERWRITE_OUT=1``, gfx1250's MXFP8 kernel replaces an fp32
    ``out`` (beta=0) on the first write of a step and accumulates on the later ones; that
    write is recorded for Primus's selective gradient-buffer clear (``core.grad_ownership``).
    The other backends keep beta=1, and none of them takes the operand layout of that kernel.
    """
    default_backend_choice = BackendChoice(backend=BackendType(default_backend))
    user_backend_choice = GlobalBackendManager.get_grouped_gemm_backend(PrecisionType.FP8)
    granularity_enum = ScalingGranularity(granularity)

    kwargs = dict(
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
        granularity=granularity_enum,
        num_cu=num_cu,
        maybe_pre_sync=maybe_pre_sync,
        inplace_add_to_out=True,
        out=out,
        m_real=m_real,
        n_real=n_real,
        allow_overwrite=allow_overwrite,
    )

    disp = GroupedGEMMFP8VariableKKernelDispatcher
    if (
        GlobalBackendManager.auto_tune_enabled()
        and not disp._is_graph_capturing()
        # The scratch is main_grad-sized: zeroing it on every call costs as much as a
        # quarter of the wgrad, so build it only when the backend is not picked yet.
        and disp._cache.get(disp.make_key(**kwargs)) is None
    ):
        # The tuner's launches go to a scratch: they accumulate, and never count as a write of ``out``.
        disp.tune(**{**kwargs, "out": torch.zeros_like(out), "allow_overwrite": False})

    GroupedGEMMFP8VariableKKernelDispatcher.dispatch(default_backend_choice, user_backend_choice, **kwargs)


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
    default_backend: int,
    out: torch.Tensor,
    maybe_pre_sync: bool = False,
    m_real: int | None = None,
    n_real: int | None = None,
    allow_overwrite: bool = False,
) -> None:
    assert a.dim() == 2, f"a must be 2D, got {a.shape}"
    assert b.dim() == 2, f"b must be 2D, got {b.shape}"
    assert out.dim() == 3, f"out must be 3D, got {out.shape}"
    return None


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
    default_backend: int,
    maybe_pre_sync: bool = False,
    group_offs_out: torch.Tensor | None = None,
    n_real: int | None = None,
    b_k_blocked: bool = False,
) -> torch.Tensor:
    assert a.dim() == 2, f"a must be 2D, got {a.shape}"
    assert b.dim() == 3, f"b must be 3D, got {b.shape}"
    assert a.dtype in [float8_e4m3, float8_e5m2], f"a must be fp8, got {a.dtype}"
    assert b.dtype in [float8_e4m3, float8_e5m2], f"b must be fp8, got {b.dtype}"
    assert out_dtype in [
        torch.float16,
        torch.bfloat16,
    ], f"out_dtype must be float16 or bfloat16, got {out_dtype}"
    assert trans_a == False, "Only trans_a=False is supported."

    m = a.shape[1] if trans_a else a.shape[0]
    n = n_real if n_real is not None else (b.shape[-2] if trans_b else b.shape[-1])
    return torch.empty((m, n), device=a.device, dtype=out_dtype)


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
    default_backend: int,
    maybe_pre_sync: bool = False,
    m_real: int | None = None,
    n_real: int | None = None,
) -> torch.Tensor:
    assert a.dim() == 2, f"a must be 2D, got {a.shape}"
    assert b.dim() == 2, f"b must be 2D, got {b.shape}"
    assert a.dtype in [float8_e4m3, float8_e5m2], f"a must be fp8, got {a.dtype}"
    assert b.dtype in [float8_e4m3, float8_e5m2], f"b must be fp8, got {b.dtype}"
    assert out_dtype in [
        torch.float16,
        torch.bfloat16,
    ], f"out_dtype must be float16 or bfloat16, got {out_dtype}"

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
    if m_real is not None:
        m = m_real
    if n_real is not None:
        n = n_real
    return torch.empty((bs, m, n), device=a.device, dtype=out_dtype)


def _check_glu_dispatch(config: Float8QuantConfig, trans_a: bool) -> None:
    """The fused GLU epilogue has one scaling mode and one A layout.

    The whole config is held against ``tensorwise_scaling``, not just its granularity:
    the epilogue rescales off one fp32 scalar per operand, so an E8M0 scale or a
    non-dynamic strategy would be a different kernel even at the same granularity.
    """
    assert config.tensorwise_scaling(), f"Fused GLU grouped GEMM is tensorwise-only, got {config}"
    assert not trans_a, "Fused GLU grouped GEMM does not support trans_a"


def _check_out_recipes(row: ScalingRecipe, col: ScalingRecipe) -> None:
    """Hold the caller's recipes against what the fused quantisation can express.

    Every ``ScalingRecipe`` field -- 2-D blocks, stochastic rounding, the RHT, the
    shuffled layouts -- describes a block-scaled quantiser. A tensorwise scale is one
    scalar over the whole tensor, so none of them have anywhere to apply and the recipes
    are a contract check until this path grows a block-scaled granularity.

    They are taken per operand, and both must be the default, because that is the shape
    MXFP8 needs: a block-scaled epilogue emits the row-wise operand the next GEMM
    contracts and a col-wise one for the wgrad, each quantised on its own terms -- as
    the MXFP4 twin already does. Tensorwise emits one operand against one scalar, so
    the col recipe has nothing to describe yet and only the signature is in place.
    """
    for name, recipe in (("row", row), ("col", col)):
        assert recipe == ScalingRecipe(), (
            f"the fused tensorwise quantisation takes no recipe, got {name}={recipe}"
        )


_MX_COL_ALIGN = 128  # the col-wise operand's per-group M alignment, as the quantiser pads it
_MX_ROW_ALIGN = 128  # and the row-wise operand's N alignment
