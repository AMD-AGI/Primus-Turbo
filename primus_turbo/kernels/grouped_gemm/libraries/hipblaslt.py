###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""hipBLASLt's grouped GEMMs as the grouped GEMM runs them: bf16 / fp16 grouped-M and variable-K, and FP8 scaled per
tensor or per row. A backend's admission reads the request metadata of its contract where the contract has words
(``kernels/grouped_gemm/contracts``), and the forms it runs are its ``TAKES``. Where hipBLASLt computes a contract
right is :data:`~primus_turbo.kernels.grouped_gemm.libraries.COMPUTES`."""

import torch

from primus_turbo.common.low_precision import ScalingGranularity
from primus_turbo.kernels._library import KernelBackend
from primus_turbo.kernels._request import meta_contiguous
from primus_turbo.kernels.grouped_gemm.contracts._grouped import grouped_m_meta, variable_k_meta
from primus_turbo.kernels.grouped_gemm.libraries import BF16_DTYPES, FP8_DTYPES, library_runs, runs

__all__ = [
    "HIPBLASLT_WAITS",
    "GroupedGEMMFP8HipblasltBackend",
    "GroupedGEMMFP8VariableKHipblasltBackend",
    "GroupedGEMMHipblasltBackend",
    "GroupedGEMMVariableKHipblasltBackend",
]

_NON_WS_SUPPORTED_SCHEDULES: tuple[str, ...] = ("static",)


# hipBLASLt's grouped launch reads ``group_lens`` on the host, to cut the operands into one GEMM per group: it waits
# for the stream first (``pre_sync``), or it could read lengths that a queued kernel has yet to write.
HIPBLASLT_WAITS = True


class GroupedGEMMHipblasltBackend(KernelBackend):
    # a limit on the CUs is not kept: hipBLASLt runs on all of them
    TAKES = {"grouped_gemm": {"cap_cu": [False, True]}}

    @staticmethod
    def kernel_id(**kwargs) -> str:
        return "legacy/hipblaslt"

    @staticmethod
    def can_handle(
        a,
        b,
        group_lens,
        group_offs,
        trans_a,
        trans_b,
        num_cu,
        schedule="static",
        _meta=None,
        **kwargs,
    ) -> bool:
        if _meta is None:
            _meta = grouped_m_meta(a, b, group_lens, group_offs, trans_a, trans_b, num_cu, schedule)
        _, a, b, _, trans_a, _, _, schedule = _meta
        supported = schedule in _NON_WS_SUPPORTED_SCHEDULES
        supported &= runs(a[2], "hipblaslt", "grouped_gemm")
        supported &= len(a[0]) == 2 and len(b[0]) == 3
        supported &= a[1] in BF16_DTYPES and b[1] in BF16_DTYPES
        supported &= not trans_a
        return supported

    @staticmethod
    def execute(
        a: torch.Tensor,
        b: torch.Tensor,
        group_lens: torch.Tensor,
        group_offs: torch.Tensor,
        trans_a: bool,
        trans_b: bool,
        num_cu: int | None,
        schedule: str = "static",
        **kwargs,
    ) -> torch.Tensor:
        return torch.ops.primus_turbo_cpp_extension.hipblaslt_grouped_gemm(
            a, b, group_lens, group_offs, trans_a, trans_b, HIPBLASLT_WAITS
        )


class GroupedGEMMVariableKHipblasltBackend(KernelBackend):
    # a limit on the CUs is not kept: hipBLASLt runs on all of them
    TAKES = {
        "grouped_gemm_variable_k": {
            "write": ["overwrite", "add"],
            "out": ["same", "fp32"],
            "trans_c": [False, True],
            "cap_cu": [False, True],
        }
    }

    @staticmethod
    def kernel_id(**kwargs) -> str:
        return "legacy/hipblaslt"

    @staticmethod
    def can_handle(
        a,
        b,
        group_lens,
        group_offs,
        trans_a,
        trans_b,
        trans_c,
        num_cu,
        schedule="static",
        inplace_add_to_out=False,
        out=None,
        _meta=None,
        **kwargs,
    ) -> bool:
        if _meta is None:
            _meta = variable_k_meta(
                a, b, group_lens, trans_a, trans_b, trans_c, num_cu, schedule, inplace_add_to_out, out
            )
        _, a, b, _, trans_a, trans_b, _, _, schedule, add, out, _ = _meta
        supported = schedule in _NON_WS_SUPPORTED_SCHEDULES
        supported &= runs(a[2], "hipblaslt", "grouped_gemm_variable_k")
        supported &= len(a[0]) == 2 and len(b[0]) == 2
        supported &= a[1] in BF16_DTYPES and b[1] in BF16_DTYPES
        supported &= trans_a and not trans_b
        if add:
            supported &= out is not None and meta_contiguous(out[0], out[2])
            supported &= out is not None and out[1] in (a[1], "float32")
        return supported

    @staticmethod
    def execute(
        a: torch.Tensor,
        b: torch.Tensor,
        group_lens: torch.Tensor,
        group_offs: torch.Tensor,
        trans_a: bool,
        trans_b: bool,
        trans_c: bool,
        num_cu: int | None,
        schedule: str = "static",
        inplace_add_to_out: bool = False,
        out: torch.Tensor | None = None,
        **kwargs,
    ) -> torch.Tensor | bool:
        if trans_c:
            lhs, rhs = b, a
            trans_lhs, trans_rhs = not trans_b, not trans_a
        else:
            lhs, rhs = a, b
            trans_lhs, trans_rhs = trans_a, trans_b

        beta = 1.0 if inplace_add_to_out else 0.0
        out = torch.ops.primus_turbo_cpp_extension.hipblaslt_grouped_gemm(
            lhs, rhs, group_lens, group_offs, trans_lhs, trans_rhs, HIPBLASLT_WAITS, beta, out
        )
        return False if inplace_add_to_out else out


# ---- FP8 scaled per tensor or per row (no harness) ----


class GroupedGEMMFP8HipblasltBackend(KernelBackend):
    SUPPORTED_GRANULARITIES = {
        ScalingGranularity.TENSORWISE,
    }

    SUPPORTED_DTYPES = set(FP8_DTYPES)

    @staticmethod
    def kernel_id(**kwargs) -> str:
        return "legacy/hipblaslt"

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
        supported &= library_runs(a, "hipblaslt", "grouped_gemm_fp8")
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

    SUPPORTED_DTYPES = set(FP8_DTYPES)

    @staticmethod
    def kernel_id(**kwargs) -> str:
        return "legacy/hipblaslt"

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
        supported &= library_runs(a, "hipblaslt", "grouped_gemm_fp8_variable_k")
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
