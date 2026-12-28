###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""CK's grouped GEMMs as the grouped GEMM runs them: bf16 / fp16 grouped-M and variable-K, with the work-stealing
schedule where CK computes it, and FP8 scaled per tensor or per row. A backend's admission reads the request metadata
of its contract where the contract has words (``kernels/grouped_gemm/contracts``), and the forms it runs are its
``TAKES``. CK runs only where it is built (``build_ck``); where it computes a contract right is
:data:`~primus_turbo.kernels.grouped_gemm.libraries.COMPUTES`."""

import torch

from primus_turbo.common.device import build_ck
from primus_turbo.common.hip.ck_grouped_gemm.work_steal import (
    approximate_ck_standard_total_tiles,
    compute_ck_variable_k_total_tiles,
    resolve_ck_ws_local_per_xcd,
)
from primus_turbo.common.low_precision import ScalingGranularity
from primus_turbo.kernels._library import KernelBackend
from primus_turbo.kernels.grouped_gemm.contracts._grouped import grouped_m_meta, variable_k_meta
from primus_turbo.kernels.grouped_gemm.libraries import BF16_DTYPES, FP8_DTYPES, library_runs, runs

__all__ = [
    "GroupedGEMMCKBackend",
    "GroupedGEMMFP8CKBackend",
    "GroupedGEMMFP8VariableKCKBackend",
    "GroupedGEMMVariableKCKBackend",
]


# ---- bf16 / fp16 ----


# Supported schedule values exposed at the public op layer.
#   "static"      -- static-stride persistent kernel (default).
#   "work_steal"  -- work-stealing persistent kernel with the kernel-aware
#                    heuristic that picks the WS sub-mode (per-XCD /
#                    global / hierarchical) from tensor metadata.
#                    CK backend.
_WS_SUPPORTED_SCHEDULES: tuple[str, ...] = ("static", "work_steal")

# Per-device cache for the CK work-stealing counter buffer.
#
# Layout: [xcd0..xcd7, global, done] -- 10 int32 slots. The kernel self-resets
# every slot to 0 before exit (last-out CTA pattern, see
# grouped_gemm_kernel_ws.hpp), so the only zero we ever need is the one
# ``torch.zeros`` does at first allocation. Caching one buffer per device makes
# that allocation a one-shot cost per process.
#
# Caveat: the singleton is not stream-safe. Concurrent WS launches on different
# streams of the same device would race on the same slots. Safe under the
# typical single-stream autograd graph. The public ``grouped_gemm()`` op also
# rejects ``schedule="work_steal"`` paired with ``num_cu != None``, so partial-
# grid launches never reach the WS path from the high level.
_CK_WS_COUNTER_NUM_SLOTS = 10
_ck_ws_counters: dict[torch.device, torch.Tensor] = {}


def _get_ck_ws_counter(device: torch.device) -> torch.Tensor:
    buf = _ck_ws_counters.get(device)
    if buf is None:
        buf = torch.zeros(_CK_WS_COUNTER_NUM_SLOTS, dtype=torch.int32, device=device)
        _ck_ws_counters[device] = buf
    return buf


def _num_cus(device: torch.device) -> int:
    return torch.cuda.get_device_properties(device).multi_processor_count


class GroupedGEMMCKBackend(KernelBackend):
    TAKES = {"grouped_gemm": {"cap_cu": [False, True]}}

    @staticmethod
    def kernel_id(**kwargs) -> str:
        return "legacy/ck"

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
        supported = build_ck()
        supported &= schedule in _WS_SUPPORTED_SCHEDULES
        supported &= runs(a[2], "ck", "grouped_gemm", schedule)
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
        work_steal = schedule == "work_steal"
        ws_counter: torch.Tensor | None = None
        resolved_lpx = 0
        if work_steal:
            ws_counter = _get_ck_ws_counter(a.device)
            # Sync-free: derive total_tiles from tensor metadata. Use the
            # transpose-aware M dimension (``can_handle`` already rejects
            # trans_a=True on this backend, but keep the shape logic honest
            # so it stays correct if that constraint is ever relaxed).
            total_m = a.size(1) if trans_a else a.size(0)
            n = b.size(1) if trans_b else b.size(2)
            total_tiles = approximate_ck_standard_total_tiles(
                total_m,
                group_lens.numel(),
                n,
            )
            resolved_lpx = resolve_ck_ws_local_per_xcd(
                "auto",
                total_tiles,
                num_cu or _num_cus(a.device),
                kernel_kind="standard",
            )
        return torch.ops.primus_turbo_cpp_extension.ck_grouped_gemm(
            a,
            b,
            group_lens,
            group_offs,
            trans_a,
            trans_b,
            num_cu,
            work_steal,
            ws_counter,
            resolved_lpx,
        )


class GroupedGEMMVariableKCKBackend(KernelBackend):
    TAKES = {"grouped_gemm_variable_k": {"trans_c": [False, True], "cap_cu": [False, True]}}

    @staticmethod
    def kernel_id(**kwargs) -> str:
        return "legacy/ck"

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
        # This backend has no beta=1 accumulate epilogue.
        supported = not add
        supported &= build_ck()
        supported &= schedule in _WS_SUPPORTED_SCHEDULES
        supported &= runs(a[2], "ck", "grouped_gemm_variable_k", schedule)
        supported &= len(a[0]) == 2 and len(b[0]) == 2
        supported &= a[1] in BF16_DTYPES and b[1] in BF16_DTYPES
        supported &= trans_a and not trans_b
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
        **kwargs,
    ) -> torch.Tensor:
        if trans_c:
            lhs, rhs = b, a
            trans_lhs, trans_rhs = not trans_b, not trans_a
        else:
            lhs, rhs = a, b
            trans_lhs, trans_rhs = trans_a, trans_b
        work_steal = schedule == "work_steal"
        ws_counter: torch.Tensor | None = None
        resolved_lpx = 0
        if work_steal:
            ws_counter = _get_ck_ws_counter(lhs.device)
            # Variable-K total_tiles depends only on tensor shapes
            # (lhs.size, rhs.size, group_lens.numel) -- exact and sync-free.
            m_out = lhs.size(1) if trans_lhs else lhs.size(0)
            n_out = rhs.size(0) if trans_rhs else rhs.size(1)
            total_tiles = compute_ck_variable_k_total_tiles(
                group_lens.numel(),
                m_out,
                n_out,
            )
            resolved_lpx = resolve_ck_ws_local_per_xcd(
                "auto",
                total_tiles,
                num_cu or _num_cus(lhs.device),
                kernel_kind="variable_k",
            )
        return torch.ops.primus_turbo_cpp_extension.ck_grouped_gemm_variable_k(
            lhs,
            rhs,
            group_lens,
            group_offs,
            trans_lhs,
            trans_rhs,
            num_cu,
            work_steal,
            ws_counter,
            resolved_lpx,
        )


# ---- FP8 scaled per tensor or per row (no harness) ----


class GroupedGEMMFP8CKBackend(KernelBackend):
    SUPPORTED_GRANULARITIES = {
        ScalingGranularity.TENSORWISE,
        ScalingGranularity.ROWWISE,
    }

    SUPPORTED_DTYPES = set(FP8_DTYPES)

    @staticmethod
    def kernel_id(**kwargs) -> str:
        return "legacy/ck"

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
        supported &= library_runs(a, "ck", "grouped_gemm_fp8")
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

    SUPPORTED_DTYPES = set(FP8_DTYPES)

    @staticmethod
    def kernel_id(**kwargs) -> str:
        return "legacy/ck"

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
        supported &= library_runs(a, "ck", "grouped_gemm_fp8_variable_k")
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
