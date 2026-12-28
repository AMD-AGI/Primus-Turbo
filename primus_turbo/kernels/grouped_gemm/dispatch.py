###############################################################################
# Copyright (c) 2025, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""The grouped GEMM for bf16 and fp16 operands, one GEMM per expert of a mixture of experts: which kernel
runs a call. With the rows of group g, ``R(g) = group_offs[g] : group_offs[g] + group_lens[g]``:

- :func:`grouped_gemm`: ``out[R(g)] = a[R(g)] @ op(b[g])``, the forward and the gradient of ``a``;
- :func:`grouped_gemm_variable_k`: ``out[g] = a[R(g)].T @ b[R(g)]``, the gradient of the weights;
- :func:`grouped_gemm_variable_k_into`: the same, added to ``out``, or stored where the caller allows it.

Each resolves the call to one implementation (the one the user pinned, the one auto-tune finds, the default,
or the first that takes the call), records it (``PRIMUS_TURBO_DISPATCH_REPORT``) and runs it. One expert is a
dense GEMM: it goes to that operator's dispatch (``primus_turbo/kernels/gemm/dispatch.py``), with its settings, and
never to the grouped kernels. The caller says what is computed and into which tensor; it knows no backend, no Cell
and no architecture.
"""

import contextlib

import torch

from primus_turbo.common.backend import BackendChoice, BackendType, GlobalBackendManager, PrecisionType
from primus_turbo.common.device import arch_of, build_ck
from primus_turbo.common.hip.ck_grouped_gemm.work_steal import (
    approximate_ck_standard_total_tiles,
    compute_ck_variable_k_total_tiles,
    resolve_ck_ws_local_per_xcd,
)
from primus_turbo.common.triton.grouped_rows.output_tail import grouped_gemm_output_tail_kernel
from primus_turbo.dispatch import _tune_store as tune_store
from primus_turbo.dispatch._cells import CellDispatcher, cell_of, kernel_cells, meta_contiguous
from primus_turbo.dispatch._select import (
    AutoKernelDispatcher,
    BackendEntry,
    KernelBackend,
    TuneCache,
)
from primus_turbo.dispatch.gemm import api as dense
from primus_turbo.kernels import CellError
from primus_turbo.kernels.grouped_gemm import defaults
from primus_turbo.kernels.grouped_gemm.contracts._grouped import grouped_m_meta, variable_k_meta
from primus_turbo.kernels.grouped_gemm.dispatch_cells import (
    GROUPED_M,
    VARIABLE_K,
    grouped_m_signature,
    signature,
)

__all__ = [
    "group_offs_from_lens",
    "grouped_gemm",
    "grouped_gemm_variable_k",
    "grouped_gemm_variable_k_into",
    "prefers_merged_writes",
]

# ---- which kernel by default ----


def _default(a: torch.Tensor, schedule: str, contract: str, accumulate: bool = False) -> BackendChoice:
    """The default backend of a contract on the GPU of ``a`` (``defaults/``), else the library's. An accumulating
    call is the library's where the default backend's Cell does not accumulate, and ``schedule="work_steal"`` is CK's
    alone. A call the default does not take falls back to the first backend that does."""
    arch = arch_of(a.device.index)
    backend = defaults.of(arch).backend.get(contract)
    if schedule == "work_steal":
        backend = BackendType.CK
    elif backend is None or (accumulate and not _default_adds(arch)):
        backend = library_default(arch, contract, accumulate)
    return BackendChoice(backend=backend)


def library_default(arch: str, contract: str, accumulate: bool) -> BackendType:
    """CK where it is built and computes the contract on ``arch`` (``defaults/``) and the call does not accumulate
    (CK has no beta=1 epilogue), else hipBLASLt."""
    ck = build_ck() and defaults.library(arch, "ck", contract) and not accumulate
    return BackendType.CK if ck else BackendType.HIPBLASLT


def library_runs(a: torch.Tensor, technology: str, contract: str, schedule: str = "static") -> bool:
    """Whether a library computes the calls of a contract right on the GPU of ``a`` (``defaults/``). CK's
    work-stealing kernels, for ``schedule="work_steal"``, are contracts of their own."""
    contract = f"{contract}_work_steal" if schedule == "work_steal" else contract
    return defaults.library(arch_of(a.device.index), technology, contract)


def _runs(device: int, technology: str, contract: str, schedule: str = "static") -> bool:
    """:func:`library_runs` of the GPU of a call's metadata (-1: the current GPU, as for a tensor on the host)."""
    contract = f"{contract}_work_steal" if schedule == "work_steal" else contract
    return defaults.library(arch_of(None if device < 0 else device), technology, contract)


def _default_adds(arch: str) -> bool:
    """Whether the default variable-K kernel of an architecture is a Cell that adds to ``out`` in its epilogue."""
    takes = GroupedGEMMVariableKKernelDispatcher.takes(arch, VARIABLE_K.harness, "TN")
    return takes is not None and "add" in takes.get("write", ())


def prefers_merged_writes(group_lens: torch.Tensor) -> bool:
    """Whether several :func:`grouped_gemm_variable_k_into` calls on one ``out`` are better made as one call over the
    rows of all of them: where the kernel that multiplies also reads and writes ``out``, so that it does so once."""
    return group_lens.numel() > 1 and _default_adds(arch_of(group_lens.device.index))


# ---- the backends ----

_COMMON_SUPPORTED_DTYPES = ("float16", "bfloat16")  # as the request metadata names them

# Supported schedule values exposed at the public op layer.
#   "static"      -- static-stride persistent kernel (default).
#   "work_steal"  -- work-stealing persistent kernel with the kernel-aware
#                    heuristic that picks the WS sub-mode (per-XCD /
#                    global / hierarchical) from tensor metadata.
#                    CK backend.
_WS_SUPPORTED_SCHEDULES: tuple[str, ...] = ("static", "work_steal")
_NON_WS_SUPPORTED_SCHEDULES: tuple[str, ...] = ("static",)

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
        supported &= _runs(a[2], "ck", GROUPED_M.harness, schedule)
        supported &= len(a[0]) == 2 and len(b[0]) == 3
        supported &= a[1] in _COMMON_SUPPORTED_DTYPES and b[1] in _COMMON_SUPPORTED_DTYPES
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
        supported &= _runs(a[2], "ck", VARIABLE_K.harness, schedule)
        supported &= len(a[0]) == 2 and len(b[0]) == 2
        supported &= a[1] in _COMMON_SUPPORTED_DTYPES and b[1] in _COMMON_SUPPORTED_DTYPES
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
        supported &= _runs(a[2], "hipblaslt", GROUPED_M.harness)
        supported &= len(a[0]) == 2 and len(b[0]) == 3
        supported &= a[1] in _COMMON_SUPPORTED_DTYPES and b[1] in _COMMON_SUPPORTED_DTYPES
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
        supported &= _runs(a[2], "hipblaslt", VARIABLE_K.harness)
        supported &= len(a[0]) == 2 and len(b[0]) == 2
        supported &= a[1] in _COMMON_SUPPORTED_DTYPES and b[1] in _COMMON_SUPPORTED_DTYPES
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


# The FlyDSL Kernel Cells of each harness (``dispatch_cells.py``); by default the one ``defaults/`` names.
GroupedGEMMFlyDSLBackend = GROUPED_M.backend("flydsl")
GroupedGEMMVariableKFlyDSLBackend = VARIABLE_K.backend("flydsl")


# ---- the dispatchers ----


def _balanced(group_lens: torch.Tensor, total: int) -> torch.Tensor:
    """``total`` spread evenly over the groups of ``group_lens``."""
    num_groups = int(group_lens.numel())
    if num_groups <= 0:
        return group_lens
    base, rem = divmod(int(total), num_groups)
    out = torch.full((num_groups,), base, dtype=torch.int64, device=group_lens.device)
    if rem:
        out[:rem] += 1
    return out


def _rewritten_call():
    """Marks the profile runs below, whose group layout is not the caller's, so a FlyDSL kernel
    tune on the call's own arguments waits for a real call (see ``runtime.rewritten_call``)."""
    try:
        from primus_turbo.common.flydsl.autotune.runtime import rewritten_call
    except ImportError:
        return contextlib.nullcontext()
    return rewritten_call()


class GroupedDispatcher(AutoKernelDispatcher):
    """Auto-tune of a grouped GEMM: the candidates are timed on balanced groups, whatever the caller's are, because
    the choice is kept for every split of the same shape and an imbalanced one makes the times vary. An
    accumulating call is timed on a scratch buffer, so the caller's ``out`` is written once, by the winner."""

    @staticmethod
    def _grouped_length(kwargs: dict) -> int:
        """What the groups divide: the rows of ``a``."""
        return int(kwargs["a"].size(0))

    @classmethod
    def _tuning_inputs(cls, kwargs: dict) -> dict:
        lens = _balanced(kwargs["group_lens"], cls._grouped_length(kwargs))
        offs = group_offs_from_lens(lens)
        inputs = {**kwargs, "group_lens": lens, "group_offs": offs}
        inputs.pop("_worded", None)  # worded again: ``out`` and ``may_store`` may be others than the caller's
        if kwargs.get("group_offs_out") is not None:
            inputs["group_offs_out"] = offs
        if kwargs.get("out") is not None:
            inputs.update(out=torch.zeros_like(kwargs["out"]), may_store=False)
        return inputs

    @classmethod
    def profile(cls, backend, **kwargs) -> float:
        with _rewritten_call():
            return super().profile(backend, **kwargs)


class GroupedGEMMKernelDispatcher(CellDispatcher, GroupedDispatcher):
    _cells = GROUPED_M
    _store = tune_store.TuneStore("grouped_gemm")
    _backends = {
        BackendType.CK: BackendEntry(GROUPED_M.backend("ck", GroupedGEMMCKBackend)),
        BackendType.HIPBLASLT: BackendEntry(
            GROUPED_M.backend("hipblaslt", GroupedGEMMHipblasltBackend), autotune=False
        ),
        BackendType.FLYDSL: BackendEntry(GroupedGEMMFlyDSLBackend),
    }
    _cache = TuneCache(1024)

    @classmethod
    def request_meta(
        cls, a, b, group_lens, group_offs, trans_a, trans_b, num_cu, schedule="static", **kwargs
    ):
        return grouped_m_meta(a, b, group_lens, group_offs, trans_a, trans_b, num_cu, schedule)

    @classmethod
    def make_key(cls, _meta=None, **kwargs):
        # The request metadata: the words of a call, the admission of its libraries and its keys read nothing else.
        return _meta if _meta is not None else cls.request_meta(**kwargs)

    @classmethod
    def _signature(cls, kwargs, restrict):
        return grouped_m_signature(restrict, **kwargs)


class GroupedGEMMVariableKKernelDispatcher(CellDispatcher, GroupedDispatcher):
    _cells = VARIABLE_K
    _store = tune_store.TuneStore("grouped_gemm_variable_k")
    _backends = {
        BackendType.CK: BackendEntry(VARIABLE_K.backend("ck", GroupedGEMMVariableKCKBackend)),
        BackendType.HIPBLASLT: BackendEntry(
            VARIABLE_K.backend("hipblaslt", GroupedGEMMVariableKHipblasltBackend), autotune=False
        ),
        BackendType.FLYDSL: BackendEntry(GroupedGEMMVariableKFlyDSLBackend),
    }
    _cache = TuneCache(1024)

    @classmethod
    def request_meta(
        cls,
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
        may_store=False,
        **kwargs,
    ):
        return variable_k_meta(
            a, b, group_lens, trans_a, trans_b, trans_c, num_cu, schedule, inplace_add_to_out, out, may_store
        )

    @classmethod
    def make_key(cls, _meta=None, **kwargs):
        # The request metadata: the words of a call, the admission of its libraries and its keys read nothing else.
        return _meta if _meta is not None else cls.request_meta(**kwargs)

    @classmethod
    def _signature(cls, kwargs, restrict):
        return signature(restrict, **kwargs)


# ---- the calls ----


def pinned_for(harness: str, precision: PrecisionType = PrecisionType.BF16_FP16_FP32) -> BackendChoice | None:
    """What the user pinned for the calls of a harness, of the grouped GEMMs of ``precision``. The grouped-M and the
    variable-K GEMM share the setting, and no Cell runs both: a pinned Cell is that of the calls of its own harness, and
    the others go on as if nothing was."""
    pinned = GlobalBackendManager.get_grouped_gemm_backend(precision)
    if pinned is None or pinned.kernel is None:
        return pinned
    try:
        return pinned if cell_of(pinned.kernel).harness == harness else None
    except CellError:
        return pinned  # no such Cell: the dispatcher says so


def _may_change(pinned: BackendChoice | None) -> bool:
    """Whether two calls on one ``out`` may run different kernels: unless one is pinned, or a backend that has no choice."""
    if pinned is None:
        return True
    if pinned.kernel is not None:
        return False
    return pinned.backend is None or GlobalBackendManager.auto_tune_enabled() or kernel_cells() is not None


def group_offs_from_lens(group_lens: torch.Tensor) -> torch.Tensor:
    """``[G + 1]``: where each group starts when they follow each other without gaps, computed on the GPU."""
    assert group_lens.is_cuda, "group_lens must be on CUDA"
    return torch.ops.primus_turbo_cpp_extension.grouped_gemm_compute_offs(group_lens)


def grouped_gemm(
    a: torch.Tensor,
    b: torch.Tensor,
    group_lens: torch.Tensor,
    group_offs: torch.Tensor,
    trans_b: bool,
    num_cu: int | None = None,
    schedule: str = "static",
) -> torch.Tensor:
    """``out[R(g)] = a[R(g)] @ op(b[g])``: ``a`` ``[M, K]``, ``b`` ``[G, N, K]`` when ``trans_b``, else
    ``[G, K, N]``; ``out`` ``[M, N]``, zero in the rows past the last group."""
    if group_lens.numel() == 1:
        w = b.squeeze(0)
        if a.size(0) == 0:  # no row routed to the expert: hipBLASLt finds no algorithm for an M=0 GEMM
            return a.new_zeros(0, w.size(0) if trans_b else w.size(1))
        return dense.gemm(a, False, w, trans_b, a.dtype)
    out = GroupedGEMMKernelDispatcher.dispatch(
        _default(a, schedule, GROUPED_M.harness),
        pinned_for(GROUPED_M.harness),
        a=a,
        b=b,
        group_lens=group_lens,
        group_offs=group_offs,
        trans_a=False,
        trans_b=trans_b,
        num_cu=num_cu,
        schedule=schedule,
    )
    return grouped_gemm_output_tail_kernel(out, group_offs)


def grouped_gemm_variable_k(
    a: torch.Tensor,
    b: torch.Tensor,
    group_lens: torch.Tensor,
    group_offs: torch.Tensor,
    trans_c: bool,
    num_cu: int | None = None,
    schedule: str = "static",
) -> torch.Tensor:
    """``out[g] = a[R(g)].T @ b[R(g)]``, each transposed when ``trans_c``: ``a`` ``[K, M]`` and ``b`` ``[K, N]``
    over the same rows; ``out`` ``[G, M, N]``, zero for a group without rows."""
    if group_lens.numel() == 1:
        if a.size(0) == 0:
            m, n = (b.size(1), a.size(1)) if trans_c else (a.size(1), b.size(1))
            return a.new_zeros(1, m, n)
        return dense.gemm(a, True, b, False, a.dtype, trans_c).unsqueeze(0)
    return GroupedGEMMVariableKKernelDispatcher.dispatch(
        _default(a, schedule, VARIABLE_K.harness),
        pinned_for(VARIABLE_K.harness),
        a=a,
        b=b,
        group_lens=group_lens,
        group_offs=group_offs,
        trans_a=True,
        trans_b=False,
        trans_c=trans_c,
        num_cu=num_cu,
        schedule=schedule,
    )


def grouped_gemm_variable_k_into(
    a: torch.Tensor,
    b: torch.Tensor,
    group_lens: torch.Tensor,
    group_offs: torch.Tensor,
    trans_c: bool,
    out: torch.Tensor,
    num_cu: int | None = None,
    schedule: str = "static",
    may_store: bool = False,
) -> bool:
    """:func:`grouped_gemm_variable_k` added to ``out``, in one kernel.

    ``may_store``: ``out`` holds nothing the caller needs, so a kernel may store the product instead, which saves
    reading ``out``. Returns whether it did: ``True`` says that every element of ``out`` was replaced, ``False``
    that the product was added to what was there. Only a pinned kernel, or a pinned backend that has no choice, is
    allowed to store: another choice can change between the writes of one ``out``."""
    if group_lens.numel() == 1:
        if a.size(0):
            dense.gemm_add(a, True, b, False, a.dtype, trans_c, out.squeeze(0))
        return False
    pinned = pinned_for(VARIABLE_K.harness)
    return GroupedGEMMVariableKKernelDispatcher.dispatch(
        _default(a, schedule, VARIABLE_K.harness, accumulate=True),
        pinned,
        a=a,
        b=b,
        group_lens=group_lens,
        group_offs=group_offs,
        trans_a=True,
        trans_b=False,
        trans_c=trans_c,
        num_cu=num_cu,
        schedule=schedule,
        inplace_add_to_out=True,
        out=out,
        may_store=may_store and not _may_change(pinned),
    )
