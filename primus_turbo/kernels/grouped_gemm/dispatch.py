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
dense GEMM and goes to that operator's dispatch, with its settings. The caller says what is computed and
into which tensor; it knows no backend, no Cell and no architecture.
"""

import contextlib
import functools
import importlib

import torch

from primus_turbo.common.backend import BackendChoice, BackendType, GlobalBackendManager, PrecisionType
from primus_turbo.common.device import arch_of, build_ck
from primus_turbo.common.hip.ck_grouped_gemm.work_steal import (
    approximate_ck_standard_total_tiles,
    compute_ck_variable_k_total_tiles,
    resolve_ck_ws_local_per_xcd,
)
from primus_turbo.common.triton.grouped_rows.output_tail import grouped_gemm_output_tail_kernel
from primus_turbo.kernels._dispatch import AutoKernelDispatcher, BackendEntry, KernelBackend, TuneCache
from primus_turbo.kernels.gemm import dispatch as dense

__all__ = [
    "group_offs_from_lens",
    "grouped_gemm",
    "grouped_gemm_variable_k",
    "grouped_gemm_variable_k_into",
    "prefers_merged_writes",
]

# ---- which kernel by default ----

# The Kernel Cells of the FLYDSL backend, by architecture and layout. To put another Cell into production, name
# it here; when its entry takes other arguments, the call in the backend below changes with it.
FLYDSL_CELLS = {
    "gfx950": {
        "NT": "grouped_gemm/gfx950/bf16_nt_grouped_m_flydsl",
        "NN": "grouped_gemm/gfx950/bf16_nn_grouped_m_flydsl",
        "TN": "grouped_gemm/gfx950/bf16_tn_variable_k_flydsl",
    },
    "gfx1250": {
        "NT": "grouped_gemm/gfx1250/bf16_nt_grouped_m_tdm_flydsl",
        "NN": "grouped_gemm/gfx1250/bf16_nn_grouped_m_tdm_flydsl",
        "TN": "grouped_gemm/gfx1250/bf16_variable_k_tdm_flydsl",
    },
}
# The architectures whose TN Cell adds to ``out`` in its epilogue.
_FLYDSL_ACCUMULATES = ("gfx1250",)


def _default(a: torch.Tensor, schedule: str, accumulate: bool = False) -> BackendChoice:
    """The default backend: the FlyDSL Cells where the architecture has them, CK elsewhere. An accumulating call is
    hipBLASLt's where the architecture's Cell does not accumulate, and ``schedule="work_steal"`` is CK's alone. A
    call the default does not take falls back to the first backend that does."""
    arch = arch_of(a.device.index)
    if schedule == "work_steal":
        backend = BackendType.CK
    elif arch in FLYDSL_CELLS and (not accumulate or arch in _FLYDSL_ACCUMULATES):
        backend = BackendType.FLYDSL
    else:
        backend = library_default(arch, accumulate)
    return BackendChoice(backend=backend)


def library_default(arch: str, accumulate: bool) -> BackendType:
    """CK where it is built and can run (it has no beta=1 epilogue and no gfx1250 kernels), else hipBLASLt."""
    ck = build_ck() and arch != "gfx1250" and not accumulate
    return BackendType.CK if ck else BackendType.HIPBLASLT


def prefers_merged_writes(group_lens: torch.Tensor) -> bool:
    """Whether several :func:`grouped_gemm_variable_k_into` calls on one ``out`` are better made as one call over the
    rows of all of them: where the kernel that multiplies also reads and writes ``out``, so that it does so once."""
    return group_lens.numel() > 1 and arch_of(group_lens.device.index) in _FLYDSL_ACCUMULATES


# ---- the backends ----

_COMMON_SUPPORTED_DTYPES = (torch.float16, torch.bfloat16)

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
    @staticmethod
    def can_handle(
        a: torch.Tensor,
        b: torch.Tensor,
        group_lens: torch.Tensor,
        group_offs: torch.Tensor,
        trans_a: bool,
        trans_b: bool,
        num_cu: int | None,
        schedule: str = "static",
        **kwargs,
    ) -> bool:
        supported = True
        supported &= build_ck()
        supported &= arch_of(a.device.index) != "gfx1250"
        supported &= a.dim() == 2 and b.dim() == 3
        supported &= a.dtype in _COMMON_SUPPORTED_DTYPES and b.dtype in _COMMON_SUPPORTED_DTYPES
        supported &= not trans_a
        supported &= schedule in _WS_SUPPORTED_SCHEDULES
        # The CK WS kernel needs 4 extra bytes of LDS for the atomicAdd
        # broadcast slot, which fits on gfx950 (MI355X) but overflows
        # gfx942's 64 KB LDS budget. The device-side WS body is stubbed
        # out on gfx942, so refuse to dispatch WS to CK on that arch.
        if schedule == "work_steal" and arch_of(a.device.index) != "gfx950":
            supported = False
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
    @staticmethod
    def can_handle(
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
        **kwargs,
    ) -> bool:
        supported = True
        # This backend has no beta=1 accumulate epilogue.
        supported &= not inplace_add_to_out
        supported &= build_ck()
        supported &= arch_of(a.device.index) != "gfx1250"
        supported &= a.dim() == 2 and b.dim() == 2
        supported &= a.dtype in _COMMON_SUPPORTED_DTYPES and b.dtype in _COMMON_SUPPORTED_DTYPES
        supported &= trans_a and not trans_b
        supported &= schedule in _WS_SUPPORTED_SCHEDULES
        # See GroupedGEMMCKBackend.can_handle: the CK WS kernel is
        # gfx950-only due to LDS budget.
        if schedule == "work_steal" and arch_of(a.device.index) != "gfx950":
            supported = False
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
    @staticmethod
    def can_handle(
        a: torch.Tensor,
        b: torch.Tensor,
        group_lens: torch.Tensor,
        group_offs: torch.Tensor,
        trans_a: bool,
        trans_b: bool,
        num_cu: int | None,
        schedule: str = "static",
        **kwargs,
    ) -> bool:
        supported = True
        supported &= a.dim() == 2 and b.dim() == 3
        supported &= a.dtype in _COMMON_SUPPORTED_DTYPES and b.dtype in _COMMON_SUPPORTED_DTYPES
        supported &= not trans_a
        supported &= schedule in _NON_WS_SUPPORTED_SCHEDULES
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
    @staticmethod
    def can_handle(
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
    ) -> bool:
        supported = True
        supported &= a.dim() == 2 and b.dim() == 2
        supported &= a.dtype in _COMMON_SUPPORTED_DTYPES and b.dtype in _COMMON_SUPPORTED_DTYPES
        supported &= trans_a and not trans_b
        supported &= schedule in _NON_WS_SUPPORTED_SCHEDULES

        if inplace_add_to_out:
            supported &= out is not None and out.is_contiguous()
            supported &= out is not None and (out.dtype == a.dtype or out.dtype == torch.float32)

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


def _int64(index: torch.Tensor) -> torch.Tensor:
    """Offsets or lengths as the Cells take them: contiguous int64."""
    return index.to(torch.int64).contiguous()


def _cap_cu(num_cu: int | None, device: torch.device) -> int:
    """Turn the dispatcher's CU count into a budget the kernels act on. Callers routinely pass
    the full device count meaning "no limit", and honouring that literally would launch a
    persistent grid where the tuned one-tile-per-WG launch is both simpler and faster, so it
    reads as 0."""
    if num_cu is None or num_cu >= _num_cus(device):
        return 0
    return int(num_cu)


@functools.lru_cache(maxsize=None)
def cell_module(kernel_id: str, module: str):
    """``src/<module>.py`` of a Cell, imported at the first call. By its path: a manifest is not needed to run a Cell
    (nor PyYAML)."""
    return importlib.import_module(f"primus_turbo.kernels.{kernel_id.replace('/', '.')}.src.{module}")


def _flydsl_cell(a: torch.Tensor, layout: str) -> str | None:
    return FLYDSL_CELLS.get(arch_of(a.device.index), {}).get(layout)


class GroupedGEMMFlyDSLBackend(KernelBackend):
    """The grouped-M GEMM on the FlyDSL Kernel Cells of ``FLYDSL_CELLS``: NT (``b`` ``[G, N, K]``, the forward) and
    NN (``b`` ``[G, K, N]``, the gradient of ``a``).

    Tiles are cut per expert rather than on a global row-block grid, so neither the token count nor the per-expert
    run lengths have to land on the tile boundary. The Cells of the two architectures (MFMA / wave64 / SRD on
    gfx950, WMMA / wave32 / TDM on gfx1250) share the operand contract and nothing below that."""

    @staticmethod
    def kernel_id(a: torch.Tensor, trans_b: bool, **kwargs) -> str | None:
        return _flydsl_cell(a, "NT" if trans_b else "NN")

    @staticmethod
    def can_handle(
        a: torch.Tensor,
        b: torch.Tensor,
        group_lens: torch.Tensor,
        group_offs: torch.Tensor,
        trans_a: bool,
        trans_b: bool,
        num_cu: int | None,
        schedule: str = "static",
        **kwargs,
    ) -> bool:
        cell = _flydsl_cell(a, "NT" if trans_b else "NN")
        supported = cell is not None
        # No work-stealing variant, and the grid is sized from the tile count, so a CU budget
        # could only be ignored -- better to decline than to accept and not honour it.
        supported &= schedule in _NON_WS_SUPPORTED_SCHEDULES
        supported &= a.dim() == 2 and b.dim() == 3
        # Both 16-bit float formats: same pipeline, the matrix instruction picks bf16 vs f16. Mixed
        # operand types have none, so the pair has to agree.
        supported &= a.dtype in _COMMON_SUPPORTED_DTYPES and b.dtype == a.dtype
        supported &= not trans_a
        if not supported:
            return False
        g, n, k = b.shape if trans_b else (b.shape[0], b.shape[2], b.shape[1])
        if arch_of(a.device.index) == "gfx950":
            # K in whole steps of 64, at least two, and, for NN, an even N.
            return a.shape[1] >= 128 and cell_module(cell, "supports").fits(n, a.shape[1])
        # gfx1250: the Cells have no CU budget, and TDM reads whole tiles straight out of the operands, so a
        # non-contiguous view would be read as if it were packed. The rest (the multiples of K and, for NN, of N,
        # and the shortest K) follows the tile the Cell picks for the shape: it is asked.
        supported &= _cap_cu(num_cu, a.device) == 0 and a.is_contiguous() and b.is_contiguous()
        return supported and a.shape[1] == k and cell_module(cell, "entry").takes(max(1, a.shape[0]), n, k, g)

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
        layout = "NT" if trans_b else "NN"
        entry = cell_module(_flydsl_cell(a, layout), "entry")
        offs = _int64(group_offs)
        out = torch.empty((a.shape[0], b.shape[1] if trans_b else b.shape[2]), dtype=a.dtype, device=a.device)
        if arch_of(a.device.index) == "gfx950":
            run = entry.grouped_gemm_nt_into if trans_b else entry.grouped_gemm_nn_into
            run(a.contiguous(), b.contiguous(), offs, out, cap_cu=_cap_cu(num_cu, a.device))
        elif a.shape[0]:
            run = entry.grouped_gemm_nt if trans_b else entry.grouped_gemm_nn
            run(a, b, offs, out)
        return out


class GroupedGEMMVariableKFlyDSLBackend(KernelBackend):
    """The variable-K GEMM on the FlyDSL Kernel Cells of ``FLYDSL_CELLS``: the gradient of the weights.

    The contraction length varies per group. The kernel walks it with a runtime loop and reads the group table on
    the device, so a padded ``group_offs`` paired with the true ``group_lens`` costs no host sync."""

    # The most groups. gfx950: a measured boundary (right through G=65, wrong at G=80 and G=96). gfx1250: the
    # kernel has no limit of its own (the expert table is read from memory per tile, and every offset that scales
    # with the expert index is 64-bit); the cap is the largest count measured, G=224 -- Kimi K3.1 at EP4 (896
    # experts), the overwrite and the accumulate epilogue against an fp32 reference under even, adversarial and
    # lognormal routing -- since a smaller one makes a pinned FlyDSL backend raise on that model's wgrad.
    MAX_G = {"gfx950": 64, "gfx1250": 224}

    @staticmethod
    def kernel_id(a: torch.Tensor, **kwargs) -> str | None:
        return _flydsl_cell(a, "TN")

    @staticmethod
    def can_handle(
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
    ) -> bool:
        cell, arch, g = _flydsl_cell(a, "TN"), arch_of(a.device.index), group_lens.numel()
        supported = cell is not None
        supported &= schedule in _NON_WS_SUPPORTED_SCHEDULES
        supported &= a.dim() == 2 and b.dim() == 2 and a.shape[0] == b.shape[0]
        supported &= a.dtype in _COMMON_SUPPORTED_DTYPES and b.dtype == a.dtype
        supported &= trans_a and not trans_b
        if not supported or g > GroupedGEMMVariableKFlyDSLBackend.MAX_G[arch]:
            return False
        if arch == "gfx950":
            # No beta=1 epilogue; an odd width cannot run.
            fits = cell_module(cell, "supports").fits
            return not inplace_add_to_out and fits(a.shape[1], b.shape[1], a.shape[0])
        supported &= _cap_cu(num_cu, a.device) == 0 and a.is_contiguous() and b.is_contiguous()
        # Judged on the operands as execute() passes them: swapped for trans_c.
        m, n = (b.shape[1], a.shape[1]) if trans_c else (a.shape[1], b.shape[1])
        if inplace_add_to_out:  # beta=1 into an fp32 or an operand-dtype out (a weight's main_grad)
            supported &= out is not None and tuple(out.shape) == (g, m, n) and out.is_contiguous()
            supported &= (
                out is not None and out.dtype in (torch.float32, a.dtype) and out.data_ptr() % 16 == 0
            )
        return supported and cell_module(cell, "entry").takes(m, n, a.shape[0], g, inplace_add_to_out)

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
        may_store: bool = False,
        **kwargs,
    ) -> torch.Tensor | bool:
        entry = cell_module(_flydsl_cell(a, "TN"), "entry")
        g, index = group_lens.numel(), (_int64(group_offs), _int64(group_lens))
        if arch_of(a.device.index) == "gfx950":
            # trans_c is native here: the store writes the transposed tile. group_lens goes in as the per-group
            # valid contraction length, which is what lets group_offs carry padding.
            m, n = a.shape[1], b.shape[1]
            out = torch.empty((g, n, m) if trans_c else (g, m, n), dtype=a.dtype, device=a.device)
            cap = _cap_cu(num_cu, a.device)
            entry.grouped_gemm_tn_into(
                a.contiguous(), b.contiguous(), *index, out, trans_c=trans_c, cap_cu=cap
            )
            return out
        # gfx1250's Cell has no transposed store. But (A.T B).T = B.T A, so swapping the operands computes the
        # transposed output with the untransposed store -- the same trick the CK backend uses, and free: both
        # operands are [M_total, *] over the same rows, so the offsets and lengths apply unchanged either way.
        lhs, rhs = (b, a) if trans_c else (a, b)
        if not inplace_add_to_out:
            out = torch.empty((g, lhs.shape[1], rhs.shape[1]), dtype=a.dtype, device=a.device)
            entry.grouped_gemm_variable_k_into(lhs, rhs, *index, out)
            return out
        # Storing (an empty expert's slice becomes zero) saves reading ``out`` back; the Cell stores fp32 sums.
        store = may_store and out.dtype == torch.float32
        entry.grouped_gemm_variable_k_into(lhs, rhs, *index, out, accumulate=2 if store else 1)
        return store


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
        if kwargs.get("group_offs_out") is not None:
            inputs["group_offs_out"] = offs
        if kwargs.get("out") is not None:
            inputs.update(out=torch.zeros_like(kwargs["out"]), may_store=False)
        return inputs

    @classmethod
    def profile(cls, backend, **kwargs) -> float:
        with _rewritten_call():
            return super().profile(backend, **kwargs)


class GroupedGEMMKernelDispatcher(GroupedDispatcher):
    _backends = {
        BackendType.CK: BackendEntry(GroupedGEMMCKBackend),
        BackendType.HIPBLASLT: BackendEntry(GroupedGEMMHipblasltBackend, autotune=False),
        BackendType.FLYDSL: BackendEntry(GroupedGEMMFlyDSLBackend),
    }
    _cache = TuneCache(1024)

    @classmethod
    def make_key(cls, a, b, group_lens, group_offs, trans_a, trans_b, num_cu, schedule="static", **kwargs):
        bs = b.shape[0]
        m = a.shape[1] if trans_a else a.shape[0]
        n = b.shape[-2] if trans_b else b.shape[-1]
        k = a.shape[0] if trans_a else a.shape[1]
        key = (bs, m, n, k, a.dtype, b.dtype, a.dtype, trans_a, trans_b, False)
        return (*key, *_conditions(a, b, num_cu, schedule))


class GroupedGEMMVariableKKernelDispatcher(GroupedDispatcher):
    _backends = {
        BackendType.CK: BackendEntry(GroupedGEMMVariableKCKBackend),
        BackendType.HIPBLASLT: BackendEntry(GroupedGEMMVariableKHipblasltBackend, autotune=False),
        BackendType.FLYDSL: BackendEntry(GroupedGEMMVariableKFlyDSLBackend),
    }
    _cache = TuneCache(1024)

    @classmethod
    def make_key(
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
        **kwargs,
    ):
        bs = group_lens.shape[0]
        m = a.shape[1] if trans_a else a.shape[0]
        n = b.shape[-2] if trans_b else b.shape[-1]
        k = a.shape[0] if trans_a else a.shape[1]
        if trans_c:
            m, n = n, m
        # CK cannot accumulate and FlyDSL only on gfx1250 into some outs, while hipBLASLt can: an accumulating call
        # shares no choice with another kind of call, nor with one into an out of another dtype or alignment.
        into = (out.dtype, out.data_ptr() % 16 == 0) if inplace_add_to_out and out is not None else None
        key = (bs, m, n, k, a.dtype, b.dtype, a.dtype, trans_a, trans_b, trans_c, inplace_add_to_out, into)
        return (*key, *_conditions(a, b, num_cu, schedule))


def _conditions(a, b, num_cu, schedule) -> tuple:
    """The rest of what a backend's ``can_handle`` looks at: a cached choice runs without asking it again."""
    return a.is_contiguous() and b.is_contiguous(), num_cu, schedule


# ---- the calls ----


def _pinned() -> BackendChoice | None:
    return GlobalBackendManager.get_grouped_gemm_backend(PrecisionType.BF16_FP16_FP32)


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
        w = _only(b)
        if a.size(0) == 0:  # no row routed to the expert: hipBLASLt finds no algorithm for an M=0 GEMM
            return a.new_zeros(0, w.size(0) if trans_b else w.size(1))
        return dense.gemm(a, False, w, trans_b, a.dtype)
    out = GroupedGEMMKernelDispatcher.dispatch(
        _default(a, schedule),
        _pinned(),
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
        _default(a, schedule),
        _pinned(),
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
    that the product was added to what was there. Only a pinned backend is allowed to store: a tuned or a fallback
    choice can change between the writes of one ``out``."""
    if group_lens.numel() == 1:
        if a.size(0):
            dense.gemm_add(a, True, b, False, a.dtype, trans_c, _only(out))
        return False
    pinned = _pinned()
    return GroupedGEMMVariableKKernelDispatcher.dispatch(
        _default(a, schedule, accumulate=True),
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
        may_store=may_store and pinned is not None and pinned.backend is not None,
    )


def _only(per_expert: torch.Tensor) -> torch.Tensor:
    """The one expert's ``[..., ...]`` of a ``[1, ..., ...]``, a view."""
    assert per_expert.size(0) == 1, f"Expected first dimension to be 1, got {per_expert.size(0)}"
    return per_expert.squeeze(0)
