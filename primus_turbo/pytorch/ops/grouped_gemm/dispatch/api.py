###############################################################################
# Copyright (c) 2025, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""The grouped GEMM, one GEMM per expert of a mixture of experts: which kernel runs a call. With the rows of group
g, ``R(g) = group_offs[g] : group_offs[g] + group_lens[g]``, for bf16 and fp16 operands:

- :func:`grouped_gemm`: ``out[R(g)] = a[R(g)] @ op(b[g])``, the forward and the gradient of ``a``;
- :func:`grouped_gemm_variable_k`: ``out[g] = a[R(g)].T @ b[R(g)]``, the gradient of the weights;
- :func:`grouped_gemm_variable_k_into`: the same, added to ``out``, or stored where the caller allows it.

The FP8 and MXFP8 ones, ``grouped_gemm_fp8``, ``grouped_gemm_fp8_variable_k`` and
``grouped_gemm_fp8_variable_k_into``, and what the front ends ask before they quantize, are ``_fp8.py``'s; this
module is where the front ends find them.

Each resolves the call to one implementation (the one the user pinned, the one auto-tune finds, the default,
or the first that takes the call), records it (``PRIMUS_TURBO_DISPATCH_REPORT``) and runs it. One expert is a
dense GEMM: it goes to that operator's dispatch (``primus_turbo/pytorch/ops/gemm/dispatch/api.py``), with its
settings, and never to the grouped kernels. The caller says what is computed and into which tensor; it knows no
backend, no Cell and no architecture.
"""

import torch

from primus_turbo.common.backend import BackendChoice, BackendType
from primus_turbo.common.device import arch_of
from primus_turbo.common.triton.grouped_rows.output_tail import grouped_gemm_output_tail_kernel
from primus_turbo.pytorch.core.dispatch import _tune_store as tune_store
from primus_turbo.pytorch.core.dispatch._cells import CellDispatcher
from primus_turbo.pytorch.core.dispatch._select import BackendEntry, TuneCache, stores_allowed
from primus_turbo.pytorch.ops.gemm.dispatch import api as dense
from primus_turbo.pytorch.ops.grouped_gemm.dispatch import policies
from primus_turbo.pytorch.ops.grouped_gemm.dispatch._cells import (
    GROUPED_M,
    VARIABLE_K,
    grouped_m_meta,
    grouped_m_signature,
    signature,
    variable_k_meta,
)
from primus_turbo.pytorch.ops.grouped_gemm.dispatch._fp8 import (
    adds_mx_into,
    grouped_gemm_fp8,
    grouped_gemm_fp8_variable_k,
    grouped_gemm_fp8_variable_k_into,
    mxfp8_operand_format,
    mxfp8_reads_k_blocked,
)
from primus_turbo.pytorch.ops.grouped_gemm.dispatch._shared import (
    GroupedDispatcher,
    group_offs_from_lens,
    library_default,
    pinned_for,
)

__all__ = [
    "adds_mx_into",
    "group_offs_from_lens",
    "grouped_gemm",
    "grouped_gemm_fp8",
    "grouped_gemm_fp8_variable_k",
    "grouped_gemm_fp8_variable_k_into",
    "grouped_gemm_variable_k",
    "grouped_gemm_variable_k_into",
    "mxfp8_operand_format",
    "mxfp8_reads_k_blocked",
    "prefers_merged_writes",
]

# ---- which kernel by default ----


def _default(a: torch.Tensor, schedule: str, contract: str, accumulate: bool = False) -> BackendChoice:
    """The default backend of a contract on the GPU of ``a`` (``policies/``), else the library's. An accumulating
    call is the library's where the default backend's Cell does not accumulate. A call the default does not take falls
    back to the first backend that does. Only the static schedule is run: every Cell refuses another one, with the
    reason."""
    arch = arch_of(a.device.index)
    backend = policies.of(arch).backend.get(contract)
    if backend is None or (accumulate and not _default_adds(arch)):
        backend = library_default(arch, contract, accumulate)
    return BackendChoice(backend=backend)


def _default_adds(arch: str) -> bool:
    """Whether the default variable-K kernel of an architecture is a Cell that adds to ``out`` in its epilogue."""
    takes = GroupedGEMMVariableKKernelDispatcher.takes(arch, VARIABLE_K.harness, "TN")
    return takes is not None and "add" in takes.get("write", ())


def prefers_merged_writes(group_lens: torch.Tensor) -> bool:
    """Whether several :func:`grouped_gemm_variable_k_into` calls on one ``out`` are better made as one call over the
    rows of all of them: where the kernel that multiplies also reads and writes ``out``, so that it does so once."""
    return group_lens.numel() > 1 and _default_adds(arch_of(group_lens.device.index))


# ---- the backends ----

# The FlyDSL Kernel Cells of each harness (``_cells.py``); by default the one ``policies/`` names.
GroupedGEMMFlyDSLBackend = GROUPED_M.backend("flydsl")
GroupedGEMMVariableKFlyDSLBackend = VARIABLE_K.backend("flydsl")


# ---- the dispatchers ----


class GroupedGEMMKernelDispatcher(CellDispatcher, GroupedDispatcher):
    _cells = GROUPED_M
    _store = tune_store.TuneStore("grouped_gemm")
    _backends = {
        BackendType.CK: BackendEntry(GROUPED_M.backend("ck")),
        # hipBLASLt waits for the stream to read the group lengths: no candidate of auto-tune
        BackendType.HIPBLASLT: BackendEntry(GROUPED_M.backend("hipblaslt"), autotune=False),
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
        BackendType.CK: BackendEntry(VARIABLE_K.backend("ck")),
        # hipBLASLt waits for the stream to read the group lengths: no candidate of auto-tune
        BackendType.HIPBLASLT: BackendEntry(VARIABLE_K.backend("hipblaslt"), autotune=False),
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
    that the product was added to what was there. Only a pinned choice stores (``_select.stores_allowed``)."""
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
        may_store=stores_allowed(may_store, pinned),
    )
