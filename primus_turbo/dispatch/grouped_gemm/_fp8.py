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

``api.py`` is the bf16 counterpart. One expert is not special here: its rows run through the same kernels. A call is
worded for the Kernel Cells of the harness of its scales from its request metadata, in
``kernels/grouped_gemm/contracts/_fp8.py``; here is how the chosen Cell is launched, and which Cell runs a call by
default is in ``policies/``.
"""

from typing import Dict, Optional, Tuple

import torch

from primus_turbo.common.backend import BackendChoice, BackendType, PrecisionType
from primus_turbo.common.device import arch_of
from primus_turbo.common.low_precision import ScalingGranularity
from primus_turbo.common.operand_format import mx
from primus_turbo.common.triton.grouped_rows.output_tail import grouped_gemm_output_tail_kernel
from primus_turbo.dispatch._cells import Call, CellDispatcher, adds_into, operand_formats
from primus_turbo.dispatch._select import BackendEntry, TuneCache
from primus_turbo.dispatch.grouped_gemm import policies
from primus_turbo.dispatch.grouped_gemm._cells import GroupedCells, int64
from primus_turbo.dispatch.grouped_gemm.api import GroupedDispatcher, library_default, pinned_for
from primus_turbo.kernels.grouped_gemm.contracts._fp8 import (
    HARNESS,
    grouped_m_calls,
    grouped_m_meta,
    grouped_m_unsaid,
    variable_k_calls,
    variable_k_meta,
    variable_k_unsaid,
)
from primus_turbo.kernels.grouped_gemm.contracts._grouped import cap_cu

__all__ = [
    "GROUPED_M_FP8",
    "HARNESS",
    "VARIABLE_K_FP8",
    "adds_mx_into",
    "grouped_gemm_fp8",
    "grouped_gemm_fp8_variable_k",
    "grouped_gemm_fp8_variable_k_into",
    "mxfp8_operand_format",
    "mxfp8_reads_k_blocked",
]

_MX = ScalingGranularity.MX_BLOCKWISE


def _harness(granularity: ScalingGranularity, variable_k: bool) -> str:
    """The harness of the calls of a granularity; that of MXFP8 for one no harness has words for, which no Cell
    takes."""
    return HARNESS.get((granularity, variable_k)) or HARNESS[_MX, variable_k]


def _default(a: torch.Tensor, harness: str, accumulate: bool = False) -> BackendChoice:
    """The default backend of the calls of a ``harness`` on the GPU of ``a``: that of ``policies/``, else the
    library's (``api.library_default``)."""
    arch = arch_of(a.device.index)
    backend = policies.of(arch).backend.get(harness)
    return BackendChoice(backend=backend or library_default(arch, harness, accumulate))


def _scales_of(granularity, a_scales, b_scales, a_shape: tuple, b_shape: tuple) -> tuple:
    """The scales per tensor or per row as the harness shapes them: as they are per tensor, ``a_shape`` and
    ``b_shape`` per row."""
    if granularity == ScalingGranularity.TENSORWISE:
        return a_scales.contiguous(), b_scales.contiguous()
    return a_scales.reshape(a_shape).contiguous(), b_scales.reshape(b_shape).contiguous()


class _GroupedMFP8Cells(GroupedCells):
    """The Cells of the grouped-M FP8 calls: each call is worded for the harness of its scales
    (``contracts/_fp8.py``)."""

    mx_harness = HARNESS[_MX, False]
    harnesses = tuple(h for (_, k), h in HARNESS.items() if not k)

    def calls(self, _meta=None, **kwargs) -> Tuple[Call, ...]:
        return grouped_m_calls(_meta if _meta is not None else grouped_m_meta(**kwargs))

    def why_no_call(self, cell, _meta=None, **kwargs) -> str:
        return grouped_m_unsaid(_meta if _meta is not None else grouped_m_meta(**kwargs)) or "it has words"

    def run(
        self,
        entry,
        call,
        a,
        b,
        a_scales,
        b_scales,
        group_offs,
        granularity,
        out_dtype,
        num_cu,
        group_offs_out=None,
        **kwargs,
    ):
        """MXFP8: ``a`` is read under ``group_offs`` and the result written tight under ``group_offs_out``."""
        shape, form = dict(call.shape), dict(call.form)
        out = torch.empty((a.shape[0], shape["n"]), dtype=out_dtype, device=a.device)
        if a.shape[0]:
            more = {"cap_cu": cap_cu(num_cu, a.device)} if "cap_cu" in form else {}
            if call.harness == self.mx_harness:
                if "operand_format" in form:
                    more["operand_format"] = form["operand_format"]
                offs_out = group_offs if group_offs_out is None else group_offs_out
                operands = (t.contiguous() for t in (a, a_scales, b, b_scales))
                entry(*operands, int64(group_offs), int64(offs_out), out, **more)
            else:
                sa, sb = _scales_of(granularity, a_scales, b_scales, (a.shape[0],), (shape["g"], shape["n"]))
                entry(a.contiguous(), sa, b.contiguous(), sb, int64(group_offs), out, **more)
        return out


class _VariableKFP8Cells(GroupedCells):
    """The Cells of the variable-K FP8 calls: each call is worded for the harness of its scales
    (``contracts/_fp8.py``)."""

    mx_harness = HARNESS[_MX, True]
    harnesses = tuple(h for (_, k), h in HARNESS.items() if k)

    def calls(self, _meta=None, **kwargs) -> Tuple[Call, ...]:
        return variable_k_calls(_meta if _meta is not None else variable_k_meta(**kwargs))

    def why_no_call(self, cell, _meta=None, **kwargs) -> str:
        return variable_k_unsaid(_meta if _meta is not None else variable_k_meta(**kwargs)) or "it has words"

    def run(
        self,
        entry,
        call,
        a,
        b,
        a_scales,
        b_scales,
        group_lens,
        group_offs,
        trans_c,
        out_dtype,
        granularity,
        num_cu,
        inplace_add_to_out=False,
        out=None,
        **kwargs,
    ):
        """The product; or, for a call that is given ``out``, whether ``out`` was replaced and not added to."""
        form = dict(call.form)
        more = {"write": call.how[0]} if call.how[0] != "overwrite" else {}
        if call.harness == self.mx_harness:
            # the column copies: a transposed product is that of the operands exchanged
            lhs, lhs_scales, rhs, rhs_scales = (
                (b, b_scales, a, a_scales) if trans_c else (a, a_scales, b, b_scales)
            )
            if not inplace_add_to_out:
                shape = (group_offs.numel() - 1, lhs.shape[0], rhs.shape[0])
                out = torch.empty(shape, dtype=out_dtype, device=a.device)
            if "operand_format" in form:
                more["operand_format"] = form["operand_format"]
            operands = (t.contiguous() for t in (lhs, lhs_scales, rhs, rhs_scales))
            entry(*operands, int64(group_offs), out, **more)
        else:
            exchanged = call.how[1]
            a_scales, b_scales = _scales_of(granularity, a_scales, b_scales, (a.shape[1],), (b.shape[1],))
            lhs, lhs_scales, rhs, rhs_scales = (
                (b, b_scales, a, a_scales) if exchanged else (a, a_scales, b, b_scales)
            )
            if not inplace_add_to_out:
                rows, cols = (b.shape[1], a.shape[1]) if trans_c else (a.shape[1], b.shape[1])
                out = torch.empty((group_lens.numel(), rows, cols), dtype=out_dtype, device=a.device)
            if "trans_c" in form:
                more["trans_c"] = True
            if "cap_cu" in form:
                more["cap_cu"] = cap_cu(num_cu, a.device)
            operands = (lhs.contiguous(), lhs_scales, rhs.contiguous(), rhs_scales)
            entry(*operands, int64(group_offs), int64(group_lens), out, **more)
        return call.how[0] == "overwrite" if inplace_add_to_out else out


GROUPED_M_FP8 = _GroupedMFP8Cells()
VARIABLE_K_FP8 = _VariableKFP8Cells()


class GroupedGEMMFP8KernelDispatcher(CellDispatcher, GroupedDispatcher):
    _cells = GROUPED_M_FP8
    _backends = {
        BackendType.CK: BackendEntry(GROUPED_M_FP8.backend("ck")),
        BackendType.HIPBLASLT: BackendEntry(GROUPED_M_FP8.backend("hipblaslt"), autotune=False),
        BackendType.FLYDSL: BackendEntry(GROUPED_M_FP8.backend("flydsl")),
    }
    _cache = TuneCache(1024)

    @classmethod
    def request_meta(cls, **kwargs):
        return grouped_m_meta(**kwargs)

    @classmethod
    def make_key(cls, _meta=None, **kwargs):
        # The request metadata: the words of a call, the admission of its Cells and its keys read nothing else.
        return _meta if _meta is not None else cls.request_meta(**kwargs)


class GroupedGEMMFP8VariableKKernelDispatcher(CellDispatcher, GroupedDispatcher):
    _cells = VARIABLE_K_FP8
    _backends = {
        BackendType.CK: BackendEntry(VARIABLE_K_FP8.backend("ck")),
        BackendType.HIPBLASLT: BackendEntry(VARIABLE_K_FP8.backend("hipblaslt")),
        BackendType.FLYDSL: BackendEntry(VARIABLE_K_FP8.backend("flydsl")),
    }
    _cache = TuneCache(1024)

    @staticmethod
    def _grouped_length(kwargs):
        """The rows of ``a``, or its columns for the column copies of the MX formats."""
        return int(kwargs["a"].size(0 if kwargs["trans_a"] else 1))

    @classmethod
    def request_meta(cls, **kwargs):
        return variable_k_meta(**kwargs)

    @classmethod
    def make_key(cls, _meta=None, **kwargs):
        # The request metadata: the words of a call, the admission of its Cells and its keys read nothing else.
        return _meta if _meta is not None else cls.request_meta(**kwargs)


# ---- what the front ends ask before they quantize: the MXFP8 grouped GEMMs of a GPU ----


def _mxfp8_takes(dispatcher, arch: str) -> Optional[Dict[str, list]]:
    """What the kernel that the MXFP8 calls of a dispatcher run on ``arch`` for what the user set takes: a Cell's
    ``takes``, or a library's ``TAKES`` (``CellDispatcher.takes``)."""
    harness = dispatcher._cells.mx_harness
    return dispatcher.takes(arch, harness, "NT", pinned_for(harness, PrecisionType.FP8))


@torch.compiler.assume_constant_result
def mxfp8_operand_format(device_index: int) -> str:
    """How the MXFP8 grouped GEMMs of a GPU read the activations and gradients (``common/operand_format/mx.py``), so
    that a front end quantizes every operand into it: the first ``operand_format`` of the grouped-M kernel they run for
    what the user set (:func:`_mxfp8_takes`) where the variable-K one reads it too, else ``row_major``. A compiled
    graph keeps the answer it was traced with."""
    arch = arch_of(device_index)
    first = operand_formats(_mxfp8_takes(GroupedGEMMFP8KernelDispatcher, arch))[0]
    variable_k = operand_formats(_mxfp8_takes(GroupedGEMMFP8VariableKKernelDispatcher, arch))
    return first if first in variable_k else mx.ROW_MAJOR


def mxfp8_reads_k_blocked(device_index: int) -> bool:
    """Whether the MXFP8 grouped GEMM of a GPU reads expert weights stored K-blocked (``mx.B_K_BLOCKED``): the
    grouped-M Cell it runs for what the user set (:func:`_mxfp8_takes`) takes that format. Both copies of a weight
    are B operands of that GEMM; the variable-K one reads none."""
    takes = _mxfp8_takes(GroupedGEMMFP8KernelDispatcher, arch_of(device_index))
    return mx.B_K_BLOCKED in operand_formats(takes)


def adds_mx_into(out: torch.Tensor) -> bool:
    """Whether the MXFP8 weight gradient of the GPU of ``out`` (the current GPU for a tensor on the host) adds into it
    in its epilogue, for what the user set: the variable-K kernel it runs (:func:`_mxfp8_takes`) adds into ``out``
    (``_dispatch_cells.adds_into``). False where nothing runs it. Auto-tune times the candidates on a buffer of its
    own (``GroupedDispatcher``), so the caller's ``out`` is added into once."""
    return adds_into(_mxfp8_takes(GroupedGEMMFP8VariableKKernelDispatcher, arch_of(out.device.index)), out)


# ---- the calls ----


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
    harness = _harness(granularity, False)
    out = GroupedGEMMFP8KernelDispatcher.dispatch(
        _default(a, harness),
        pinned_for(harness, PrecisionType.FP8),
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
    harness = _harness(granularity, True)
    return GroupedGEMMFP8VariableKKernelDispatcher.dispatch(
        _default(a, harness),
        pinned_for(harness, PrecisionType.FP8),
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
    that the product was added to what was there. An MXFP8 Cell stores into an fp32 ``out`` where its harness's
    ``write`` form says it can; no other backend takes MXFP8 operands, so every write of one ``out`` runs on Cells."""
    harness = _harness(granularity, True)
    return GroupedGEMMFP8VariableKKernelDispatcher.dispatch(
        _default(a, harness, accumulate=True),
        pinned_for(harness, PrecisionType.FP8),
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
