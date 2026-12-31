###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""The Kernel Cells of the grouped GEMM, bf16 / fp16: the request metadata of a grouped-M and of a variable-K call,
their words in the vocabulary of their contracts (``contracts/grouped_gemm.py``,
``contracts/grouped_gemm_variable_k.py``) from the metadata alone, with what of a call the contract has no words for,
how a call runs a Cell and what a tuned winner is remembered by; the FP8 ones are in ``_fp8.py``. Which Cell a backend
runs by default is in ``policies/``. How Cells are selected, timed, pinned and run is the same for every operator:
``primus_turbo/pytorch/core/dispatch/_cells.py``."""

import functools
from typing import Optional, Tuple

import torch

from primus_turbo.common.backend import BackendType
from primus_turbo.common.device import arch_of
from primus_turbo.pytorch.core.dispatch._cells import (
    Call,
    Cells,
    dtype_name,
    meta_contiguous,
    shape_meta,
    tensor_meta,
)
from primus_turbo.pytorch.ops.grouped_gemm.dispatch import policies

__all__ = [
    "GROUPED_M",
    "VARIABLE_K",
    "GroupedCells",
    "cap_cu",
    "grouped_m_meta",
    "grouped_m_signature",
    "int64",
    "signature",
    "variable_k_meta",
]

_PRECISION = {torch.bfloat16: "bf16", torch.float16: "fp16"}
_PRECISION_BY_NAME = {dtype_name(dtype): name for dtype, name in _PRECISION.items()}
_OUT_ALIGNMENT = 16  # bytes, of an ``out`` the caller gives (the contract's)


def cap_cu(num_cu: int | None, device: torch.device) -> int:
    """Turn the dispatcher's CU count into a budget the kernels act on. Callers routinely pass
    the full device count meaning "no limit", and honouring that literally would launch a
    persistent grid where the tuned one-tile-per-WG launch is both simpler and faster, so it
    reads as 0."""
    if num_cu is None or num_cu >= torch.cuda.get_device_properties(device).multi_processor_count:
        return 0
    return int(num_cu)


def _numel(shape) -> int:
    n = 1
    for size in shape:
        n *= size
    return n


def grouped_m_meta(
    a, b, group_lens, group_offs, trans_a, trans_b, num_cu, schedule="static", **kwargs
) -> tuple:
    """The request metadata of a grouped-M call: all that its words, the admission of its libraries and its keys read.
    The operands are copied contiguous before a kernel reads them, so their strides and alignment are not in it
    (``dispatch._request.shape_meta``), nor are the lengths of the groups, which no admission reads."""
    a_meta = shape_meta(a)
    device = a_meta[2]
    return (
        arch_of(device) if device >= 0 else "",
        a_meta,
        shape_meta(b),
        shape_meta(group_offs),
        bool(trans_a),
        bool(trans_b),
        num_cu,
        schedule,
    )


def _grouped_m_unsaid(meta: tuple) -> str | None:
    """What of a grouped-M call the harness has no words for."""
    _, a, b, offs, trans_a, trans_b, _, schedule = meta
    if schedule != "static":
        return f"it has no schedule {schedule!r}"
    if trans_a or len(a[0]) != 2 or len(b[0]) != 3 or a[0][1] != b[0][2 if trans_b else 1]:
        return f"the operands are not a [m, k] and b {'[g, n, k]' if trans_b else '[g, k, n]'}"
    if a[2] < 0 or b[2] != a[2] or offs[2] != a[2]:
        return "the operands and the offsets are not on one GPU"
    if a[1] not in _PRECISION_BY_NAME or b[1] != a[1]:
        return f"the operands are {a[1]} and {b[1]}, not both bf16 or both fp16"
    if min(b[0]) < 1:
        return "the product is empty"
    if _numel(offs[0]) != b[0][0] + 1:
        return f"group_offs has {_numel(offs[0])} offsets, not one more than the {b[0][0]} groups"
    return None


@functools.lru_cache(maxsize=4096)
def _grouped_m_calls(meta: tuple) -> Tuple[Call, ...]:
    """The wordings of a grouped-M call from its metadata alone: NT for ``b`` ``[g, n, k]``, NN for ``[g, k, n]``. A
    limit of the CUs is a hint: the call is worded with the form ``cap_cu`` first, for a Cell that honours it, and
    without it after, for one that does not. The operands are copied when they are not contiguous, and no Cell is
    called for ``a`` without rows."""
    if _grouped_m_unsaid(meta) is not None:
        return ()
    arch, a, b, _, _, trans_b, num_cu, _ = meta
    g, n = b[0][0], b[0][1] if trans_b else b[0][2]
    shape = (("g", g), ("m", max(1, a[0][0])), ("n", n), ("k", a[0][1]))
    layout, precision = "NT" if trans_b else "NN", _PRECISION_BY_NAME[a[1]]
    forms = ((("cap_cu", True),), ()) if cap_cu(num_cu, a[2]) else ((),)
    return tuple(Call(arch, layout, precision, shape, True, form) for form in forms)


def variable_k_meta(
    a,
    b,
    group_lens,
    trans_a,
    trans_b,
    trans_c,
    num_cu,
    schedule="static",
    inplace_add_to_out=False,
    out=None,
    may_store=False,
    **kwargs,
) -> tuple:
    """The request metadata of a variable-K call: all that its words, the admission of its libraries and its keys read.
    The operands are copied contiguous before a kernel reads them (``dispatch._request.shape_meta``); ``out``, which is
    written in place, has its strides and alignment (``tensor_meta``). The offsets of the groups are read by no
    admission and are not in it."""
    a_meta = shape_meta(a)
    device = a_meta[2]
    return (
        arch_of(device) if device >= 0 else "",
        a_meta,
        shape_meta(b),
        shape_meta(group_lens),
        bool(trans_a),
        bool(trans_b),
        bool(trans_c),
        num_cu,
        schedule,
        bool(inplace_add_to_out),
        tensor_meta(out) if inplace_add_to_out and out is not None else None,
        bool(may_store),
    )


def _variable_k_unsaid(meta: tuple) -> str | None:
    """What of a variable-K call the harness has no words for."""
    _, a, b, lens, trans_a, trans_b, trans_c, _, schedule, add, out, _ = meta
    if schedule != "static":
        return f"it has no schedule {schedule!r}"
    if not trans_a or trans_b or len(a[0]) != 2 or len(b[0]) != 2 or a[0][0] != b[0][0]:
        return "the operands are not a [k, m] and b [k, n] over the same rows"
    if a[2] < 0 or b[2] != a[2]:
        return "the operands are not on one GPU"
    if a[1] not in _PRECISION_BY_NAME or b[1] != a[1]:
        return f"the operands are {a[1]} and {b[1]}, not both bf16 or both fp16"
    g = _numel(lens[0])
    if min(a[0][1], b[0][1], g) < 1:
        return "the product is empty"
    if add:
        m, n = (b[0][1], a[0][1]) if trans_c else (a[0][1], b[0][1])
        if out is None or tuple(out[0]) != (g, m, n) or not meta_contiguous(out[0], out[2]):
            return f"out is not a contiguous [{g}, {m}, {n}]"
        if out[1] not in (a[1], "float32"):
            return f"out is {out[1]}, not {a[1]} or float32"
        if out[3] < _OUT_ALIGNMENT:
            return f"out does not start at a multiple of {_OUT_ALIGNMENT} bytes"
    return None


@functools.lru_cache(maxsize=4096)
def _variable_k_calls(meta: tuple) -> Tuple[Call, ...]:
    """The wordings of a variable-K call from its metadata alone. A transposed product is that of the operands
    exchanged, ``(A.T B).T = B.T A``, over the same rows: a Cell that has no transposed store gets it worded that way.
    An fp32 ``out`` that may be replaced is overwritten where a Cell can, which saves reading it. A limit of the CUs is
    a hint: every wording with ``cap_cu`` comes before the same without it."""
    if _variable_k_unsaid(meta) is not None:
        return ()
    arch, a, b, lens, _, _, trans_c, num_cu, _, add, out, may_store = meta
    precision = _PRECISION_BY_NAME[a[1]]
    g, k = _numel(lens[0]), max(1, a[0][0])  # (every Cell takes operands without rows)
    writes = ("overwrite",)
    if add:
        writes = ("overwrite", "add") if may_store and out[1] == "float32" else ("add",)
    fp32 = add and out[1] == "float32"
    # a limit of the CUs is a hint: worded with cap_cu first, for a Cell that honours it, then without
    caps = (True, False) if cap_cu(num_cu, a[2]) > 0 else (False,)
    calls = []
    for cap in caps:
        for write in writes:
            for exchanged in (False, True) if trans_c else (False,):
                m, n = (b[0][1], a[0][1]) if exchanged else (a[0][1], b[0][1])
                form = (
                    ("write", write if write != "overwrite" else None),
                    ("out", "fp32" if fp32 else None),
                    ("trans_c", True if trans_c and not exchanged else None),
                    ("cap_cu", True if cap else None),
                )
                form = tuple(pair for pair in form if pair[1] is not None)
                shape = (("g", g), ("m", m), ("n", n), ("k", k))
                calls.append(Call(arch, "TN", precision, shape, True, form, (write, exchanged)))
    return tuple(calls)


def int64(index: torch.Tensor) -> torch.Tensor:
    """Offsets or lengths as the Cells take them: contiguous int64."""
    return index.to(torch.int64).contiguous()


class GroupedCells(Cells):
    operator = "grouped_gemm"

    def default_cell(
        self, technology: str, arch: str, harness: str, layout: str
    ) -> Optional[Tuple[str, bool]]:
        return policies.cell(arch, technology, harness, layout)

    def default_backend(self, arch: str, harness: str) -> Optional[BackendType]:
        return policies.of(arch).backend.get(harness)


class _GroupedMCells(GroupedCells):
    harness = "grouped_gemm"

    def calls(self, _meta=None, **kwargs) -> Tuple[Call, ...]:
        """One wording (:func:`_grouped_m_calls`), from the metadata the dispatch worked out (``_meta``), else from the
        arguments."""
        return _grouped_m_calls(_meta if _meta is not None else grouped_m_meta(**kwargs))

    def why_no_call(self, cell, _meta=None, **kwargs) -> str:
        return _grouped_m_unsaid(_meta if _meta is not None else grouped_m_meta(**kwargs))

    def run(self, entry, call, a, b, group_offs, num_cu, **kwargs):
        n = dict(call.shape)["n"]
        out = torch.empty((a.shape[0], n), dtype=a.dtype, device=a.device)
        if a.shape[0]:
            more = {"cap_cu": cap_cu(num_cu, a.device)} if call.form else {}
            entry(a.contiguous(), b.contiguous(), int64(group_offs), out, **more)
        return out


GROUPED_M = _GroupedMCells()


def grouped_m_signature(restrict, a, b, trans_a, trans_b, num_cu, schedule="static", **kwargs) -> dict:
    """The record key of a grouped-M call in the tuning file. The lengths of the groups are not in it: the candidates
    are timed on balanced ones."""
    return {
        "g": int(b.shape[0]),
        "m": int(a.shape[0]),
        "n": int(b.shape[-2] if trans_b else b.shape[-1]),
        "k": int(a.shape[1]),
        "a_dtype": dtype_name(a.dtype),
        "b_dtype": dtype_name(b.dtype),
        "trans_a": bool(trans_a),
        "trans_b": bool(trans_b),
        "contiguous": a.is_contiguous() and b.is_contiguous(),
        "cap_cu": cap_cu(num_cu, a.device) if a.is_cuda else num_cu,
        "schedule": schedule,
        "arch": arch_of(a.device.index) if a.is_cuda else "",
        "backend": None if restrict is None else restrict.name,
    }


class _VariableKCells(GroupedCells):
    harness = "grouped_gemm_variable_k"

    def calls(self, _meta=None, **kwargs) -> Tuple[Call, ...]:
        """The wordings (:func:`_variable_k_calls`), from the metadata the dispatch worked out (``_meta``), else from the
        arguments."""
        return _variable_k_calls(_meta if _meta is not None else variable_k_meta(**kwargs))

    def why_no_call(self, cell, _meta=None, **kwargs) -> str:
        return _variable_k_unsaid(_meta if _meta is not None else variable_k_meta(**kwargs))

    def run(
        self,
        entry,
        call,
        a,
        b,
        group_lens,
        group_offs,
        trans_c,
        num_cu,
        inplace_add_to_out=False,
        out=None,
        **kwargs,
    ):
        """The product; or, for a call that is given ``out``, whether ``out`` was replaced and not added to."""
        write, exchanged = call.how
        form = dict(call.form)
        lhs, rhs = (b, a) if exchanged else (a, b)
        if not inplace_add_to_out:
            rows, cols = (b.shape[1], a.shape[1]) if trans_c else (a.shape[1], b.shape[1])
            out = torch.empty((group_lens.numel(), rows, cols), dtype=a.dtype, device=a.device)
        more = {}
        if write != "overwrite":
            more["write"] = write
        if "trans_c" in form:
            more["trans_c"] = True
        if "cap_cu" in form:
            more["cap_cu"] = cap_cu(num_cu, a.device)
        entry(lhs.contiguous(), rhs.contiguous(), int64(group_offs), int64(group_lens), out, **more)
        return write == "overwrite" if inplace_add_to_out else out


VARIABLE_K = _VariableKCells()


def signature(
    restrict,
    a,
    b,
    group_lens,
    trans_a,
    trans_b,
    trans_c,
    num_cu,
    schedule="static",
    inplace_add_to_out=False,
    out=None,
    **kwargs,
) -> dict:
    """The record key of a variable-K call in the tuning file. The lengths of the groups are not in it: the
    candidates are timed on balanced ones."""
    into = None
    if inplace_add_to_out and out is not None:
        into = {
            "dtype": dtype_name(out.dtype),
            "contiguous": out.is_contiguous(),
            "aligned": out.data_ptr() % _OUT_ALIGNMENT == 0,
        }
    return {
        "g": int(group_lens.numel()),
        "m": int(a.shape[1]),
        "n": int(b.shape[1]),
        "k": int(a.shape[0]),
        "a_dtype": dtype_name(a.dtype),
        "b_dtype": dtype_name(b.dtype),
        "trans_a": bool(trans_a),
        "trans_b": bool(trans_b),
        "trans_c": bool(trans_c),
        "contiguous": a.is_contiguous() and b.is_contiguous(),
        "cap_cu": cap_cu(num_cu, a.device) if a.is_cuda else num_cu,
        "schedule": schedule,
        "arch": arch_of(a.device.index) if a.is_cuda else "",
        "accumulate": bool(inplace_add_to_out),
        "into": into,
        "backend": None if restrict is None else restrict.name,
    }
