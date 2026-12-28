###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""The grouped GEMM, bf16 / fp16, in the words of its harnesses (``_harness/grouped_gemm.py``,
``_harness/grouped_gemm_variable_k.py``), for its Kernel Cells; the MXFP8 one is worded in ``dispatch_fp8.py``. Which
Cell a backend runs by default is in ``defaults/``. How Cells are selected, timed, pinned and run is the same for every
operator: ``primus_turbo/kernels/_dispatch_cells.py``."""

from typing import Optional, Tuple

import torch

from primus_turbo.common.backend import BackendType
from primus_turbo.common.device import arch_of
from primus_turbo.kernels._dispatch_cells import Call, Cells, dtype_name
from primus_turbo.kernels.grouped_gemm import defaults

__all__ = ["GROUPED_M", "VARIABLE_K", "GroupedCells", "cap_cu", "grouped_m_signature", "int64", "signature"]

_PRECISION = {torch.bfloat16: "bf16", torch.float16: "fp16"}
_OUT_ALIGNMENT = 16  # bytes, of an ``out`` the caller gives (the harness's contract)


def cap_cu(num_cu: int | None, device: torch.device) -> int:
    """Turn the dispatcher's CU count into a budget the kernels act on. Callers routinely pass
    the full device count meaning "no limit", and honouring that literally would launch a
    persistent grid where the tuned one-tile-per-WG launch is both simpler and faster, so it
    reads as 0."""
    if num_cu is None or num_cu >= torch.cuda.get_device_properties(device).multi_processor_count:
        return 0
    return int(num_cu)


def int64(index: torch.Tensor) -> torch.Tensor:
    """Offsets or lengths as the Cells take them: contiguous int64."""
    return index.to(torch.int64).contiguous()


class GroupedCells(Cells):
    operator = "grouped_gemm"

    def default_cell(
        self, technology: str, arch: str, harness: str, layout: str
    ) -> Optional[Tuple[str, bool]]:
        return defaults.cell(arch, technology, harness, layout)

    def default_backend(self, arch: str, harness: str) -> Optional[BackendType]:
        return defaults.of(arch).backend.get(harness)

    def library(self, technology: str, arch: str, harness: str) -> bool:
        return defaults.library(arch, technology, harness)


class _GroupedMCells(GroupedCells):
    harness = "grouped_gemm"

    def calls(
        self, a, b, group_offs, trans_a, trans_b, num_cu, schedule="static", **kwargs
    ) -> Tuple[Call, ...]:
        """One wording: NT for ``b`` ``[g, n, k]``, NN for ``[g, k, n]``, with the form ``cap_cu`` when the CUs are
        limited. The operands are copied when they are not contiguous, and no Cell is called for ``a`` without rows."""
        if self._unsaid(a, b, group_offs, trans_a, trans_b, schedule):
            return ()
        g, n = b.shape[0], b.shape[1] if trans_b else b.shape[2]
        shape = (("g", g), ("m", max(1, a.shape[0])), ("n", n), ("k", a.shape[1]))
        form = (("cap_cu", True),) if cap_cu(num_cu, a.device) else ()
        return (
            Call(arch_of(a.device.index), "NT" if trans_b else "NN", _PRECISION[a.dtype], shape, True, form),
        )

    @staticmethod
    def _unsaid(a, b, group_offs, trans_a, trans_b, schedule) -> str | None:
        """What of a call the harness has no words for."""
        if schedule != "static":
            return f"it has no schedule {schedule!r}"
        if trans_a or a.dim() != 2 or b.dim() != 3 or a.shape[1] != b.shape[2 if trans_b else 1]:
            return f"the operands are not a [m, k] and b {'[g, n, k]' if trans_b else '[g, k, n]'}"
        if not a.is_cuda or b.device != a.device or group_offs.device != a.device:
            return "the operands and the offsets are not on one GPU"
        if a.dtype not in _PRECISION or b.dtype != a.dtype:
            return f"the operands are {dtype_name(a.dtype)} and {dtype_name(b.dtype)}, not both bf16 or both fp16"
        if min(b.shape) < 1:
            return "the product is empty"
        if group_offs.numel() != b.shape[0] + 1:
            return f"group_offs has {group_offs.numel()} offsets, not one more than the {b.shape[0]} groups"
        return None

    def why_no_call(self, cell, a, b, group_offs, trans_a, trans_b, schedule="static", **kwargs) -> str:
        return self._unsaid(a, b, group_offs, trans_a, trans_b, schedule)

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

    def calls(
        self,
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
    ) -> Tuple[Call, ...]:
        """A transposed product is that of the operands exchanged, ``(A.T B).T = B.T A``, over the same rows: a Cell
        that has no transposed store gets it worded that way. An fp32 ``out`` that may be replaced is
        overwritten where a Cell can, which saves reading it."""
        if self._unsaid(a, b, group_lens, trans_a, trans_b, trans_c, schedule, inplace_add_to_out, out):
            return ()
        arch, precision = arch_of(a.device.index), _PRECISION[a.dtype]
        g, k = group_lens.numel(), max(1, a.shape[0])  # (every Cell takes operands without rows)
        writes = ("overwrite",)
        if inplace_add_to_out:
            writes = ("overwrite", "add") if may_store and out.dtype == torch.float32 else ("add",)
        fp32 = inplace_add_to_out and out.dtype == torch.float32
        cap = cap_cu(num_cu, a.device) > 0
        calls = []
        for write in writes:
            for exchanged in (False, True) if trans_c else (False,):
                m, n = (b.shape[1], a.shape[1]) if exchanged else (a.shape[1], b.shape[1])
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

    @staticmethod
    def _unsaid(a, b, group_lens, trans_a, trans_b, trans_c, schedule, inplace_add_to_out, out) -> str | None:
        """What of a call the harness has no words for."""
        if schedule != "static":
            return f"it has no schedule {schedule!r}"
        if not trans_a or trans_b or a.dim() != 2 or b.dim() != 2 or a.shape[0] != b.shape[0]:
            return "the operands are not a [k, m] and b [k, n] over the same rows"
        if not a.is_cuda or not b.is_cuda or a.device != b.device:
            return "the operands are not on one GPU"
        if a.dtype not in _PRECISION or b.dtype != a.dtype:
            return f"the operands are {dtype_name(a.dtype)} and {dtype_name(b.dtype)}, not both bf16 or both fp16"
        if min(a.shape[1], b.shape[1], group_lens.numel()) < 1:
            return "the product is empty"
        if inplace_add_to_out:
            m, n = (b.shape[1], a.shape[1]) if trans_c else (a.shape[1], b.shape[1])
            if out is None or tuple(out.shape) != (group_lens.numel(), m, n) or not out.is_contiguous():
                return f"out is not a contiguous [{group_lens.numel()}, {m}, {n}]"
            if out.dtype not in (a.dtype, torch.float32):
                return f"out is {dtype_name(out.dtype)}, not {dtype_name(a.dtype)} or float32"
            if out.data_ptr() % _OUT_ALIGNMENT:
                return f"out does not start at a multiple of {_OUT_ALIGNMENT} bytes"
        return None

    def why_no_call(
        self,
        cell,
        a,
        b,
        group_lens,
        trans_a,
        trans_b,
        trans_c,
        schedule="static",
        inplace_add_to_out=False,
        out=None,
        **kwargs,
    ) -> str:
        return self._unsaid(a, b, group_lens, trans_a, trans_b, trans_c, schedule, inplace_add_to_out, out)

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
