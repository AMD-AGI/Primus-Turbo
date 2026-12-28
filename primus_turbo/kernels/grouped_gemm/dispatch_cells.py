###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""The Kernel Cells of the grouped GEMM, bf16 / fp16: the words of a call are its contract's
(``contracts/_grouped.py``), and here is how a call runs a Cell and what a tuned winner is remembered by; the MXFP8 one
is in ``dispatch_fp8.py``. Which Cell a backend runs by default is in ``defaults/``. How Cells are selected, timed,
pinned and run is the same for every operator: ``primus_turbo/dispatch/_cells.py``."""

from typing import Optional, Tuple

import torch

from primus_turbo.common.backend import BackendType
from primus_turbo.common.device import arch_of
from primus_turbo.dispatch._cells import Cells
from primus_turbo.kernels._request import Call, dtype_name
from primus_turbo.kernels.grouped_gemm import defaults
from primus_turbo.kernels.grouped_gemm.contracts._grouped import (
    _OUT_ALIGNMENT,
    _grouped_m_calls,
    _grouped_m_unsaid,
    _variable_k_calls,
    _variable_k_unsaid,
    cap_cu,
    grouped_m_meta,
    variable_k_meta,
)
from primus_turbo.kernels.grouped_gemm.libraries import computes

__all__ = ["GROUPED_M", "VARIABLE_K", "GroupedCells", "grouped_m_signature", "int64", "signature"]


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
        return computes(arch, technology, harness)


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
