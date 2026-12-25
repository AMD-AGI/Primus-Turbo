###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""The bf16 / fp16 / fp32 GEMM in the words of its harness (``gemm/_harness/gemm.py``), for its Kernel Cells. How
Cells are selected, timed, pinned and run is the same for every operator: ``primus_turbo/kernels/_dispatch_cells.py``."""

from typing import Tuple

import torch

from primus_turbo.common.device import arch_of
from primus_turbo.kernels._dispatch_cells import Call, Cells, aligned, dtype_name

__all__ = ["CELLS", "signature", "tune_key"]

_PRECISION = {torch.bfloat16: "bf16", torch.float16: "fp16", torch.float32: "fp32"}
_LAYOUT = {(False, True): "NT", (False, False): "NN", (True, False): "TN"}


def _exchanged(a, trans_a, b, trans_b, trans_c):
    """The operands of the same product with a plain output: ``(A B)^T = B^T A^T``."""
    return (b, a, not trans_b, not trans_a) if trans_c else (a, b, trans_a, trans_b)


class _GEMMCells(Cells):
    operator = harness = "gemm"

    def calls(
        self, a, trans_a, b, trans_b, out_dtype, trans_c, inplace_add_to_out=False, **kwargs
    ) -> Tuple[Call, ...]:
        """None for a call the harness has no words for: accumulation into ``out``, operands off the GPU, an empty or
        inconsistent shape, a dtype or a transposition no layout names."""
        if inplace_add_to_out or a.ndim != 2 or b.ndim != 2 or not a.is_cuda:
            return ()
        if a.dtype not in _PRECISION or b.dtype != a.dtype or out_dtype != a.dtype:
            return ()
        a, b, trans_a, trans_b = _exchanged(a, trans_a, b, trans_b, trans_c)
        layout = _LAYOUT.get((trans_a, trans_b))
        if layout is None:
            return ()
        m, k = (a.shape[1], a.shape[0]) if trans_a else (a.shape[0], a.shape[1])
        n, b_k = (b.shape[0], b.shape[1]) if trans_b else (b.shape[1], b.shape[0])
        if b_k != k or min(m, n, k) < 1:
            return ()
        shape = (("m", m), ("n", n), ("k", k))
        contiguous = a.is_contiguous() and b.is_contiguous()
        return (Call(arch_of(a.device.index), layout, _PRECISION[a.dtype], shape, contiguous),)

    def why_no_call(self, cell, a, b, out_dtype, inplace_add_to_out=False, **kwargs) -> str:
        if inplace_add_to_out:
            return (
                "it does not accumulate into an existing output (the fused weight gradient, "
                "fuse_bgrad_accum_pattern); turn the fusion off, or pin a backend"
            )
        if a.ndim != 2 or b.ndim != 2:
            return f"the operands are not 2-D ({a.ndim}-D and {b.ndim}-D)"
        if not a.is_cuda or not b.is_cuda or a.device != b.device:
            return "the operands are not on one GPU"
        if a.dtype not in _PRECISION or b.dtype != a.dtype:
            return f"it takes {cell.precisions}, the operands are {dtype_name(a.dtype)} and {dtype_name(b.dtype)}"
        if out_dtype != a.dtype:
            return f"it writes the operands' precision ({dtype_name(a.dtype)}), not {dtype_name(out_dtype)}"
        return (
            "the transpositions name no GEMM layout (NT, NN, TN), or the shapes of the operands do not agree"
        )

    def run(self, entry, call, a, trans_a, b, trans_b, trans_c, **kwargs):
        a, b, _, _ = _exchanged(a, trans_a, b, trans_b, trans_c)
        shape = dict(call.shape)
        out = torch.empty((shape["m"], shape["n"]), dtype=a.dtype, device=a.device)
        entry(a, b, out)
        return out


CELLS = _GEMMCells()


def tune_key(a, b, inplace_add_to_out=False, out=None, **kwargs) -> tuple:
    """What the dispatcher's own key (shape, dtypes, transpositions) leaves out and which
    implementation can run a call, or is the fastest, depends on: the architecture, the strides and
    alignment of the operands, and accumulation into ``out`` with its dtype and strides."""
    into = (out.dtype, tuple(out.stride()), aligned(out)) if inplace_add_to_out and out is not None else None
    return (
        arch_of(a.device.index) if a.is_cuda else "",
        tuple(a.stride()),
        tuple(b.stride()),
        aligned(a),
        aligned(b),
        bool(inplace_add_to_out),
        into,
    )


def signature(
    restrict,
    a,
    trans_a,
    b,
    trans_b,
    out_dtype,
    trans_c,
    inplace_add_to_out=False,
    out=None,
    **kwargs,
) -> dict:
    """The record key of a call in the tuning file: the dispatcher's key (shape, dtypes,
    transpositions) and :func:`tune_key` (architecture, strides, alignment, accumulation and the
    output it accumulates into), with the backend the user pinned (``restrict``), as JSON values."""
    m = a.shape[1] if trans_a else a.shape[0]
    k = a.shape[0] if trans_a else a.shape[1]
    n = b.shape[0] if trans_b else b.shape[1]
    into = None
    if inplace_add_to_out and out is not None:
        into = {"dtype": dtype_name(out.dtype), "stride": list(out.stride()), "aligned": aligned(out)}
    return {
        "m": m,
        "n": n,
        "k": k,
        "a_dtype": dtype_name(a.dtype),
        "b_dtype": dtype_name(b.dtype),
        "out_dtype": dtype_name(out_dtype),
        "trans_a": bool(trans_a),
        "trans_b": bool(trans_b),
        "trans_c": bool(trans_c),
        "arch": arch_of(a.device.index) if a.is_cuda else "",
        "a_stride": list(a.stride()),
        "b_stride": list(b.stride()),
        "a_aligned": aligned(a),
        "b_aligned": aligned(b),
        "accumulate": bool(inplace_add_to_out),
        "into": into,
        "backend": None if restrict is None else restrict.name,
    }
