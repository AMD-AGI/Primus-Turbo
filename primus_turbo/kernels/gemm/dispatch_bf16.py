###############################################################################
# Copyright (c) 2025, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""The bf16 / fp16 / fp32 GEMM: how a call reads in the words of the Kernel Cells' harness, the backends, and the
dispatcher that has them. ``dispatch.py`` chooses among them. A new Cell needs no change here
(``primus_turbo/kernels/gemm/README.md``)."""

from typing import Tuple

import torch

from primus_turbo.common.backend import BackendType
from primus_turbo.common.device import arch_of
from primus_turbo.kernels import _tune_store as tune_store
from primus_turbo.kernels._dispatch import BackendEntry, KernelBackend, TuneCache
from primus_turbo.kernels._dispatch_cells import Call, CellDispatcher, aligned, dtype_name
from primus_turbo.kernels.gemm.dispatch_request import (
    LAYOUT,
    GEMMCells,
    get_gemm_logical_shape,
    tune_key,
)

__all__ = ["CELLS", "GEMMKernelDispatcher"]

# ---- a call in the words of the harness (kernels/gemm/_harness/gemm.py) ----

_PRECISION = {torch.bfloat16: "bf16", torch.float16: "fp16", torch.float32: "fp32"}


def _exchanged(a, trans_a, b, trans_b, trans_c):
    """The operands of the same product with a plain output: ``(A B)^T = B^T A^T``."""
    return (b, a, not trans_b, not trans_a) if trans_c else (a, b, trans_a, trans_b)


def _forms():
    """``{(dtype of the operands, dtype written, whether it is added): (precision, form)}``: what the harness has words
    for. ``out`` is ``same``, ``fp32``, or the ``other16`` of bf16 and fp16."""
    found = {}
    for operand, precision in _PRECISION.items():
        for written, name in _PRECISION.items():
            out = "same" if written == operand else "fp32" if name == "fp32" else "other16"
            if operand == torch.float32 and out != "same":
                continue  # fp32 operands have no other output
            for add in (False, True):
                form = (("write", "add"),) if add else ()
                found[operand, written, add] = precision, form + ((("out", out),) if out != "same" else ())
    return found


_FORMS = _forms()
_new = tuple.__new__


class _GEMMCells(GEMMCells):
    harness = "gemm"

    def calls(
        self, a, trans_a, b, trans_b, out_dtype, trans_c, inplace_add_to_out=False, out=None, **kwargs
    ) -> Tuple[Call, ...]:
        """None for a call the harness has no words for: operands off the GPU, an empty or inconsistent shape, dtypes
        that no precision and form name."""
        # Every call of the GEMM passes here: written for the time of the host (one read of each tensor attribute).
        device = a.get_device()
        if device < 0 or a.ndim != 2 or b.ndim != 2 or b.get_device() != device or a.dtype != b.dtype:
            return ()
        kind = _FORMS.get((a.dtype, out.dtype if inplace_add_to_out else out_dtype, inplace_add_to_out))
        if kind is None:
            return ()
        if trans_c:  # the same product with a plain output: (A B)^T = B^T A^T
            a, b, trans_a, trans_b = b, a, not trans_b, not trans_a
        a_shape, b_shape = a.shape, b.shape
        m, k = (a_shape[1], a_shape[0]) if trans_a else (a_shape[0], a_shape[1])
        n, b_k = (b_shape[0], b_shape[1]) if trans_b else (b_shape[1], b_shape[0])
        if b_k != k or m < 1 or n < 1 or k < 1:
            return ()
        contiguous = a.is_contiguous() and b.is_contiguous()
        if inplace_add_to_out:
            if out.shape != (m, n):
                return ()
            contiguous = contiguous and out.is_contiguous()
        shape = (("m", m), ("n", n), ("k", k))
        # (tuple.__new__: a Call without the Python __new__ of a NamedTuple)
        return (
            _new(
                Call,
                (arch_of(device), LAYOUT[trans_a, trans_b], kind[0], shape, contiguous, kind[1], (), None),
            ),
        )

    def why_no_call(self, cell, a, b, out_dtype, inplace_add_to_out=False, out=None, **kwargs) -> str:
        if a.ndim != 2 or b.ndim != 2:
            return f"the operands are not 2-D ({a.ndim}-D and {b.ndim}-D)"
        if not a.is_cuda or not b.is_cuda or a.device != b.device:
            return "the operands are not on one GPU"
        if a.dtype not in _PRECISION or b.dtype != a.dtype:
            return f"it takes {cell.precisions}, the operands are {dtype_name(a.dtype)} and {dtype_name(b.dtype)}"
        written = out.dtype if inplace_add_to_out else out_dtype
        if (a.dtype, written, inplace_add_to_out) not in _FORMS:
            return f"it does not write {dtype_name(written)} from {dtype_name(a.dtype)} operands"
        return "the shapes of the operands and of the output do not agree"

    def run(
        self,
        entry,
        call,
        a,
        trans_a,
        b,
        trans_b,
        out_dtype,
        trans_c,
        inplace_add_to_out=False,
        out=None,
        **kwargs,
    ):
        a, b, _, _ = _exchanged(a, trans_a, b, trans_b, trans_c)
        if inplace_add_to_out:
            entry(a, b, out, write="add")
            return out
        (_, m), (_, n), _ = call.shape
        out = torch.empty((m, n), dtype=out_dtype, device=a.device)
        entry(a, b, out)
        return out


CELLS = _GEMMCells()


# ---- the backends: what each technology runs outside its Cells, or for the calls the harness has no words for ----

_COMMON_SUPPORTED_DTYPES = (torch.float16, torch.bfloat16)
_HIPBLASLT_SUPPORTED_DTYPES = (torch.float32, torch.float16, torch.bfloat16)


class GEMMHipBLASLtBackend(KernelBackend):
    @staticmethod
    def kernel_id(**kwargs) -> str:
        return "legacy/hipblaslt"

    @staticmethod
    def can_handle(
        a: torch.Tensor,
        trans_a: bool,
        b: torch.Tensor,
        trans_b: bool,
        out_dtype: torch.dtype,
        trans_c: bool,
        inplace_add_to_out: bool = False,
        out: torch.Tensor | None = None,
        **kwargs,
    ) -> bool:
        supported = True
        supported &= a.ndim == 2 and b.ndim == 2
        supported &= a.dtype in _HIPBLASLT_SUPPORTED_DTYPES and a.dtype == b.dtype

        d_dtype = out.dtype if (inplace_add_to_out and out is not None) else out_dtype
        supported &= d_dtype == a.dtype or d_dtype == torch.float32

        if inplace_add_to_out:
            supported &= out is not None and out.is_contiguous()

        return supported

    @staticmethod
    def execute(
        a: torch.Tensor,
        trans_a: bool,
        b: torch.Tensor,
        trans_b: bool,
        out_dtype: torch.dtype,
        trans_c: bool,
        inplace_add_to_out: bool = False,
        out: torch.Tensor | None = None,
        **kwargs,
    ) -> torch.Tensor:
        beta = 1.0 if inplace_add_to_out else 0.0
        return torch.ops.primus_turbo_cpp_extension.hipblaslt_gemm(
            a, b, out_dtype, trans_a, trans_b, trans_c, beta, out
        )


_GEMM_BACKENDS = {
    # Each backend offers the Kernel Cells of its technology before its own kernel (see kernels/_dispatch_cells.py). Outside
    # auto-tune, Cells are off unless PRIMUS_TURBO_KERNEL_CELLS turns them on; a backend then runs the class it wraps, or
    # without one the Cell that defaults/<arch>.py names for it.
    BackendType.HIPBLASLT: BackendEntry(CELLS.backend("hipblaslt", GEMMHipBLASLtBackend)),
    BackendType.TRITON: BackendEntry(CELLS.backend("triton")),
    BackendType.FLYDSL: BackendEntry(CELLS.backend("flydsl")),
    # Cells only: with neither auto-tune nor the switch it handles nothing. Last: the fallback order above is unchanged.
    BackendType.HIPKITTENS: BackendEntry(CELLS.backend("hipkittens")),
}


def _signature(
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
    transpositions) and :func:`~.request.tune_key` (architecture, strides, alignment, accumulation and the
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


class GEMMKernelDispatcher(CellDispatcher):
    """The bf16 / fp16 / fp32 GEMM. Auto-tune times every implementation that takes a call, the Kernel
    Cells included (``_dispatch_cells.tune_selection``), keeps the winner in this process and in the tuning
    file (``tune_store``, ``PRIMUS_TURBO_AUTOTUNE_CACHE``), and with a backend pinned times that
    backend's implementations alone."""

    _cells = CELLS
    _backends = _GEMM_BACKENDS
    _cache = TuneCache(1024)
    _chosen: dict = {}  # dispatch.py: the choice of each kind of call without auto-tune
    _store = tune_store.TuneStore("gemm")

    @classmethod
    def make_key(cls, a, b, trans_a, trans_b, out_dtype, trans_c, **kwargs):
        M, N, Ka = get_gemm_logical_shape(a, b, trans_a, trans_b)
        # A Cell may take a call of this shape and not another one of it, and not every kernel accumulates into
        # ``out``: the key has the rest of what decides that (tune_key).
        return (M, N, Ka, a.dtype, b.dtype, out_dtype, trans_a, trans_b, trans_c) + tune_key(a, b, **kwargs)

    # The tuning file (tune_store).
    @classmethod
    def _signature(cls, kwargs, restrict):
        return _signature(restrict, **kwargs)
