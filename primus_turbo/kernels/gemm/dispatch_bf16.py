###############################################################################
# Copyright (c) 2025, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""The bf16 / fp16 / fp32 GEMM: how a call reads in the words of the Kernel Cells' harness, the backends, and the
dispatcher that has them. ``dispatch.py`` chooses among them. A new Cell needs no change here
(``primus_turbo/kernels/gemm/README.md``)."""

import functools
from typing import Tuple

import torch

from primus_turbo.common.backend import BackendType
from primus_turbo.common.device import arch_of
from primus_turbo.kernels import _tune_store as tune_store
from primus_turbo.kernels._dispatch import BackendEntry, KernelBackend, TuneCache
from primus_turbo.kernels._dispatch_cells import (
    Call,
    CellDispatcher,
    aligned,
    dtype_name,
    meta_contiguous,
    tensor_meta,
)
from primus_turbo.kernels.gemm.dispatch_request import (
    LAYOUT,
    GEMMCells,
)

__all__ = ["CELLS", "GEMMKernelDispatcher", "request_meta"]


def request_meta(
    a, trans_a, b, trans_b, out_dtype, trans_c, inplace_add_to_out=False, out=None, **kwargs
) -> tuple:
    """The request metadata of a call (``_dispatch_cells.tensor_meta``): all that its words, the admission of its
    library and its keys read. The architecture leads, worked out from the GPU of ``a``."""
    a_meta = tensor_meta(a)
    device = a_meta[4]
    return (
        arch_of(device) if device >= 0 else "",
        a_meta,
        bool(trans_a),
        tensor_meta(b),
        bool(trans_b),
        _NAMES.get(out_dtype) or dtype_name(out_dtype),
        bool(trans_c),
        bool(inplace_add_to_out),
        tensor_meta(out) if inplace_add_to_out and out is not None else None,
    )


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
_NAMES = {dtype: dtype_name(dtype) for dtype in _PRECISION}
# _FORMS by the names of the dtypes, as the request metadata has them
_FORMS_BY_NAME = {(_NAMES[a], _NAMES[w], add): kind for (a, w, add), kind in _FORMS.items()}
_new = tuple.__new__


@functools.lru_cache(maxsize=4096)
def _calls_of(meta: tuple) -> Tuple[Call, ...]:
    """The words of a call from its request metadata alone (:func:`request_meta`); none for a call the harness has no
    words for: operands off the GPU or on two, an empty or inconsistent shape, dtypes that no precision and form name.
    """
    arch, (a_shape, a_dtype, a_stride, _, device), trans_a, b_meta, trans_b, out_dtype, trans_c, add, into = (
        meta
    )
    b_shape, b_dtype, b_stride, _, b_device = b_meta
    if device < 0 or len(a_shape) != 2 or len(b_shape) != 2 or b_device != device or a_dtype != b_dtype:
        return ()
    if add and into is None:
        return ()
    kind = _FORMS_BY_NAME.get((a_dtype, into[1] if add else out_dtype, add))
    if kind is None:
        return ()
    if trans_c:  # the same product with a plain output: (A B)^T = B^T A^T
        a_shape, a_stride, b_shape, b_stride = b_shape, b_stride, a_shape, a_stride
        trans_a, trans_b = not trans_b, not trans_a
    m, k = (a_shape[1], a_shape[0]) if trans_a else (a_shape[0], a_shape[1])
    n, b_k = (b_shape[0], b_shape[1]) if trans_b else (b_shape[1], b_shape[0])
    if b_k != k or m < 1 or n < 1 or k < 1:
        return ()
    contiguous = meta_contiguous(a_shape, a_stride) and meta_contiguous(b_shape, b_stride)
    if add:
        if into[0] != (m, n):
            return ()
        contiguous = contiguous and meta_contiguous(into[0], into[2])
    shape = (("m", m), ("n", n), ("k", k))
    # (tuple.__new__: a Call without the Python __new__ of a NamedTuple)
    return (_new(Call, (arch, LAYOUT[trans_a, trans_b], kind[0], shape, contiguous, kind[1], (), None)),)


class _GEMMCells(GEMMCells):
    harness = "gemm"

    def calls(self, _meta=None, **kwargs) -> Tuple[Call, ...]:
        """The words of a call (:func:`_calls_of`), from the metadata the dispatch worked out (``_meta``), else from the
        arguments."""
        return _calls_of(_meta if _meta is not None else request_meta(**kwargs))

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

_HIPBLASLT_SUPPORTED_DTYPES = ("float32", "float16", "bfloat16")


@functools.lru_cache(maxsize=4096)
def _hipblaslt_takes(meta: tuple) -> bool:
    """Whether hipBLASLt runs a call, from its request metadata alone (:func:`request_meta`)."""
    _, (a_shape, a_dtype, *_), _, (b_shape, b_dtype, *_), _, out_dtype, _, add, into = meta
    supported = len(a_shape) == 2 and len(b_shape) == 2
    supported &= a_dtype in _HIPBLASLT_SUPPORTED_DTYPES and a_dtype == b_dtype
    written = into[1] if add and into is not None else out_dtype
    supported &= written in (a_dtype, "float32")
    if add:
        supported &= into is not None and meta_contiguous(into[0], into[2])
    return supported


class GEMMHipBLASLtBackend(KernelBackend):
    TAKES = {"gemm": {"write": ["overwrite", "add"], "out": ["same", "fp32"]}}

    @staticmethod
    def kernel_id(**kwargs) -> str:
        return "legacy/hipblaslt"

    @staticmethod
    def can_handle(_meta=None, **kwargs) -> bool:
        return _hipblaslt_takes(_meta if _meta is not None else request_meta(**kwargs))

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
    _store = tune_store.TuneStore("gemm")

    @classmethod
    def request_meta(
        cls, a, trans_a, b, trans_b, out_dtype, trans_c, inplace_add_to_out=False, out=None, **kwargs
    ) -> tuple:
        meta = request_meta(a, trans_a, b, trans_b, out_dtype, trans_c, inplace_add_to_out, out)
        a_shape, b_shape = meta[1][0], meta[3][0]
        # two matrices over one contraction, as get_gemm_logical_shape asserts
        assert len(a_shape) == 2 and len(b_shape) == 2, (
            f"Expected both a and b to be 2D tensors, but got a.ndim={len(a_shape)}, b.ndim={len(b_shape)}"
        )
        ka, kb = a_shape[0 if trans_a else 1], b_shape[1 if trans_b else 0]
        assert ka == kb, f"GEMM K mismatch: a has K={ka}, b has K={kb}"
        return meta

    @classmethod
    def make_key(cls, _meta=None, **kwargs):
        # The request metadata: the words of a call, its admission and its keys read nothing else.
        return _meta if _meta is not None else cls.request_meta(**kwargs)

    # The tuning file (tune_store).
    @classmethod
    def _signature(cls, kwargs, restrict):
        return _signature(restrict, **kwargs)
