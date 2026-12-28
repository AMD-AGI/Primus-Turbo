###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""The contract of the bf16 / fp16 / fp32 dense GEMM (the harness ``kernels/gemm/_harness/gemm.py``) as the dispatch
reads a call: its request metadata, and the words of a call from the metadata alone. A call that is no product of two
matrices raises (``get_gemm_logical_shape``). Importing it touches no GPU."""

import functools
from typing import Tuple

import torch

from primus_turbo.common.device import arch_of
from primus_turbo.kernels._request import Call, dtype_name, meta_contiguous, tensor_meta

__all__ = ["LAYOUT", "get_gemm_logical_shape", "request_meta"]

# (trans_a, trans_b) -> the layout as the harnesses of the Kernel Cells name it
LAYOUT = {(False, True): "NT", (False, False): "NN", (True, False): "TN", (True, True): "TT"}


def get_gemm_logical_shape(
    a: torch.Tensor, b: torch.Tensor, trans_a: bool, trans_b: bool
) -> tuple[int, int, int]:
    """``(M, N, K)`` of ``op(a) @ op(b)``."""
    assert a.ndim == 2 and b.ndim == 2, (
        f"Expected both a and b to be 2D tensors, but got a.ndim={a.ndim}, b.ndim={b.ndim}"
    )
    m, ka = (a.shape[1], a.shape[0]) if trans_a else (a.shape[0], a.shape[1])
    n, kb = (b.shape[0], b.shape[1]) if trans_b else (b.shape[1], b.shape[0])
    assert ka == kb, f"GEMM K mismatch: a has K={ka}, b has K={kb}"
    return m, n, ka


def request_meta(
    a, trans_a, b, trans_b, out_dtype, trans_c, inplace_add_to_out=False, out=None, **kwargs
) -> tuple:
    """The request metadata of a call (``kernels._request.tensor_meta``): all that its words, the admission of its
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
