###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""hipBLASLt's GEMM of bf16, fp16 and fp32 operands, with the calling convention of dispatch/gemm/contracts/gemm.py. The kernels
are hipBLASLt's: this calls the launcher the package builds at install, which the PyTorch extension registers."""

import torch

_TRANS = {"NT": (False, True), "NN": (False, False), "TN": (True, False)}
_DTYPES = (torch.bfloat16, torch.float16, torch.float32)


def _shape(a, b, layout):
    trans_a, trans_b = _TRANS[layout]
    m, k = (a.shape[1], a.shape[0]) if trans_a else (a.shape[0], a.shape[1])
    n, b_k = (b.shape[0], b.shape[1]) if trans_b else (b.shape[1], b.shape[0])
    if b_k != k:
        raise ValueError(f"the operands do not agree on k: a {tuple(a.shape)}, b {tuple(b.shape)} ({layout})")
    return m, n, k


def _check(a, b, out, layout, write):
    if layout not in _TRANS:
        raise ValueError(f"layout {layout!r} is not one of {list(_TRANS)}")
    if write not in ("overwrite", "add"):
        raise ValueError(f"write {write!r} is not 'overwrite' or 'add'")
    if a.ndim != 2 or b.ndim != 2 or out.ndim != 2:
        raise ValueError(f"a, b and out are 2-D, not {a.ndim}-D, {b.ndim}-D and {out.ndim}-D")
    if a.dtype not in _DTYPES or b.dtype != a.dtype:
        raise ValueError(f"a and b are both bfloat16, float16 or float32, not {a.dtype} and {b.dtype}")
    if out.dtype not in (a.dtype, torch.float32):
        raise ValueError(f"out is {a.dtype} or float32, not {out.dtype}")
    if not a.is_cuda or b.device != a.device or out.device != a.device:
        raise ValueError(f"a, b and out are on one GPU, not on {a.device}, {b.device} and {out.device}")
    if not (a.is_contiguous() and b.is_contiguous() and out.is_contiguous()):
        raise ValueError("a, b and out are contiguous")
    m, n, k = _shape(a, b, layout)
    if min(m, n, k) < 1:
        raise ValueError(f"m, n and k are at least 1, not {m}, {n} and {k}")
    if tuple(out.shape) != (m, n):
        raise ValueError(f"out is [{m}, {n}], not {list(out.shape)}")


def run(a, b, out, *, layout, write="overwrite"):
    """``out = op(a) @ op(b)``, or ``out += op(a) @ op(b)`` for ``write="add"``."""
    _check(a, b, out, layout, write)
    trans_a, trans_b = _TRANS[layout]
    beta = 1.0 if write == "add" else 0.0
    torch.ops.primus_turbo_cpp_extension.hipblaslt_gemm(a, b, out.dtype, trans_a, trans_b, False, beta, out)
