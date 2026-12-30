###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""hipBLASLt's FP8 GEMM with one scale per tensor, with the calling convention of dispatch/gemm/contracts/gemm_fp8_tensorwise.py.
The kernels are hipBLASLt's: this calls the launcher the package builds at install, which the PyTorch extension
registers."""

import functools

import torch

_TRANS = {"NT": (False, True), "NN": (False, False), "TN": (True, False)}
_FP8 = {torch.float8_e4m3fn, torch.float8_e5m2, torch.float8_e4m3fnuz, torch.float8_e5m2fnuz}


def _mnk(a, b, layout):
    trans_a, trans_b = _TRANS[layout]
    m, k = (a.shape[1], a.shape[0]) if trans_a else (a.shape[0], a.shape[1])
    n, b_k = (b.shape[0], b.shape[1]) if trans_b else (b.shape[1], b.shape[0])
    if b_k != k:
        raise ValueError(f"the operands do not agree on k: a {tuple(a.shape)}, b {tuple(b.shape)} ({layout})")
    if min(m, n, k) < 1:
        raise ValueError(f"m, n and k are at least 1, not {m}, {n} and {k}")
    return m, n, k


def _common(a, b, out, scales, layout, outs):
    if layout not in _TRANS:
        raise ValueError(f"layout {layout!r} is not one of {list(_TRANS)}")
    if a.ndim != 2 or b.ndim != 2 or out.ndim != 2:
        raise ValueError(f"a, b and out are 2-D, not {a.ndim}-D, {b.ndim}-D and {out.ndim}-D")
    if a.dtype not in _FP8 or b.dtype not in _FP8:
        raise ValueError(f"a and b are FP8, not {a.dtype} and {b.dtype}")
    if out.dtype not in outs:
        raise ValueError(f"out is one of {sorted(map(str, outs))}, not {out.dtype}")
    tensors = (a, b, out, *scales)
    if not a.is_cuda or any(t.device != a.device for t in tensors):
        raise ValueError("a, b, their scales and out are on one GPU")
    if not all(t.is_contiguous() for t in (a, b, out)):
        raise ValueError("a, b and out are contiguous")
    return _mnk(a, b, layout)


@functools.lru_cache(maxsize=None)
def _arch(index):
    return torch.cuda.get_device_properties(index).gcnArchName.split(":")[0]


def run(a, a_scale_inv, b, b_scale_inv, out, *, layout, write="overwrite"):
    """``out = (sa op(a)) @ (sb op(b))``, or added to ``out`` for ``write="add"``."""
    if write not in ("overwrite", "add"):
        raise ValueError(f"write {write!r} is not 'overwrite' or 'add'")
    # an fp32 out to overwrite is validated on gfx950 only
    fp32 = write == "add" or (a.is_cuda and _arch(a.device.index) == "gfx950")
    outs = {torch.bfloat16, torch.float16} | ({torch.float32} if fp32 else set())
    m, n, _ = _common(a, b, out, (a_scale_inv, b_scale_inv), layout, outs)
    for name, scale in (("a_scale_inv", a_scale_inv), ("b_scale_inv", b_scale_inv)):
        if scale.dtype != torch.float32 or scale.numel() != 1:
            raise ValueError(f"{name} is one float32, not {scale.dtype} {tuple(scale.shape)}")
    if tuple(out.shape) != (m, n):
        raise ValueError(f"out is [{m}, {n}], not {list(out.shape)}")
    trans_a, trans_b = _TRANS[layout]
    beta = 1.0 if write == "add" else 0.0
    torch.ops.primus_turbo_cpp_extension.hipblaslt_gemm_fp8(
        a,
        a_scale_inv.reshape(1),
        b,
        b_scale_inv.reshape(1),
        out.dtype,
        trans_a,
        trans_b,
        False,
        "TENSORWISE",
        beta,
        out,
    )
