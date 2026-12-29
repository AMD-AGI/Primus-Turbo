###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""Composable Kernel's grouped-M GEMM of FP8 operands with one scale per output row and per output column, with the calling convention of
dispatch/grouped_gemm/contracts/grouped_gemm_fp8_rowwise.py. The kernels are Composable Kernel's: this calls the launcher the package
builds at install, which the PyTorch extension registers."""

import functools

import torch

from .tiles import tile

_FP8 = (torch.float8_e4m3fn, torch.float8_e5m2, torch.float8_e4m3fnuz, torch.float8_e5m2fnuz)


def _offsets(group_offs, g, device):
    if group_offs.dtype != torch.int64 or tuple(group_offs.shape) != (g + 1,) or group_offs.device != device:
        raise ValueError(
            f"group_offs is int64 [{g + 1}] on {device}, not {group_offs.dtype} {tuple(group_offs.shape)}"
        )


def _operands(tensors, out, outs):
    a, b = tensors[0], tensors[2]
    if a.dtype not in _FP8 or b.dtype not in _FP8:
        raise ValueError(f"a and b are FP8, not {a.dtype} and {b.dtype}")
    if out.dtype not in outs:
        raise ValueError(f"out is one of {[str(d) for d in outs]}, not {out.dtype}")
    if not a.is_cuda or any(t.device != a.device for t in (*tensors, out)):
        raise ValueError("the operands, their scales and out are on one GPU")
    if not all(t.is_contiguous() for t in (*tensors, out)):
        raise ValueError("the operands, their scales and out are contiguous")
    if any(t.dtype != torch.float32 for t in (tensors[1], tensors[3])):
        raise ValueError(f"the scales are float32, not {tensors[1].dtype} and {tensors[3].dtype}")


_GRANULARITY = "ROWWISE"


def _scales(a_scale_inv, b_scale_inv, g, m, n):
    if tuple(a_scale_inv.shape) != (m,) or tuple(b_scale_inv.shape) != (g, n):
        raise ValueError(
            f"a_scale_inv is ({m},) and b_scale_inv ({g}, {n}), not {tuple(a_scale_inv.shape)} and "
            f"{tuple(b_scale_inv.shape)}"
        )


def _check(a, a_scale_inv, b, b_scale_inv, group_offs, out, layout, outs):
    if layout not in ("NT", "NN"):
        raise ValueError(f"layout {layout!r} is not NT or NN")
    if a.ndim != 2 or b.ndim != 3 or out.ndim != 2:
        raise ValueError(f"a is 2-D, b 3-D and out 2-D, not {a.ndim}-D, {b.ndim}-D and {out.ndim}-D")
    _operands((a, a_scale_inv, b, b_scale_inv), out, outs)
    g, n, k = (b.shape[0], b.shape[1], b.shape[2]) if layout == "NT" else (b.shape[0], b.shape[2], b.shape[1])
    if a.shape[1] != k or tuple(out.shape) != (a.shape[0], n):
        raise ValueError(
            f"a [m, {k}] and out [m, {n}] for b {tuple(b.shape)} ({layout}), not {tuple(a.shape)}, {tuple(out.shape)}"
        )
    _scales(a_scale_inv, b_scale_inv, g, a.shape[0], n)
    _offsets(group_offs, g, a.device)
    arch = _arch(a.device.index)
    if arch != "gfx942" and (n % 128 or k % 128):  # src/supports.py
        raise ValueError(
            f"on {arch} CK computes the grouped FP8 GEMM right for n and k multiples of 128, not {n}, {k}"
        )


@functools.lru_cache(maxsize=None)
def _arch(index):
    return torch.cuda.get_device_properties(index).gcnArchName.split(":")[0]


def run(a, a_scale_inv, b, b_scale_inv, group_offs, out, *, layout, cap_cu=0):
    """``out[rows of i] = a[rows of i] @ op(b[i])``, scaled."""
    _check(a, a_scale_inv, b, b_scale_inv, group_offs, out, layout, (torch.bfloat16, torch.float16))
    lens = group_offs[1:] - group_offs[:-1]
    ops = torch.ops.primus_turbo_cpp_extension
    product = ops.ck_grouped_gemm_fp8(
        a,
        b,
        a_scale_inv,
        b_scale_inv,
        lens,
        group_offs,
        False,
        layout == "NT",
        out.dtype,
        _GRANULARITY,
        tile(_arch(a.device.index), a.dtype != b.dtype, out.shape[1]),
        int(cap_cu),
    )
    out.copy_(product)
