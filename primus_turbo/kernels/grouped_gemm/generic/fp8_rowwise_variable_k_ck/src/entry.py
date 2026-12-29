###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""Composable Kernel's variable-K (the weight gradient) GEMM of FP8 operands with one scale per output row and per output column, with the calling convention of
dispatch/grouped_gemm/contracts/grouped_gemm_fp8_rowwise_variable_k.py. The kernels are Composable Kernel's: this calls the launcher the package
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


def _scales(a_scale_inv, b_scale_inv, m, n):
    if tuple(a_scale_inv.shape) != (m,) or tuple(b_scale_inv.shape) != (n,):
        raise ValueError(
            f"a_scale_inv is ({m},) and b_scale_inv ({n},), not {tuple(a_scale_inv.shape)} and "
            f"{tuple(b_scale_inv.shape)}"
        )


def _check(a, a_scale_inv, b, b_scale_inv, group_offs, group_lens, out, trans_c, outs):
    if a.ndim != 2 or b.ndim != 2 or out.ndim != 3:
        raise ValueError(f"a and b are 2-D and out 3-D, not {a.ndim}-D, {b.ndim}-D and {out.ndim}-D")
    _operands((a, a_scale_inv, b, b_scale_inv), out, outs)
    g = group_lens.numel()
    if a.shape[0] != b.shape[0]:
        raise ValueError(f"a and b have the same rows, not {a.shape[0]} and {b.shape[0]}")
    want = (g, b.shape[1], a.shape[1]) if trans_c else (g, a.shape[1], b.shape[1])
    if tuple(out.shape) != want:
        raise ValueError(f"out is {list(want)}, not {list(out.shape)}")
    if group_lens.dtype != torch.int64 or group_lens.ndim != 1 or group_lens.device != a.device:
        raise ValueError(
            f"group_lens is int64 [g] on {a.device}, not {group_lens.dtype} {tuple(group_lens.shape)}"
        )
    _scales(a_scale_inv, b_scale_inv, a.shape[1], b.shape[1])
    _offsets(group_offs, g, a.device)
    columns, arch = (a if trans_c else b).shape[1], _arch(a.device.index)
    if arch != "gfx942" and columns % 128:  # src/supports.py
        raise ValueError(
            f"on {arch} CK computes the variable-K FP8 GEMM right for out columns of multiples of 128, not {columns}"
        )


@functools.lru_cache(maxsize=None)
def _arch(index):
    return torch.cuda.get_device_properties(index).gcnArchName.split(":")[0]


def run(a, a_scale_inv, b, b_scale_inv, group_offs, group_lens, out, *, trans_c=False, cap_cu=0):
    """``out[i] = a[rows of i].T @ b[rows of i]``, scaled (transposed for ``trans_c``)."""
    _check(
        a, a_scale_inv, b, b_scale_inv, group_offs, group_lens, out, trans_c, (torch.bfloat16, torch.float16)
    )
    # (a.T b).T = b.T a over the same rows
    lhs, lhs_scale, rhs, rhs_scale = (
        (b, b_scale_inv, a, a_scale_inv) if trans_c else (a, a_scale_inv, b, b_scale_inv)
    )
    ops = torch.ops.primus_turbo_cpp_extension
    product = ops.ck_grouped_gemm_fp8_variable_k(
        lhs,
        rhs,
        lhs_scale,
        rhs_scale,
        group_lens,
        group_offs,
        True,
        False,
        out.dtype,
        _GRANULARITY,
        tile(_arch(a.device.index), lhs.dtype != rhs.dtype, rhs.shape[1]),
        int(cap_cu),
    )
    out.copy_(product)
