###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""Composable Kernel's grouped-M GEMM of bf16 and fp16 operands, with the calling convention of
dispatch/grouped_gemm/contracts/grouped_gemm.py. The kernels are Composable Kernel's: this calls the launcher the package builds at install,
which the PyTorch extension registers."""

import functools

import torch

from .tiles import tile

_DTYPES = (torch.bfloat16, torch.float16)


def _offsets(group_offs, g, device):
    if group_offs.dtype != torch.int64 or tuple(group_offs.shape) != (g + 1,) or group_offs.device != device:
        raise ValueError(
            f"group_offs is int64 [{g + 1}] on {device}, not {group_offs.dtype} {tuple(group_offs.shape)}"
        )


def _operands(a, b, out):
    if a.dtype not in _DTYPES or b.dtype != a.dtype:
        raise ValueError(f"a and b are both bfloat16 or both float16, not {a.dtype} and {b.dtype}")
    if not a.is_cuda or b.device != a.device or out.device != a.device:
        raise ValueError("a, b and out are on one GPU")
    if not (a.is_contiguous() and b.is_contiguous() and out.is_contiguous()):
        raise ValueError("a, b and out are contiguous")


def _check(a, b, group_offs, out, layout):
    if layout not in ("NT", "NN"):
        raise ValueError(f"layout {layout!r} is not NT or NN")
    if a.ndim != 2 or b.ndim != 3 or out.ndim != 2:
        raise ValueError(f"a is 2-D, b 3-D and out 2-D, not {a.ndim}-D, {b.ndim}-D and {out.ndim}-D")
    _operands(a, b, out)
    if out.dtype != a.dtype:
        raise ValueError(f"out is {a.dtype}, not {out.dtype}")
    g, n, k = (b.shape[0], b.shape[1], b.shape[2]) if layout == "NT" else (b.shape[0], b.shape[2], b.shape[1])
    if a.shape[1] != k or tuple(out.shape) != (a.shape[0], n):
        raise ValueError(
            f"a [m, {k}] and out [m, {n}] for b {tuple(b.shape)} ({layout}), not {tuple(a.shape)}, {tuple(out.shape)}"
        )
    _offsets(group_offs, g, a.device)


@functools.lru_cache(maxsize=None)
def _arch(index):
    return torch.cuda.get_device_properties(index).gcnArchName.split(":")[0]


def run(a, b, group_offs, out, *, layout, cap_cu=0):
    """``out[rows of i] = a[rows of i] @ op(b[i])``."""
    _check(a, b, group_offs, out, layout)
    lens = group_offs[1:] - group_offs[:-1]
    ops = torch.ops.primus_turbo_cpp_extension
    config = tile(_arch(a.device.index), layout, out.shape[1])
    out.copy_(ops.ck_grouped_gemm(a, b, lens, group_offs, False, layout == "NT", config, int(cap_cu)))
