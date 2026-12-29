###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""Composable Kernel's variable-K GEMM (the weight gradient) of bf16 and fp16 operands, with the calling convention of
dispatch/grouped_gemm/contracts/grouped_gemm_variable_k.py. The kernels are Composable Kernel's: this calls the launcher the package builds at install,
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


def _check(a, b, group_offs, group_lens, out, trans_c, outs):
    if a.ndim != 2 or b.ndim != 2 or out.ndim != 3:
        raise ValueError(f"a and b are 2-D and out 3-D, not {a.ndim}-D, {b.ndim}-D and {out.ndim}-D")
    _operands(a, b, out)
    if out.dtype not in outs:
        raise ValueError(f"out is one of {sorted(map(str, outs))}, not {out.dtype}")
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
    _offsets(group_offs, g, a.device)


@functools.lru_cache(maxsize=None)
def _arch(index):
    return torch.cuda.get_device_properties(index).gcnArchName.split(":")[0]


def run(a, b, group_offs, group_lens, out, *, cap_cu=0):
    """``out[i] = a[rows of i].T @ b[rows of i]``."""
    _check(a, b, group_offs, group_lens, out, False, (a.dtype,))
    ops = torch.ops.primus_turbo_cpp_extension
    config = tile(_arch(a.device.index), b.shape[1])
    product = ops.ck_grouped_gemm_variable_k(a, b, group_lens, group_offs, True, False, config, int(cap_cu))
    out.copy_(product)
