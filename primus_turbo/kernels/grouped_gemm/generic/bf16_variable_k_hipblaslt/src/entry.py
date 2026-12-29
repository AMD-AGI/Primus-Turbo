###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""hipBLASLt's variable-K GEMM (the weight gradient) of bf16 and fp16 operands (one GEMM per group), with the calling convention of
dispatch/grouped_gemm/contracts/grouped_gemm_variable_k.py. The kernels are hipBLASLt's: this calls the launcher the package builds at install,
which the PyTorch extension registers."""

import torch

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


def run(a, b, group_offs, group_lens, out, *, write="overwrite", trans_c=False):
    """``out[i] = a[rows of i].T @ b[rows of i]`` (transposed for ``trans_c``), or added to ``out`` for ``write="add"``.
    Waits for the stream to read the group lengths on the host."""
    if write not in ("overwrite", "add"):
        raise ValueError(f"write {write!r} is not 'overwrite' or 'add'")
    _check(a, b, group_offs, group_lens, out, trans_c, (a.dtype, torch.float32))
    a, b, group_offs = _without_padding(a, b, group_offs, group_lens)
    lhs, rhs = (b, a) if trans_c else (a, b)  # (a.T b).T = b.T a over the same rows
    beta = 1.0 if write == "add" else 0.0
    ops = torch.ops.primus_turbo_cpp_extension
    ops.hipblaslt_grouped_gemm(lhs, rhs, group_lens, group_offs, True, False, True, beta, out)


def _without_padding(a, b, group_offs, group_lens):
    """The operands with the rows of each group next to each other: hipBLASLt takes a group to start where the one
    before it ends, and the harness lets ``group_offs`` leave padding rows between groups. The launcher reads the
    lengths on the host anyway, so the offsets are read too; the rows are gathered only where there is padding."""
    offs, lens = group_offs.tolist(), group_lens.tolist()
    if all(offs[i] + lens[i] == offs[i + 1] for i in range(len(lens))):
        return a, b, group_offs
    rows = torch.cat([torch.arange(o, o + n, device=a.device) for o, n in zip(offs, lens)])
    tight = torch.zeros(len(lens) + 1, dtype=torch.int64, device=a.device)
    tight[1:] = torch.cumsum(group_lens, 0)
    return a.index_select(0, rows), b.index_select(0, rows), tight
