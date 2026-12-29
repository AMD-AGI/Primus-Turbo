###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""hipBLASLt's variable-K (the weight gradient) GEMM of FP8 operands with per-tensor scales, with the calling convention of
dispatch/grouped_gemm/contracts/grouped_gemm_fp8_tensorwise_variable_k.py. The kernels are hipBLASLt's: this calls the launcher the package
builds at install, which the PyTorch extension registers."""

import torch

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


_GRANULARITY = "TENSORWISE"


def _scales(a_scale_inv, b_scale_inv, m, n):
    if a_scale_inv.numel() != 1 or b_scale_inv.numel() != 1:
        raise ValueError(
            f"a_scale_inv and b_scale_inv have one element each, not {tuple(a_scale_inv.shape)} and "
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


def run(a, a_scale_inv, b, b_scale_inv, group_offs, group_lens, out, *, write="overwrite", trans_c=False):
    """``out[i] = a[rows of i].T @ b[rows of i]``, scaled (transposed for ``trans_c``), or added to ``out`` for
    ``write="add"``. Waits for the stream to read the group lengths on the host."""
    if write not in ("overwrite", "add"):
        raise ValueError(f"write {write!r} is not 'overwrite' or 'add'")
    outs = (torch.bfloat16, torch.float16, torch.float32)
    _check(a, a_scale_inv, b, b_scale_inv, group_offs, group_lens, out, trans_c, outs)
    a, b, group_offs = _without_padding(a, b, group_offs, group_lens)
    # (a.T b).T = b.T a over the same rows
    lhs, lhs_scale, rhs, rhs_scale = (
        (b, b_scale_inv, a, a_scale_inv) if trans_c else (a, a_scale_inv, b, b_scale_inv)
    )
    beta = 1.0 if write == "add" else 0.0
    # the launcher asks for a 16-bit dtype of its own result; given out, it writes out's
    dtype = torch.bfloat16 if out.dtype == torch.float32 else out.dtype
    ops = torch.ops.primus_turbo_cpp_extension
    ops.hipblaslt_grouped_gemm_fp8(
        lhs,
        rhs,
        lhs_scale,
        rhs_scale,
        group_lens,
        group_offs,
        True,
        False,
        dtype,
        _GRANULARITY,
        True,
        beta,
        out,
    )


def _without_padding(a, b, group_offs, group_lens):
    """The operands with the rows of each group next to each other: hipBLASLt takes a group to start where the one before it ends, and the harness lets ``group_offs`` leave
    padding rows between groups. The offsets are read on the host; the rows are gathered only where there is
    padding."""
    offs, lens = group_offs.tolist(), group_lens.tolist()
    if all(offs[i] + lens[i] == offs[i + 1] for i in range(len(lens))):
        return a, b, group_offs
    rows = torch.cat([torch.arange(o, o + n, device=a.device) for o, n in zip(offs, lens)])
    tight = torch.zeros(len(lens) + 1, dtype=torch.int64, device=a.device)
    tight[1:] = torch.cumsum(group_lens, 0)
    gather = lambda t: t.view(torch.uint8).index_select(0, rows).view(t.dtype)  # noqa: E731
    return gather(a), gather(b), tight
