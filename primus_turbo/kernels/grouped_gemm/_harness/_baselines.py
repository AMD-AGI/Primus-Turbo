###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""Baselines the grouped-GEMM benchmarks share: the other backends of ``turbo.ops.grouped_gemm`` with the kernel
signatures of the harnesses, and, for MXFP8, which no other backend runs, the same product in bf16.

The backends allocate their result, so the baseline has the copy into ``out`` that the public op does not need.
"""

import torch

from primus_turbo.common.operand_format import mx


def _ops():
    return (
        torch.ops.primus_turbo_cpp_extension
    )  # registered by primus_turbo.pytorch, which the benchmark imports


_last = (None, None)  # the offsets of the last call and their lengths


def _lens(offs):
    """The group lengths, computed: the hipBLASLt backend reads them on the host as they are at the call, and
    the public op gives it lengths that are there. Once per ``offs``, so it is not in the time of a call."""
    global _last
    if _last[0] is not offs:
        lens = offs.diff()
        torch.cuda.synchronize()
        _last = (offs, lens)
    return _last[1]


def ck(trans_b):
    """Composable Kernel, grouped-M (``grouped_gemm``). Not on gfx1250, which CK has no kernels for."""

    def run(a, b, offs, out):
        out.copy_(_ops().ck_grouped_gemm(a, b, _lens(offs), offs, False, trans_b, 0, False, None, 0))

    return run


def hipblaslt(trans_b):
    """hipBLASLt, one call per group, which reads the lengths on the host (``grouped_gemm``)."""

    def run(a, b, offs, out):
        out.copy_(_ops().hipblaslt_grouped_gemm(a, b, _lens(offs), offs, False, trans_b, False))

    return run


def ck_variable_k(a, b, offs, lens, out):
    """Composable Kernel (``grouped_gemm_variable_k``)."""
    out.copy_(_ops().ck_grouped_gemm_variable_k(a, b, lens, offs, True, False, 0, False, None, 0))


def hipblaslt_variable_k(a, b, offs, lens, out):
    """hipBLASLt, one call per group (``grouped_gemm_variable_k``)."""
    out.copy_(_ops().hipblaslt_grouped_gemm(a, b, lens, offs, True, False, False, 0.0, None))


_bf16 = {}  # the operands of the last call: (their addresses and shapes, their bf16 values, offsets on the host)


def _row_major(codes, scales, operand_format):
    *groups, rows, k = codes.shape
    if operand_format == mx.B_K_BLOCKED and groups:
        return mx.unpack_k_blocked(codes), scales
    if operand_format != mx.BLOCK16:
        return codes, scales
    flat = mx.unpack_codes(codes.reshape(-1, k)).view(codes.shape)
    whole = scales.reshape(-1, *scales.shape[-3:])
    return flat, mx.unpack_scales(whole, flat[..., 0].numel()).view(*groups, rows, -1)


def _operands_bf16(a, a_scale, b, b_scale, *tables, operand_format=mx.ROW_MAJOR):
    of = [(t.data_ptr(), t.shape) for t in (a, b, *tables)] + [operand_format]
    if _bf16.get("of") != of:
        x, y = (
            (t.float() * s.float().repeat_interleave(32, dim=-1)).to(torch.bfloat16)
            for t, s in (_row_major(a, a_scale, operand_format), _row_major(b, b_scale, operand_format))
        )
        _bf16.update(of=of, ab=(x, y, *(t.tolist() for t in tables)))
    return _bf16["ab"]


def reset():
    """Forget the operands of the last call; a benchmark with an MXFP8 baseline exports this."""
    _bf16.clear()


def torch_bf16_mxfp8(a, a_scale, b, b_scale, offs, offs_out, out, *, operand_format=mx.ROW_MAJOR, cap_cu=0):
    """One torch.matmul per group on the dequantized operands (``grouped_gemm_mxfp8``), whose conversion to row-major
    bf16 and offsets on the host it is given for free. It takes no limit of CUs."""
    x, y, starts, rows = _operands_bf16(a, a_scale, b, b_scale, offs, offs_out, operand_format=operand_format)
    for i in range(b.shape[0]):
        lo, hi = rows[i], rows[i + 1]
        if hi > lo:
            out[lo:hi] = x[starts[i] : starts[i] + hi - lo] @ y[i].T


def torch_bf16_mxfp8_variable_k(
    a, a_scale, b, b_scale, offs, out, *, operand_format=mx.ROW_MAJOR, write="overwrite"
):
    """``torch_bf16_mxfp8`` for ``grouped_gemm_mxfp8_variable_k``."""
    x, y, starts = _operands_bf16(a, a_scale, b, b_scale, offs, operand_format=operand_format)
    for i in range(out.shape[0]):
        lo, hi = starts[i], starts[i + 1]
        product = x[:, lo:hi] @ y[:, lo:hi].T if hi > lo else torch.zeros_like(out[i])
        out[i] = out[i] + product if write == "add" else product
