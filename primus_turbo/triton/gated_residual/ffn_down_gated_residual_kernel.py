###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""Triton kernels of the gated-residual FFN down-projection op (``ffn_down_gated_residual``): the fused residual add, the dy / column-sum
kernel and the deterministic per-batch reductions (see ``primus_turbo.pytorch.ops.gated_residual`` for the math)."""

import triton
import triton.language as tl


@triton.jit
def ffn_down_residual_kernel(res_ptr, y_ptr, gate_ptr, out_ptr, S, D, BLOCK: tl.constexpr):
    # grid (rows, cdiv(D, BLOCK)): program (row, c) owns channels [c * BLOCK, (c + 1) * BLOCK) of one contiguous row
    row = tl.program_id(0)
    b = row // S
    offs = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    m = offs < D
    base = row.to(tl.int64) * D
    r = tl.load(res_ptr + base + offs, mask=m, other=0.0).to(tl.float32)
    y = tl.load(y_ptr + base + offs, mask=m, other=0.0).to(tl.float32)
    g = tl.load(gate_ptr + b * D + offs, mask=m, other=0.0)
    tl.store(out_ptr + base + offs, (r + y * g).to(tl.bfloat16), mask=m)


@triton.jit
def ffn_down_dy_kernel(
    g_ptr, gate_ptr, dy_ptr, sg_ptr, sdy_ptr, S, D, NSB, BR: tl.constexpr, BD: tl.constexpr
):
    pid_s = tl.program_id(0)
    b = tl.program_id(1)
    pid_c = tl.program_id(2)
    rows = pid_s * BR + tl.arange(0, BR)
    cols = pid_c * BD + tl.arange(0, BD)
    rm = rows < S
    cm = cols < D
    m = rm[:, None] & cm[None, :]
    offs = (b * S + rows).to(tl.int64)[:, None] * D + cols[None, :]
    g = tl.load(g_ptr + offs, mask=m, other=0.0).to(tl.float32)
    gate = tl.load(gate_ptr + b * D + cols, mask=cm, other=0.0)
    dy = (g * gate[None, :]).to(tl.bfloat16)
    tl.store(dy_ptr + offs, dy, mask=m)
    part = (b * NSB + pid_s).to(tl.int64) * D + cols
    tl.store(sg_ptr + part, tl.sum(g, axis=0), mask=cm)
    tl.store(sdy_ptr + part, tl.sum(dy.to(tl.float32), axis=0), mask=cm)


@triton.jit
def ffn_down_reduce_kernel(
    p_ptr, w_ptr, gate_ptr, dw_ptr, dgate_ptr, B: tl.constexpr, D, Fdim, BLOCK_K: tl.constexpr
):
    # one output channel (row of W / dW) per program; the whole row (BLOCK_K >= F) lives in registers, every
    # batch element's P_b row is read once, and nothing is accumulated with atomics (deterministic)
    c = tl.program_id(0)
    offs = tl.arange(0, BLOCK_K)
    m = offs < Fdim
    w = tl.load(w_ptr + c.to(tl.int64) * Fdim + offs, mask=m, other=0.0).to(tl.float32)
    acc = tl.zeros([BLOCK_K], dtype=tl.float32)
    for b in tl.static_range(B):
        p = tl.load(p_ptr + (b * D + c).to(tl.int64) * Fdim + offs, mask=m, other=0.0)
        acc += tl.load(gate_ptr + b * D + c) * p
        tl.store(dgate_ptr + b * D + c, tl.sum(w * p, axis=0))
    tl.store(dw_ptr + c.to(tl.int64) * Fdim + offs, acc.to(tl.bfloat16), mask=m)


@triton.jit
def ffn_down_reduce_acc_kernel(
    p_ptr,
    w_ptr,
    gate_ptr,
    dwacc_ptr,
    dgate_ptr,
    B: tl.constexpr,
    D,
    Fdim,
    FIRST: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    # like _reduce_kernel but dW accumulates in an fp32 buffer across batch chunks (first chunk initialises it)
    c = tl.program_id(0)
    offs = tl.arange(0, BLOCK_K)
    m = offs < Fdim
    w = tl.load(w_ptr + c.to(tl.int64) * Fdim + offs, mask=m, other=0.0).to(tl.float32)
    base = c.to(tl.int64) * Fdim + offs
    if FIRST:
        acc = tl.zeros([BLOCK_K], dtype=tl.float32)
    else:
        acc = tl.load(dwacc_ptr + base, mask=m, other=0.0)
    for b in tl.static_range(B):
        p = tl.load(p_ptr + (b * D + c).to(tl.int64) * Fdim + offs, mask=m, other=0.0).to(tl.float32)
        acc += tl.load(gate_ptr + b * D + c) * p
        tl.store(dgate_ptr + b * D + c, tl.sum(w * p, axis=0))
    tl.store(dwacc_ptr + base, acc, mask=m)
