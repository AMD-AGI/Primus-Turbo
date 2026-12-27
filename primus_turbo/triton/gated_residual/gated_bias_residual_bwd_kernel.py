###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""Single-pass backward of a gated residual with a bias, ``out = resid + gate[:, None] * (y + bias)``.

One program owns one batch element ``b``, one of ``NS`` slices of the sequence and a strip of ``BLOCK_C`` columns, and walks
its slice in tiles of ``BLOCK_S`` rows. Per tile it reads the output gradient ``dy`` and ``y`` once and writes ``g = gate * dy``
(the gradient of ``y``), and it keeps two fp32 column accumulators: ``sum_s dy * (y + bias)`` (the gate gradient) and
``sum_s dy`` (the bias gradient is ``sum_b gate[b] * sum_s dy[b, s]``). With ``NS == 1`` the first is the final gate gradient, in
the gate's dtype; with ``NS > 1`` both are fp32 per-slice partials, which the caller finishes in a fixed order
(``primus_turbo.triton.reduce.sample_colsum_kernel`` over the slices, ``colsum_kernel`` over the batch).

The output gradient may arrive as two pieces split along the sequence (``SPLIT``: rows ``s < T`` in ``DY0``, the rest in
``DY1``), which is what the two outputs of a Flux single-stream block hand back, so neither piece is concatenated first.

Inductor's compiled backward of the same expression writes ``g`` in one kernel and reduces the gate gradient in a second one,
reading ``dy`` twice and ``y`` once more, and a third reduction (or a column of the LayerNorm backward) forms the bias gradient.
"""

import triton
import triton.language as tl


@triton.jit
def gated_bias_residual_bwd_kernel(
    DY0,
    DY1,
    Y,
    Gate,
    Bias,
    G,
    DGate,
    DBiasP,
    S,
    T,
    H,
    stride_gate_b,
    NS,
    BLOCK_S: tl.constexpr,
    BLOCK_C: tl.constexpr,
    HAS_BIAS: tl.constexpr,
    SPLIT: tl.constexpr,
):
    b = tl.program_id(0).to(tl.int64)
    sl = tl.program_id(1)
    cols = tl.program_id(2) * BLOCK_C + tl.arange(0, BLOCK_C)
    cmask = cols < H
    gate = tl.load(Gate + b * stride_gate_b + cols, mask=cmask, other=0.0).to(tl.float32)
    if HAS_BIAS:
        bias = tl.load(Bias + cols, mask=cmask, other=0.0).to(tl.float32)
    acc_dg = tl.zeros([BLOCK_C], dtype=tl.float32)
    acc_d = tl.zeros([BLOCK_C], dtype=tl.float32)
    srange = tl.arange(0, BLOCK_S)
    chunk = tl.cdiv(tl.cdiv(S, NS), BLOCK_S) * BLOCK_S  # rows of one slice, a multiple of BLOCK_S
    for s0 in range(sl * chunk, tl.minimum(S, (sl + 1) * chunk), BLOCK_S):
        s = s0 + srange
        m = (s < S)[:, None] & cmask[None, :]
        row = b * S + s
        offs = row[:, None] * H + cols[None, :]
        y = tl.load(Y + offs, mask=m, other=0.0).to(tl.float32)
        if SPLIT:
            in0 = s < T
            r0 = b * T + s
            r1 = b * (S - T) + (s - T)
            d0 = tl.load(DY0 + r0[:, None] * H + cols[None, :], mask=m & in0[:, None], other=0.0)
            d1 = tl.load(DY1 + r1[:, None] * H + cols[None, :], mask=m & (in0 == 0)[:, None], other=0.0)
            dy = tl.where(in0[:, None], d0, d1).to(tl.float32)
        else:
            dy = tl.load(DY0 + offs, mask=m, other=0.0).to(tl.float32)
        tl.store(G + offs, (dy * gate[None, :]).to(G.dtype.element_ty), mask=m)
        if HAS_BIAS:
            y = y + bias[None, :]
        acc_dg += tl.sum(dy * y, axis=0)
        acc_d += tl.sum(dy, axis=0)
    part = b * NS + sl  # DGate is [B, H] (NS == 1) or the fp32 partials [B, NS, H]; DBiasP is [B * NS, H]
    tl.store(DGate + part * H + cols, acc_dg.to(DGate.dtype.element_ty), mask=cmask)
    if HAS_BIAS:
        tl.store(DBiasP + part * H + cols, acc_d * gate, mask=cmask)
