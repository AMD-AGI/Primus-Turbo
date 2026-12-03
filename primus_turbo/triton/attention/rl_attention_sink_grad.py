###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""Per-row terms of the sink gradient, for backwards that do not return it.

A sink is a key with value 0, so dsink_h = -sum_t exp(sink_h - lse_th) * delta_th with
delta_th = do_th . o_th. Both kernels write the per-(token, head) term in fp32; the caller sums it
over tokens in one fixed-shape reduction, so the result is deterministic.

* ``sink_grad_rows_fast_kernel`` takes o from the bf16 forward output: one read of do and o, about
  1e-3 relative error in dsink (the rounding of o, summed over every token of a head).
* ``sink_grad_rows_exact_kernel`` recomputes delta as sum_j p_j (do . v_j) over each row's keys
  (causal self-attention, optionally windowed) with fp32 p, as the dQ pass of a flash backward does:
  about the cost of a forward, dsink as accurate as the LSE.
"""

import triton
import triton.language as tl


@triton.jit
def _store_term(part_ptr, lse_ptr, sink_ptr, tokens, rows, head, delta, stride_lse0, NUM_HEADS: tl.constexpr):
    lse = tl.load(lse_ptr + tokens * stride_lse0 + head, mask=rows, other=float("inf"))
    sink = tl.load(sink_ptr + head)
    tl.store(part_ptr + tokens * NUM_HEADS + head, -tl.exp(sink - lse) * delta, mask=rows)


@triton.jit
def sink_grad_rows_fast_kernel(
    part_ptr,  # [num_tokens, num_heads] fp32
    do_ptr,
    o_ptr,
    lse_ptr,  # [num_tokens, num_heads] fp32, natural log, sink included
    sink_ptr,  # [num_heads] fp32
    num_tokens,
    stride_do0,
    stride_do1,
    stride_o0,
    stride_o1,
    stride_lse0,
    NUM_HEADS: tl.constexpr,
    HEAD_SIZE: tl.constexpr,
    HEAD_SIZE_PADDED: tl.constexpr,
    BLOCK_T: tl.constexpr,
):
    head = tl.program_id(1)
    tokens = (tl.program_id(0) * BLOCK_T + tl.arange(0, BLOCK_T)).to(tl.int64)
    offs_d = tl.arange(0, HEAD_SIZE_PADDED)
    rows = tokens < num_tokens
    mask = rows[:, None] & (offs_d < HEAD_SIZE)[None, :]
    do = tl.load(do_ptr + tokens[:, None] * stride_do0 + head * stride_do1 + offs_d[None, :], mask=mask, other=0.0)
    o = tl.load(o_ptr + tokens[:, None] * stride_o0 + head * stride_o1 + offs_d[None, :], mask=mask, other=0.0)
    delta = tl.sum(do.to(tl.float32) * o.to(tl.float32), axis=1)
    _store_term(part_ptr, lse_ptr, sink_ptr, tokens, rows, head, delta, stride_lse0, NUM_HEADS)


@triton.jit
def sink_grad_rows_exact_kernel(
    part_ptr,  # [num_tokens, num_heads] fp32
    q_ptr,
    k_ptr,
    v_ptr,
    do_ptr,
    lse_ptr,  # [num_tokens, num_heads] fp32, natural log, sink included
    sink_ptr,  # [num_heads] fp32
    cu_seqlens_ptr,  # [num_seqs + 1] int32, queries and keys alike (self-attention)
    scale,
    stride_q0,
    stride_q1,
    stride_k0,
    stride_k1,
    stride_v0,
    stride_v1,
    stride_do0,
    stride_do1,
    stride_lse0,
    NUM_HEADS: tl.constexpr,
    QUERIES_PER_KV: tl.constexpr,
    HEAD_SIZE: tl.constexpr,
    HEAD_SIZE_PADDED: tl.constexpr,
    WINDOW: tl.constexpr,  # keys a row sees, its own included; 0 = whole causal prefix
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    seq = tl.program_id(0)
    head = tl.program_id(2)
    kv_head = head // QUERIES_PER_KV
    start = tl.load(cu_seqlens_ptr + seq)
    seq_len = tl.load(cu_seqlens_ptr + seq + 1) - start
    m0 = tl.program_id(1) * BLOCK_M
    if m0 >= seq_len:
        return
    offs_m = m0 + tl.arange(0, BLOCK_M)
    offs_d = tl.arange(0, HEAD_SIZE_PADDED)
    rows = offs_m < seq_len
    row_mask = rows[:, None] & (offs_d < HEAD_SIZE)[None, :]
    tokens = start.to(tl.int64) + offs_m
    q = tl.load(q_ptr + tokens[:, None] * stride_q0 + head * stride_q1 + offs_d[None, :], mask=row_mask, other=0.0)
    do = tl.load(do_ptr + tokens[:, None] * stride_do0 + head * stride_do1 + offs_d[None, :], mask=row_mask, other=0.0)
    lse = tl.load(lse_ptr + tokens * stride_lse0 + head, mask=rows, other=float("inf"))
    delta = tl.zeros([BLOCK_M], dtype=tl.float32)
    hi = tl.minimum(m0 + BLOCK_M, seq_len)
    lo = 0
    if WINDOW > 0:
        lo = tl.maximum(m0 - WINDOW + 1, 0) // BLOCK_N * BLOCK_N
    for n0 in range(lo, hi, BLOCK_N):
        offs_n = n0 + tl.arange(0, BLOCK_N)
        cols = offs_n < seq_len
        keys = start.to(tl.int64) + offs_n
        kv_mask = cols[None, :] & (offs_d < HEAD_SIZE)[:, None]
        kT = tl.load(k_ptr + keys[None, :] * stride_k0 + kv_head * stride_k1 + offs_d[:, None], mask=kv_mask, other=0.0)
        vT = tl.load(v_ptr + keys[None, :] * stride_v0 + kv_head * stride_v1 + offs_d[:, None], mask=kv_mask, other=0.0)
        s = tl.dot(q, kT) * scale
        allowed = rows[:, None] & cols[None, :] & (offs_n[None, :] <= offs_m[:, None])
        if WINDOW > 0:
            allowed = allowed & (offs_m[:, None] - offs_n[None, :] < WINDOW)
        p = tl.where(allowed, tl.exp(s - lse[:, None]), 0.0)
        dp = tl.dot(do, vT)
        delta += tl.sum(p * dp, axis=1)
    _store_term(part_ptr, lse_ptr, sink_ptr, tokens, rows, head, delta, stride_lse0, NUM_HEADS)
