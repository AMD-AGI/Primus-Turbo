###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""Whether ``topk_indices`` is the closed-form band the forward would take from the shapes: one Triton launch.

A program per token loads its row and flags it when a valid slot names a row outside the token's band (window rows
t - 127 .. t, pool rows tokens + p for the tokens t >= cr * (p + 1) - 1), or when the rows it names, counted once
each (a bit per band row, OR-reduced in registers), are fewer than its valid slots (a row named twice) or than the
rows of the band (one left out). The host reads one flag: one synchronization.
"""

import torch
import triton
import triton.language as tl

WINDOW = 128


@triton.jit
def _or(a, b):
    return a | b


@triton.jit
def _popcount(x):
    x = x - ((x >> 1) & 0x55555555)
    x = (x & 0x33333333) + ((x >> 2) & 0x33333333)
    x = (x + (x >> 4)) & 0x0F0F0F0F
    return (x * 0x01010101) >> 24


@triton.jit
def _band_check_kernel(
    IDX,
    FLAG,
    T,
    stride,
    POOL,
    CR,
    K: tl.constexpr,
    KP: tl.constexpr,
    W: tl.constexpr,
    WORDS: tl.constexpr,
    HAS_POOL: tl.constexpr,
):
    t = tl.program_id(0)
    offs = tl.arange(0, KP)
    idx = tl.load(IDX + t.to(tl.int64) * stride + offs, mask=offs < K, other=-1)
    valid = idx >= 0
    col = idx - (t - (W - 1))  # the window slot of a window row
    member = valid & (col >= 0) & (col < W) & (idx < T)
    want = tl.minimum(t + 1, W)
    if HAS_POOL:
        p = idx - T
        in_pool = valid & (p >= 0) & (p < POOL) & (t >= CR * p + CR - 1)
        col = tl.where(member, col, W + p)
        member = member | in_pool
        want += tl.minimum((t + 1) // CR, POOL)
    col = tl.where(member, col, 0)
    one = tl.full([KP], 1, tl.uint32)
    distinct = 0
    for w in tl.static_range(WORDS):
        bits = tl.where(member & ((col >> 5) == w), one << (col & 31).to(tl.uint32), 0).to(tl.uint32)
        distinct += _popcount(tl.reduce(bits, 0, _or)).to(tl.int32)
    outside = tl.sum((valid & ~member).to(tl.int32), axis=0)
    count = tl.sum(valid.to(tl.int32), axis=0)
    bad = (outside > 0) | (distinct != count) | (count != want)
    tl.store(FLAG, 1, mask=bad)  # every writer writes 1: no atomics needed


def is_band(topk_indices, kv_rows, pool, cr):
    """True when every row of ``topk_indices`` [tokens, topk] (contiguous int32) names exactly its band, in any slot
    order."""
    tokens, topk = topk_indices.shape
    flag = torch.zeros(1, dtype=torch.int32, device=topk_indices.device)
    _band_check_kernel[(tokens,)](
        topk_indices,
        flag,
        tokens,
        topk_indices.stride(0),
        pool,
        max(cr, 1),
        K=topk,
        KP=triton.next_power_of_2(topk),
        W=WINDOW,
        WORDS=-(-(WINDOW + pool) // 32),
        HAS_POOL=pool > 0,
    )
    return int(flag.item()) == 0
