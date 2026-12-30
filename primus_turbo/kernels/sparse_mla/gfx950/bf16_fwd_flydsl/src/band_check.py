###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""Whether ``topk_indices`` is the closed-form band the forward would take from the shapes: one Triton launch.

A program per token loads its row and flags it when a valid slot names a row outside the token's band (window rows
t - 127 .. t, pool rows tokens + p for the tokens t >= cr * (p + 1) - 1), when two valid slots name the same row,
or when the row names fewer rows than the band has. The host reads one flag: one synchronization.
"""

import torch
import triton
import triton.language as tl

WINDOW = 128
MAX_TOPK = 256  # the pairwise repeat test of a row is [topk, topk] wide


@triton.jit
def _band_check_kernel(
    IDX, FLAG, T, stride, POOL, CR, K: tl.constexpr, KP: tl.constexpr, W: tl.constexpr, HAS_POOL: tl.constexpr
):
    t = tl.program_id(0)
    offs = tl.arange(0, KP)
    idx = tl.load(IDX + t.to(tl.int64) * stride + offs, mask=offs < K, other=-1)
    valid = idx >= 0
    member = (idx <= t) & (idx > t - W) & (idx < T)
    want = tl.minimum(t + 1, W)
    if HAS_POOL:
        p = idx - T
        member = member | ((p >= 0) & (p < POOL) & (t >= CR * p + CR - 1))
        want += tl.minimum((t + 1) // CR, POOL)
    outside = tl.sum((valid & ~member).to(tl.int32), axis=0)
    same = (idx[:, None] == idx[None, :]) & valid[:, None] & (offs[:, None] < offs[None, :])
    repeats = tl.sum(tl.sum(same.to(tl.int32), axis=1), axis=0)
    count = tl.sum(valid.to(tl.int32), axis=0)
    bad = (outside > 0) | (repeats > 0) | (count != want)
    tl.store(FLAG, 1, mask=bad)  # every writer writes 1: no atomics needed


def is_band(topk_indices, kv_rows, pool, cr):
    """True when every row of ``topk_indices`` [tokens, topk] (contiguous int32) names exactly its band, in any slot
    order. ``topk`` above MAX_TOPK is never taken for one (the caller then runs the index-driven kernel)."""
    tokens, topk = topk_indices.shape
    if topk > MAX_TOPK:
        return False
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
        HAS_POOL=pool > 0,
    )
    return int(flag.item()) == 0
