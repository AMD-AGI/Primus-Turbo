###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""Copy one micro-batch's units to their places in a merged wgrad operand (``pytorch/ops/wgrad_merge.py``), and
build the plan of those places in one launch."""

import torch
import triton
import triton.language as tl

from primus_turbo.triton.utils.direct_launch import direct_launch

__all__ = ["merge_units", "build_rows_plan", "ROWS_PLAN_MAX_K"]

ROWS_PLAN_MAX_K = 8

# Units and words per program: 16 KiB of each operand, whether the units are 256-byte MX blocks or 8 / 16 KiB
# BF16 rows.
_UNITS = 64
_WORDS = 32


@direct_launch
@triton.jit
def _merge_units_kernel(
    dst,  # [A, Bd, W] int64 words
    src,  # [A, B, W]
    ends,  # [G] int64: where each expert's units end in src
    shifts,  # [G + 1] int64: unit b of expert g goes to b + shifts[g]; [G]: the units behind the last expert
    B,
    Bd,
    W,
    G,
    BU: tl.constexpr,
    BW: tl.constexpr,
    GP: tl.constexpr,
    SKIP_ODD: tl.constexpr,
):
    pid = tl.program_id(0)
    nb = tl.cdiv(B, BU)
    a = (pid // nb).to(tl.int64)
    b = (pid % nb) * BU + tl.arange(0, BU)
    mb = b < B
    g = tl.arange(0, GP)
    end = tl.where(g < G, tl.load(ends + g, mask=g < G, other=0), B)
    # the experts whose units end at or before b: b's expert, G for a unit behind the last one
    expert = tl.sum((end[None, :] <= b[:, None]).to(tl.int32), axis=1)
    if SKIP_ODD:
        # the odd runs are padding that no merged unit reads: neither read nor written
        mb = mb & (expert % 2 == 0)
    d = b + tl.load(shifts + expert, mask=mb, other=0)
    src_row = src + (a * B + b[:, None].to(tl.int64)) * W
    dst_row = dst + (a * Bd + d[:, None]) * W
    if SKIP_ODD:
        # the padded layout's longer search (2G - 1 bounds) is done once per BU units, which then move whole,
        # BW words at a time (the unpadded merge keeps one program per BU units x BW words, faster there)
        for w0 in tl.range(0, W, BW):
            w = w0 + tl.arange(0, BW)
            mask = mb[:, None] & (w < W)[None, :]
            tl.store(dst_row + w[None, :], tl.load(src_row + w[None, :], mask=mask), mask=mask)
    else:
        w = tl.program_id(1) * BW + tl.arange(0, BW)
        mask = mb[:, None] & (w < W)[None, :]
        tl.store(dst_row + w[None, :], tl.load(src_row + w[None, :], mask=mask), mask=mask)


def merge_units(
    dst: torch.Tensor, src: torch.Tensor, ends: torch.Tensor, shifts: torch.Tensor, skip_odd: bool = False
) -> None:
    """``dst[a, b + shifts[e], :] = src[a, b, :]``, e = the number of ``ends`` at or before b; with ``skip_odd``
    only for even e (the odd runs are left where they are, unread).

    ``dst [A, Bd, W]`` / ``src [A, B, W]``: contiguous int64 views; ``ends [G]`` / ``shifts [G + 1]``: contiguous
    int64, on the device.
    """
    A, B, W = src.shape
    if A == 0 or B == 0 or W == 0:
        return
    G = ends.numel()
    BW = min(_WORDS, triton.next_power_of_2(W))
    grid = (A * triton.cdiv(B, _UNITS), 1 if skip_odd else triton.cdiv(W, BW))
    _merge_units_kernel[grid](
        dst,
        src,
        ends,
        shifts,
        B,
        dst.shape[1],
        W,
        G,
        BU=_UNITS,
        BW=BW,
        GP=triton.next_power_of_2(G),
        SKIP_ODD=skip_odd,
    )


@triton.jit(do_not_specialize=["G", "s0", "s1", "s2", "s3", "s4", "s5", "s6", "s7"])
def _rows_plan_kernel(
    lens,  # [K, G] int64: every micro-batch's units per expert, the experts without gaps
    out_lens,  # [G]
    out_offs,  # [G + 1]
    out_ends,  # [K, G]
    out_shifts,  # [K, G + 1]
    G,
    s0,
    s1,
    s2,
    s3,
    s4,
    s5,
    s6,
    s7,
    K: tl.constexpr,
    KP: tl.constexpr,
    GP: tl.constexpr,
):
    i = tl.arange(0, KP)
    g = tl.arange(0, GP)
    mi = i < K
    m = mi[:, None] & (g < G)[None, :]
    ln = tl.load(lens + i[:, None] * G + g[None, :], mask=m, other=0)
    tot = tl.sum(ln, axis=0)
    offs = tl.cumsum(tot, axis=0)
    starts = tl.cumsum(ln, axis=1) - ln
    ends = starts + ln
    shifts = (offs - tot)[None, :] + (tl.cumsum(ln, axis=0) - ln) - starts
    # units behind a micro-batch's last expert go behind the merged experts, in micro-batch order
    used = tl.sum(ln, axis=1)
    size = tl.where(
        i == 0,
        s0,
        tl.where(
            i == 1,
            s1,
            tl.where(
                i == 2,
                s2,
                tl.where(i == 3, s3, tl.where(i == 4, s4, tl.where(i == 5, s5, tl.where(i == 6, s6, s7)))),
            ),
        ),
    ).to(tl.int64)
    spare_d = tl.where(mi, size - used, 0)
    spare = tl.sum(tot, axis=0) + tl.cumsum(spare_d, axis=0) - spare_d
    gm = g < G
    tl.store(out_lens + g, tot, mask=gm)
    tl.store(out_offs + 1 + g, offs, mask=gm)
    tl.store(out_offs + g, tl.zeros_like(offs), mask=g == 0)
    tl.store(out_ends + i[:, None] * G + g[None, :], ends, mask=m)
    tl.store(out_shifts + i[:, None] * (G + 1) + g[None, :], shifts, mask=m)
    tl.store(out_shifts + i * (G + 1) + G, spare - used, mask=mi)


def build_rows_plan(lens: torch.Tensor, sizes):
    """``(lens.sum(0), its exclusive prefix sum [G + 1], ends [K, G], shifts [K, G + 1])`` of ``wgrad_merge._Plan``
    for ``lens [K, G]`` (contiguous int64 on the device, starts = the exclusive prefix sums of its rows) and the
    micro-batches' unit counts ``sizes`` (K ints, K <= ROWS_PLAN_MAX_K)."""
    k, groups = lens.shape
    assert 1 <= k <= ROWS_PLAN_MAX_K and len(sizes) == k
    out_lens = lens.new_empty(groups)
    out_offs = lens.new_empty(groups + 1)
    ends = lens.new_empty(k, groups)
    shifts = lens.new_empty(k, groups + 1)
    s = list(sizes) + [0] * (ROWS_PLAN_MAX_K - k)
    _rows_plan_kernel[(1,)](
        lens,
        out_lens,
        out_offs,
        ends,
        shifts,
        groups,
        *s,
        K=k,
        KP=triton.next_power_of_2(k),
        GP=triton.next_power_of_2(groups),
    )
    return out_lens, out_offs, ends, shifts
