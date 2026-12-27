###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""Copy one micro-batch's units to their places in a merged wgrad operand (``pytorch/ops/wgrad_merge.py``)."""

import torch
import triton
import triton.language as tl

__all__ = ["merge_units"]

# Units and words per program: 16 KiB of each operand, whether the units are 256-byte MX blocks or 8 / 16 KiB
# BF16 rows.
_UNITS = 64
_WORDS = 32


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
