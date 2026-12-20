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

# Units and words per program: 16 KiB of each operand, the fastest of the splits tried on gfx1250 for both
# 256-byte MX blocks and 8 / 16 KiB BF16 rows.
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
):
    pid, pw = tl.program_id(0), tl.program_id(1)
    nb = tl.cdiv(B, BU)
    a = (pid // nb).to(tl.int64)
    b = (pid % nb) * BU + tl.arange(0, BU)
    w = pw * BW + tl.arange(0, BW)
    mb, mw = b < B, w < W
    g = tl.arange(0, GP)
    end = tl.where(g < G, tl.load(ends + g, mask=g < G, other=0), B)
    # the experts whose units end at or before b: b's expert, G for a unit behind the last one
    expert = tl.sum((end[None, :] <= b[:, None]).to(tl.int32), axis=1)
    d = b + tl.load(shifts + expert, mask=mb, other=0)
    mask = mb[:, None] & mw[None, :]
    v = tl.load(src + (a * B + b[:, None]) * W + w[None, :], mask=mask)
    tl.store(dst + (a * Bd + d[:, None]) * W + w[None, :], v, mask=mask)


def merge_units(dst: torch.Tensor, src: torch.Tensor, ends: torch.Tensor, shifts: torch.Tensor) -> None:
    """``dst[a, b + shifts[e], :] = src[a, b, :]``, e = the number of ``ends`` at or before b.

    ``dst [A, Bd, W]`` / ``src [A, B, W]``: contiguous int64 views; ``ends [G]`` / ``shifts [G + 1]``: contiguous
    int64, on the device.
    """
    A, B, W = src.shape
    if A == 0 or B == 0 or W == 0:
        return
    G = ends.numel()
    BW = min(_WORDS, triton.next_power_of_2(W))
    grid = (A * triton.cdiv(B, _UNITS), triton.cdiv(W, BW))
    _merge_units_kernel[grid](
        dst, src, ends, shifts, B, dst.shape[1], W, G, BU=_UNITS, BW=BW, GP=triton.next_power_of_2(G)
    )
