###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""Grouped row-to-column transpose of FP8 bytes, for the per-expert hipBLASLt FP8 wgrad.

``grouped_transpose_fp8`` copies ``x`` [T, >=C] (row-major, the groups' rows one after another) into
``[C, Tp]``, where group ``g``'s rows start at column ``poffs[g]`` (a multiple of the alignment) and
the gap up to the next group is zero. The bytes are copied as they are: the same FP8 values with the
same tensorwise scale, so a GEMM over the padded columns adds only zeros.
"""

from __future__ import annotations

import torch
import triton
import triton.language as tl

# Token rows x columns per program, and warps.
TRANSPOSE_TILE = (128, 128, 8)


@triton.jit
def _grouped_transpose_kernel(
    src_ptr,
    dst_ptr,
    offs_ptr,
    poffs_ptr,
    C,
    Tp,
    stride_src,
    G: tl.constexpr,
    BLOCK_T: tl.constexpr,
    BLOCK_C: tl.constexpr,
):
    """dst[c, p] = src[row(p), c] for padded column p, 0 where p is in a group's pad."""
    pid_t = tl.program_id(0)
    pid_c = tl.program_id(1)
    p = pid_t * BLOCK_T + tl.arange(0, BLOCK_T)
    c = pid_c * BLOCK_C + tl.arange(0, BLOCK_C)
    row = tl.zeros([BLOCK_T], dtype=tl.int64) - 1
    for g in tl.static_range(G):
        s = tl.load(offs_ptr + g)
        e = tl.load(offs_ptr + g + 1)
        ps = tl.load(poffs_ptr + g)
        r = s + (p - ps)
        inside = (p >= ps) & (r < e)
        row = tl.where(inside, r, row)
    valid = row >= 0
    x = tl.load(
        src_ptr + row[:, None] * stride_src + c[None, :],
        mask=valid[:, None] & (c[None, :] < C),
        other=0,
    )
    tl.store(
        dst_ptr + c[None, :].to(tl.int64) * Tp + p[:, None],
        x,
        mask=(p[:, None] < Tp) & (c[None, :] < C),
    )


def grouped_transpose_fp8(
    x: torch.Tensor,
    group_offs: torch.Tensor,
    padded_offs: torch.Tensor,
    Tp: int,
    C: int | None = None,
) -> torch.Tensor:
    """FP8 ``x`` [T, >=C] -> [C, Tp] with group g's rows ``group_offs[g]:group_offs[g+1]`` at column
    ``padded_offs[g]``, and zeros in each group's pad.

    ``group_offs`` and ``padded_offs`` are int64 device tensors of G + 1 entries; each group's padded
    slot (``padded_offs[g+1] - padded_offs[g]``) must hold its rows, and ``Tp`` must be at least
    ``padded_offs[G]`` (not checked: it would need the offsets on the host). ``x`` needs a unit column
    stride. G is a compile-time constant of the kernel, so each expert count compiles once.
    """
    assert x.dim() == 2 and x.stride(1) == 1, "x must be 2-D with a unit column stride"
    assert x.element_size() == 1, f"x must be an FP8 (one-byte) tensor, got {x.dtype}"
    C = x.shape[1] if C is None else C
    assert 0 <= C <= x.shape[1], f"C={C} must be within x's {x.shape[1]} columns"
    assert padded_offs.numel() == group_offs.numel(), (
        "group_offs and padded_offs must have G + 1 entries each"
    )
    assert group_offs.device == padded_offs.device == x.device, "x and the offsets must be on one device"
    G = group_offs.numel() - 1
    out = torch.empty(C, Tp, device=x.device, dtype=x.dtype)
    BLOCK_T, BLOCK_C, num_warps = TRANSPOSE_TILE
    grid = (triton.cdiv(Tp, BLOCK_T), triton.cdiv(C, BLOCK_C))
    _grouped_transpose_kernel[grid](
        x.view(torch.uint8),
        out.view(torch.uint8),
        group_offs,
        padded_offs,
        C,
        Tp,
        x.stride(0),
        G=G,
        BLOCK_T=BLOCK_T,
        BLOCK_C=BLOCK_C,
        num_warps=num_warps,
    )
    return out
