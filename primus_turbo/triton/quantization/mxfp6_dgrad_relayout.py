###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""Re-layout of range-gathered dgrad packs into the MXFP4 role-B operand ``gemm_fp4`` reads
(``quantization_fp6_range``).

A weight ``W[N, K]`` whose rows were packed in 256-multiple row ranges ``[ra, rb)`` (one dual pack per range) has, per
range, the dgrad direction ``[K, R]`` (``R = rb - ra``): codes ``[K, R/2]`` row-major and a scale slab of contraction
``R``. The ranges' packs, gathered next to each other at the byte offsets ``ra * K / 2`` (codes) and ``ra * K / 32``
(scales), are not the full weight's dgrad pack: that is codes ``[K, N/2]`` and a slab of contraction ``N``, and a range's
bytes are a column slab of the codes and a permutation of the slab. This kernel writes the full pack from the gathered
ranges, in one launch with two jobs picked by program id:

* codes, as 32-bit words: chunk ``c`` (256 rows of the weight, 128 code bytes per K row) of a range moves from byte
  ``(row * R/2 + local_chunk * 128)`` of the range's block to byte ``row * N/2 + c * 128`` of the output row;
* scales: (K row, block ``b`` of the chunk's 8) from the range slab's ``ts_scale_byte(row, local_chunk * 8 + b, K=R)`` to
  the full slab's ``ts_scale_byte(row, c * 8 + b, K=N)``.

A weight whose ranges are 256 rows each (the K256-outer order) is the same kernel; a weight in one range needs none (its
dgrad pack is already the full one). The geometry of each 256-row chunk (its range's offsets and strides, the range's
slab constants) is one row of a small int64 table, built once per layout (:func:`dgrad_chunk_table`). Pure data movement:
no arithmetic on values.
"""

import contextlib
import functools
from typing import Sequence, Tuple

import torch
import triton
import triton.language as tl

CHUNK_ROWS = 256  # rows of a weight per chunk: one 256-block of the dgrad direction's contraction
_TBL_COLS = 8  # int64 per chunk row of the table (6 used)


def ts_b_ilv(k: int) -> int:
    """Role B's FP4 scale interleave for contraction ``k`` (``core.tilescale.ts_b_ilv``): 4 from four 256-blocks, even only."""
    kb = -(-k // CHUNK_ROWS)
    return 4 if kb >= 4 and kb % 2 == 0 else 0


def check_cuts(n: int, cuts: Sequence[int]) -> Tuple[int, ...]:
    """The row boundaries of a weight's ranges, validated: ``0 = cuts[0] < ... < cuts[-1] = n``, each a multiple of 256."""
    cuts = tuple(int(c) for c in cuts)
    if len(cuts) < 2 or cuts[0] != 0 or cuts[-1] != n:
        raise ValueError(f"the range boundaries of an [{n}, K] weight must run from 0 to {n}, got {cuts}")
    for a, b in zip(cuts, cuts[1:]):
        if b <= a or a % CHUNK_ROWS or b % CHUNK_ROWS:
            raise ValueError(
                f"the range boundaries must increase in multiples of {CHUNK_ROWS} rows (a 256-row cut is the unit the "
                f"packs are closed under), got {cuts}"
            )
    return cuts


def dgrad_chunk_rows(n: int, k: int, cuts: Sequence[int]):
    """The table of :func:`dgrad_chunk_table` as Python lists, one row per 256-row chunk of the weight:
    ``(local_chunk, src_code_byte, src_code_row_stride, src_scale_byte, kk_src, ilv_src)``."""
    cuts = check_cuts(n, cuts)
    rows = []
    for ra, rb in zip(cuts, cuts[1:]):
        r = rb - ra
        for lc in range(r // CHUNK_ROWS):
            rows.append((lc, ra * k // 2, r // 2, ra * k // 32, r // CHUNK_ROWS, ts_b_ilv(r)))
    return rows


@functools.lru_cache(maxsize=512)
def dgrad_chunk_table(n: int, k: int, cuts: Tuple[int, ...], device) -> torch.Tensor:
    """The chunk table of a layout on ``device``: int64 ``[n / 256, 8]``. Built once per layout and cached: call it (or
    construct the weight) before any CUDA-graph capture of the launch."""
    rows = dgrad_chunk_rows(n, k, cuts)
    table = torch.zeros((len(rows), _TBL_COLS), dtype=torch.int64)
    table[:, : len(rows[0])] = torch.tensor(rows, dtype=torch.int64)
    return table.to(device)


@triton.jit
def _ts_b_rt(row, kblk, KK, ILV):
    """Byte offset of (``row``, ``kblk``) in a role-B tilescale scale slab, for a contraction of ``KK`` 256-blocks and
    interleave ``ILV`` given at run time (``mxfp6_prequant_fixup._ts_b`` takes them as constants)."""
    kus = 1 - (KK & 1)
    kdw = kblk >> 2
    g = kblk & 3
    kh = kdw >> (kus + 1)
    rem = kdw & (1 + 2 * kus)  # (1 << (kus + 1)) - 1
    u = rem >> 1
    lo = rem & 1
    grp = row >> 6
    loc = row & 63
    wi = (grp >> 2) * 2 + (grp & 1)
    r_region = (grp & 3) >> 1
    last = r_region * 2 + lo
    r = tl.where(ILV != 0, loc >> 2, loc & 15)
    t = tl.where(ILV != 0, loc & 3, loc >> 4)
    base = ((wi * KK + (kh << kus)) * 64 + r) * 4
    return (base + u * 256 + g * 64 + last) * 4 + t


@triton.jit
def _ts_b_n(row, kblk, KK: tl.constexpr, ILV: tl.constexpr):
    """:func:`_ts_b_rt` with the destination's constants folded in."""
    KUS: tl.constexpr = 1 - KK % 2
    kdw = kblk >> 2
    g = kblk & 3
    kh = kdw >> (KUS + 1)
    rem = kdw & ((1 << (KUS + 1)) - 1)
    u = rem >> 1
    lo = rem & 1
    grp = row >> 6
    loc = row & 63
    wi = (grp >> 2) * 2 + (grp & 1)
    r_region = (grp & 3) >> 1
    last = r_region * 2 + lo
    if ILV != 0:
        r = loc >> 2
        t = loc & 3
    else:
        r = loc & 15
        t = loc >> 4
    base = ((wi * KK + (kh << KUS)) * 64 + r) * 4
    return (base + u * 256 + g * 64 + last) * 4 + t


@triton.jit
def _codes_job(pid, tbl, g_col_q, o_col_q, K: tl.constexpr, N: tl.constexpr, BR: tl.constexpr):
    """One 256-row chunk, BR K rows: 32 words per row."""
    n_kt: tl.constexpr = K // BR
    c = pid // n_kt
    kt = pid % n_kt
    lc = tl.load(tbl + c * 8 + 0)
    code_base = tl.load(tbl + c * 8 + 1)
    row_stride = tl.load(tbl + c * 8 + 2)
    ks = (kt * BR + tl.arange(0, BR)).to(tl.int64)[:, None]
    ws = tl.arange(0, 32)[None, :]
    src = g_col_q.to(tl.pointer_type(tl.int32)) + ((code_base + ks * row_stride + lc * 128) // 4 + ws)
    dst = o_col_q.to(tl.pointer_type(tl.int32)) + ((ks * (N // 2) + c * 128) // 4 + ws)
    tl.store(dst, tl.load(src))


@triton.jit
def _scales_job(pid, tbl, g_col_s, o_col_s, K: tl.constexpr, N: tl.constexpr, BS: tl.constexpr):
    """One 256-row chunk, BS of its K * 8 (row, block) scale bytes."""
    n_st: tl.constexpr = (K * 8 + BS - 1) // BS
    KK_N: tl.constexpr = N // 256
    ILV_N: tl.constexpr = 4 * ((KK_N >= 4) * (1 - KK_N % 2))
    c = pid // n_st
    st = pid % n_st
    lc = tl.load(tbl + c * 8 + 0).to(tl.int32)
    scale_base = tl.load(tbl + c * 8 + 3)
    kk_src = tl.load(tbl + c * 8 + 4).to(tl.int32)
    ilv_src = tl.load(tbl + c * 8 + 5).to(tl.int32)
    e = st * BS + tl.arange(0, BS)
    live = e < K * 8
    k = e // 8
    b = e % 8
    src = scale_base + _ts_b_rt(k, lc * 8 + b, kk_src, ilv_src)
    dst = _ts_b_n(k, c * 8 + b, KK_N, ILV_N)
    tl.store(o_col_s + dst, tl.load(g_col_s + src, mask=live), mask=live)


@triton.jit
def _relayout_kernel(
    tbl,
    g_col_q,
    g_col_s,
    o_col_q,
    o_col_s,
    K: tl.constexpr,
    N: tl.constexpr,
    BR: tl.constexpr = 64,
    BS: tl.constexpr = 1024,
):
    n_q: tl.constexpr = (N // 256) * (K // BR)
    pid = tl.program_id(0)
    if pid < n_q:
        _codes_job(pid, tbl, g_col_q.to(tl.pointer_type(tl.uint8)), o_col_q, K, N, BR)
    else:
        _scales_job(pid - n_q, tbl, g_col_s.to(tl.pointer_type(tl.uint8)), o_col_s, K, N, BS)


def dgrad_relayout_grid(n: int, k: int, br: int = 64, bs: int = 1024) -> int:
    """Programs of the launch for an ``[n, k]`` weight (the kernel's own program-range arithmetic)."""
    chunks = n // CHUNK_ROWS
    return chunks * (k // br) + chunks * triton.cdiv(k * 8, bs)


def dgrad_relayout_launch(g_col_q, g_col_s, o_col_q, o_col_s, table, n: int, k: int) -> None:
    """Launch the re-layout on the current stream of the outputs' device. ``g_col_q`` / ``g_col_s``: the gathered range packs (contiguous, any
    dtype, read as bytes, the 4-byte aligned codes in particular); ``o_col_q`` / ``o_col_s``: contiguous uint8 outputs of
    ``n * k / 2`` and ``n * k / 32`` bytes; ``table``: :func:`dgrad_chunk_table` of the layout."""
    dev = o_col_q.device
    with torch.cuda.device(dev) if torch.cuda.current_device() != dev.index else contextlib.nullcontext():
        _relayout_kernel[(dgrad_relayout_grid(n, k),)](
            table, g_col_q, g_col_s, o_col_q, o_col_s, K=k, N=n, num_warps=8
        )
