###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""Position fix-up of an all-gathered, pre-quantized MXFP6 weight (``quantization_fp6_prequant``).

Every byte the shards packed is the right byte; this kernel only moves the bytes whose position depends on the whole
weight rather than on the shard, in one launch with three jobs (programs of one grid, picked by program id):

* ``col_q``: the MXFP4 codes of the dgrad direction, ``[world, K, NP/2]`` (each rank's padded pack) to the full row-major
  ``[K, N/2]`` (a strided copy of 32-bit words);
* ``col_s``: that direction's scale slab, a permutation of bytes between the shard slab (contraction ``NP``, its
  interleave) and the full slab (contraction ``N``, its interleave);
* ``row_s``: the forward direction's scale slab, the same permutation, only when a shard does not hold whole 256-row
  tiles (``FIX_ROW``).

The byte position of a (row, 32-wide block) in a role-B scale slab is ``ts_scale_byte`` of
``primus_turbo.pytorch.core.tilescale`` (and of the C++ packer); ``_ts_b`` below is that function for role B with the
contraction extent's constants folded in. Pure data movement: no arithmetic on values, so the result is bitwise the
full-weight pack.
"""

import functools

import triton
import triton.language as tl


@triton.jit
def _ts_b(row, kblk, KK: tl.constexpr, KUS: tl.constexpr, ILV: tl.constexpr):
    """Byte offset of (``row``, ``kblk``) in a role-B tilescale scale slab. ``KK`` = contraction / 256, ``KUS`` = 1 when
    ``KK`` is even else 0, ``ILV`` = the slab's interleave (0 or 4)."""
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
def _col_codes_job(
    pid,
    g_col_q,
    o_col_q,
    K: tl.constexpr,
    N: tl.constexpr,
    NP: tl.constexpr,
    NS: tl.constexpr,
    BR: tl.constexpr,
    BW: tl.constexpr,
):
    """Col codes, as int32 words: rank j's rows k of NS/2 bytes land at byte column j * NS/2 of the full row."""
    words_per_row = NS // 8  # words of one rank's valid columns
    n_wt = (words_per_row + BW - 1) // BW
    n_kt = K // BR
    wt = pid % n_wt
    t = pid // n_wt
    kt = t % n_kt
    j = t // n_kt
    ks = kt * BR + tl.arange(0, BR)
    ws = wt * BW + tl.arange(0, BW)
    m = (ws < words_per_row)[None, :]
    src = g_col_q.to(tl.pointer_type(tl.int32)) + (j * K * (NP // 8) + ks[:, None] * (NP // 8) + ws[None, :])
    dst = o_col_q.to(tl.pointer_type(tl.int32)) + (ks[:, None] * (N // 8) + j * words_per_row + ws[None, :])
    tl.store(dst, tl.load(src, mask=m), mask=m)


@triton.jit
def _col_scales_job(
    pid,
    g_col_s,
    o_col_s,
    K: tl.constexpr,
    NP: tl.constexpr,
    NS: tl.constexpr,
    WORLD: tl.constexpr,
    KK_N: tl.constexpr,
    KUS_N: tl.constexpr,
    ILV_N: tl.constexpr,
    KK_NP: tl.constexpr,
    KUS_NP: tl.constexpr,
    ILV_NP: tl.constexpr,
    BS: tl.constexpr,
):
    """Col scales: (rank j, row k, block nb) -> slab positions."""
    nb_n = NS // 32
    e = pid * BS + tl.arange(0, BS)
    live = e < WORLD * K * nb_n
    nb = e % nb_n
    k = (e // nb_n) % K
    j = e // (nb_n * K)
    src = j * (K * NP // 32) + _ts_b(k, nb, KK_NP, KUS_NP, ILV_NP)
    dst = _ts_b(k, j * nb_n + nb, KK_N, KUS_N, ILV_N)
    tl.store(o_col_s + dst, tl.load(g_col_s + src, mask=live), mask=live)


@triton.jit
def _row_scales_job(
    pid,
    g_row_s,
    o_row_s,
    K: tl.constexpr,
    NP: tl.constexpr,
    NS: tl.constexpr,
    WORLD: tl.constexpr,
    KK_K: tl.constexpr,
    KUS_K: tl.constexpr,
    BS: tl.constexpr,
):
    """Row scales: (rank j, shard row r, block kb) -> slab positions (contraction K, interleave 0)."""
    nb_k = K // 32
    e = pid * BS + tl.arange(0, BS)
    live = e < WORLD * NS * nb_k
    kb = e % nb_k
    r = (e // nb_k) % NS
    j = e // (nb_k * NS)
    src = j * (NP * K // 32) + _ts_b(r, kb, KK_K, KUS_K, 0)
    dst = _ts_b(j * NS + r, kb, KK_K, KUS_K, 0)
    tl.store(o_row_s + dst, tl.load(g_row_s + src, mask=live), mask=live)


@triton.jit
def _fixup_kernel(
    g_row_s,
    g_col_q,
    g_col_s,
    o_row_s,
    o_col_q,
    o_col_s,
    K: tl.constexpr,
    N: tl.constexpr,
    WORLD: tl.constexpr,
    BR: tl.constexpr = 32,
    BW: tl.constexpr = 64,
    BS: tl.constexpr = 1024,
):
    # One launch, three jobs picked by program id. Each job is its own function: Triton requires a name defined in both
    # branches of an ``if`` to have one type, and the jobs' working tensors (a scalar rank index here, a block there) differ.
    # Everything that depends on the weight's shape is derived here from three constants (a launch with fewer arguments binds
    # faster); the gathered operands may be of any dtype, they are read as bytes.
    NS: tl.constexpr = N // WORLD
    NP: tl.constexpr = (NS + 255) // 256 * 256
    FIX_ROW: tl.constexpr = NS % 256 != 0
    # K / 256 blocks of a contraction extent, whether it is even, and the slab's interleave (4 from four blocks, even only)
    KK_N: tl.constexpr = N // 256
    KUS_N: tl.constexpr = 1 - KK_N % 2
    ILV_N: tl.constexpr = 4 * ((KK_N >= 4) * (1 - KK_N % 2))
    KK_NP: tl.constexpr = NP // 256
    KUS_NP: tl.constexpr = 1 - KK_NP % 2
    ILV_NP: tl.constexpr = 4 * ((KK_NP >= 4) * (1 - KK_NP % 2))
    KK_K: tl.constexpr = K // 256
    KUS_K: tl.constexpr = 1 - KK_K % 2
    N_PROG_Q: tl.constexpr = WORLD * (K // BR) * ((NS // 8 + BW - 1) // BW)
    N_PROG_CS: tl.constexpr = (WORLD * K * (NS // 32) + BS - 1) // BS
    pid = tl.program_id(0)
    if pid < N_PROG_Q:
        _col_codes_job(
            pid,
            g_col_q.to(tl.pointer_type(tl.uint8)),
            o_col_q,
            K,
            N,
            NP,
            NS,
            BR,
            BW,
        )
    elif pid < N_PROG_Q + N_PROG_CS:
        _col_scales_job(
            pid - N_PROG_Q,
            g_col_s.to(tl.pointer_type(tl.uint8)),
            o_col_s,
            K,
            NP,
            NS,
            WORLD,
            KK_N,
            KUS_N,
            ILV_N,
            KK_NP,
            KUS_NP,
            ILV_NP,
            BS,
        )
    else:
        if FIX_ROW:
            _row_scales_job(
                pid - N_PROG_Q - N_PROG_CS,
                g_row_s.to(tl.pointer_type(tl.uint8)),
                o_row_s,
                K,
                NP,
                NS,
                WORLD,
                KK_K,
                KUS_K,
                BS,
            )


@functools.lru_cache(maxsize=None)
def _grid(n: int, k: int, world: int) -> int:
    """Programs of the launch of an ``[n, k]`` weight over ``world`` ranks (the kernel's own program-range arithmetic)."""
    ns = n // world
    br, bw, bs = 32, 64, 1024
    n_prog_q = world * (k // br) * triton.cdiv(ns // 8, bw)
    n_prog_cs = triton.cdiv(world * k * (ns // 32), bs)
    n_prog_rs = triton.cdiv(world * ns * (k // 32), bs) if ns % 256 else 0
    return n_prog_q + n_prog_cs + n_prog_rs


def mxfp6_prequant_fixup_launch(g_row_s, g_col_q, g_col_s, o_row_s, o_col_q, o_col_s, n, k, world):
    """Launch the fix-up on the current stream. The gathered operands are contiguous tensors of any dtype (read as bytes),
    the outputs contiguous uint8 tensors (``o_row_s`` is ignored when a shard holds whole 256-row tiles, and may be ``None``
    then); ``n``, ``k``, ``world`` are the weight's logical rows, columns and shard count."""
    _fixup_kernel[(_grid(n, k, world),)](
        g_row_s,
        g_col_q,
        g_col_s,
        o_col_q if o_row_s is None else o_row_s,  # never touched without FIX_ROW
        o_col_q,
        o_col_s,
        K=k,
        N=n,
        WORLD=world,
        num_warps=8,
    )
