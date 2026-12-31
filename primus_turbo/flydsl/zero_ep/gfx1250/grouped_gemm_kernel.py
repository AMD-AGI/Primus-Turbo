###############################################################################
# SPDX-License-Identifier: Apache-2.0
#
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 FlyDSL Project Contributors
#
# Adapted from FlyDSL (https://github.com/ROCm/FlyDSL)
# Modified by the Primus-Turbo team.
#
# This file is distributed under the Apache License 2.0 (see LICENSE-APACHE),
# not the MIT license that covers the rest of Primus-Turbo (see LICENSE).
###############################################################################

"""Grouped GEMM over the rows of a placed ZeroEP transfer, for gfx1250.

``c[rows of m-block j] = a[rows of m-block j] @ b[expert of j].T`` (NT), or ``@ b[expert]`` with
``b_nn``, for the m-blocks of ``ZeroEPPool.placed_layout``: up to 256 rows of one local expert each,
in row order. One workgroup computes one ``256 x tile_n`` block with the Mega tile
(``primus_turbo.flydsl.mega.gfx1250.bf16.gemm_nt_tile.nt_gemm_tile``), A read densely by TDM from the
m-block's first row and bounded by its rows: it never reads a row of another m-block, which may not
have landed yet. With ``short_buffers`` an m-block of at most 128 rows (an expert's tail) takes a
``128 x tile_n`` tile on a deeper k ring instead: at half the rows the matrix work of a k-tile no longer
covers the next load, so the 2-deep ring of the full tile would stall on it.

Two optional hooks connect it to the copy engines:

* **wait** -- ``a`` is the staging buffer of a placed dispatch or replay that is still landing.
  Before its loads a workgroup waits until the chunk words of its m-block's chunk, every
  ``(source, queue)``, hold the transfer's generation (sys-scope loads, then a barrier), as the
  AG-GEMM tiles wait for their banks.
* **bump** -- the copy engines read ``c`` as it completes (a placed combine). The tile's stores are
  system scope and non-temporal; once every wave retired them, thread 0 adds 1 at system scope to
  the m-block's counter, which reaches the number of n-blocks when the m-block is done. The engines
  poll that counter (``ZeroEPPool.placed_combine_post``), as in the GEMM-RS fusion.

The grid covers ``min(max_tiles, rows // 256 + G)`` m-blocks, the most a layout of ``rows`` rows over
``G`` experts has (each expert's rows make ceil(rows / 256)); those past the layout's count run as dead
tiles (every extent 0), as in Mega. Dead workgroups are not free: each holds a CU's LDS while it
launches and exits.
"""

from __future__ import annotations

import flydsl.compiler as flyc
import flydsl.expr as fx
import torch
from flydsl.compiler.ast_rewriter import ASTRewriter
from flydsl.expr import const_expr, rocdl
from flydsl.expr.typing import Constexpr, T

from primus_turbo.flydsl.grouped_gemm.gfx1250._device_helpers import _i32_table
from primus_turbo.flydsl.grouped_gemm.grouped_gemm_bf16_kernel_gfx1250 import (
    _as_ptr,
    _require_gfx1250,
)
from primus_turbo.flydsl.mega.gfx1250.bf16.gemm_nt_tile import (
    EB,
    GFX1250_LDS_BYTES,
    NUM_BUFFERS,
    WAVE,
    WMMA_M,
    WMMA_N,
    nt_gemm_tile,
    resolve_lds_cosched,
    tile_geometry,
)
from primus_turbo.flydsl.mega.gfx1250.ep_intranode import spin_until_flag_reaches
from primus_turbo.flydsl.mega.gfx1250.prims import (
    CPOL_SYSTEM_STREAM,
    atomic_add,
    wait_mem_all,
)

TILE_M = 256  # rows of an m-block of the placed layout


@ASTRewriter.transform
def _wait_chunk(tid, live, i64_words, i64_sgen, chunk, WAITERS, Q, MAX_CHUNKS, MAX_QUEUES, RANK):
    # lane s * Q + i waits for (source s, chunk, queue i)
    if live & (tid < fx.Int32(WAITERS)):
        s = tid // fx.Int32(Q)
        i = tid % fx.Int32(Q)
        spin_until_flag_reaches(
            i64_words,
            (s * fx.Int32(MAX_CHUNKS) + chunk) * fx.Int32(MAX_QUEUES) + i,
            i64_sgen,
            "sys",
            RANK,
            "zero_ep_ggemm",
        )
    fx.gpu.barrier()


@ASTRewriter.transform
def _bump(tid, live, i64_counters, block_m):
    # the tile's stores are system scope; once retired in every wave the engines may read it
    wait_mem_all()
    fx.gpu.barrier()
    if live & (tid == fx.Int32(0)):
        atomic_add(i64_counters, block_m, fx.Int64(1), scope="sys")


@ASTRewriter.transform
def _tile(base_ptr, rows, kw, SHORT_BUFFERS, COS_FULL, COS_SHORT, HP):
    # an m-block of at most half a tile of rows: a half-height tile, on a deeper ring (its matrix work per
    # k-tile no longer covers one load)
    if (rows > fx.Int32(0)) & (rows <= fx.Int32(TILE_M // 2)):
        nt_gemm_tile(base_ptr, tile_m=TILE_M // 2, num_buffers=SHORT_BUFFERS, lds_cosched=COS_SHORT, **kw)
    else:
        nt_gemm_tile(base_ptr, tile_m=TILE_M, lds_cosched=COS_FULL, head_pipe=HP, **kw)


@flyc.jit
def _launch_zero_ep_ggemm(
    arg_c: fx.Pointer,
    arg_a: fx.Pointer,
    arg_b: fx.Pointer,
    arg_tiles: fx.Pointer,
    arg_info: fx.Pointer,
    i64_words: fx.Int64,
    i64_sgen: fx.Int64,
    i64_counters: fx.Int64,
    stream: fx.Stream,
    i32_k: fx.Int32,
    i32_n: fx.Int32,
    i32_grid: fx.Int32,
    N_BLOCKS_N: Constexpr[int],
    LDA: Constexpr[int],
    LDB: Constexpr[int],
    LDC: Constexpr[int],
    B_GRP_ELEMS: Constexpr[int],
    tile_n: Constexpr[int],
    tile_k: Constexpr[int],
    m_warp: Constexpr[int],
    n_warp: Constexpr[int],
    group_m: Constexpr[int],
    b_nn: Constexpr[int],
    WAITERS: Constexpr[int],
    Q: Constexpr[int],
    MAX_CHUNKS: Constexpr[int],
    MAX_QUEUES: Constexpr[int],
    BUMP: Constexpr[int],
    RANK: Constexpr[int],
    SHORT_BUFFERS: Constexpr[int],
    ISSUE_FIRST: Constexpr[int],
    LDS_COSCHED: Constexpr[int],
    NUM_XCD: Constexpr[int],
    XCD_BAND: Constexpr[int],
    WMMA_B2B: Constexpr[int],
    HEAD_PIPE: Constexpr[int],
):
    block = m_warp * n_warp * WAVE
    cos_full = resolve_lds_cosched(LDS_COSCHED, ISSUE_FIRST, TILE_M, tile_n, m_warp, n_warp)
    cos_short = resolve_lds_cosched(-1 if cos_full else 0, ISSUE_FIRST, TILE_M // 2, tile_n, m_warp, n_warp)
    m_rep, n_rep = TILE_M // m_warp // WMMA_M, tile_n // n_warp // WMMA_N
    # on the full tile's lds_cosched, as far as a sub-step's reads leave it matrix ops
    head_pipe = (
        max(0, min(HEAD_PIPE, m_rep * n_rep - 2 * (m_rep + n_rep))) if cos_full and NUM_BUFFERS == 2 else 0
    )
    arena_bytes = tile_geometry(TILE_M, tile_n, tile_k, bool(b_nn))[3]
    if SHORT_BUFFERS:
        arena_bytes = max(
            arena_bytes, tile_geometry(TILE_M // 2, tile_n, tile_k, bool(b_nn), SHORT_BUFFERS)[3]
        )
    if arena_bytes > GFX1250_LDS_BYTES:
        raise ValueError(f"LDS arena {arena_bytes} B exceeds {GFX1250_LDS_BYTES} B")
    if WAITERS > block:
        raise ValueError(f"{WAITERS} chunk words to wait for, more than the {block} lanes of a workgroup")

    @flyc.kernel(name="kernel_zero_ep_ggemm", known_block_size=[block, 1, 1])
    def kernel_zero_ep_ggemm(
        arg_c: fx.Pointer,
        arg_a: fx.Pointer,
        arg_b: fx.Pointer,
        arg_tiles: fx.Pointer,
        arg_info: fx.Pointer,
        i64_words: fx.Int64,
        i64_sgen: fx.Int64,
        i64_counters: fx.Int64,
        i32_k: fx.Int32,
        i32_n: fx.Int32,
    ):
        if const_expr(WMMA_B2B):
            rocdl.disable_xdl_arb_stall()
        arena = fx.SharedAllocator(static=False)
        arena.allocate(arena_bytes)
        base_ptr = arena.base_ptr
        tid = fx.Int32(fx.thread_idx.x)

        # Mega's tile order: GROUP_M super-tiles over the m-blocks of this call
        pid = fx.Int32(fx.block_idx.x)
        real_tiles = rocdl.readfirstlane(T.i32, _i32_table(arg_info)[fx.Int32(0)])
        live = pid < real_tiles * fx.Int32(N_BLOCKS_N)
        if const_expr(NUM_XCD > 1):
            # workgroups go round-robin over the XCDs: XCD_BAND consecutive tiles to one XCD's L2
            span = fx.Int32(XCD_BAND * NUM_XCD)
            n_full = real_tiles * fx.Int32(N_BLOCKS_N) // span * span
            r = pid % span
            banded = pid // span * span + r % fx.Int32(NUM_XCD) * fx.Int32(XCD_BAND) + r // fx.Int32(NUM_XCD)
            pid = rocdl.readfirstlane(T.i32, (pid < n_full).select(banded, pid))
        num_pid_in_group = fx.Int32(group_m * N_BLOCKS_N)
        first_pid_m = (pid // num_pid_in_group) * fx.Int32(group_m)
        remaining_m = real_tiles - first_pid_m
        group_size_m = (remaining_m < fx.Int32(group_m)).select(remaining_m, fx.Int32(group_m))
        group_size_m = (group_size_m > fx.Int32(0)).select(group_size_m, fx.Int32(1))
        pid_in_group = pid % num_pid_in_group
        block_m = live.select(first_pid_m + pid_in_group % group_size_m, fx.Int32(0))
        block_n = live.select(pid_in_group // group_size_m, fx.Int32(0))
        block_m = rocdl.readfirstlane(T.i32, block_m)
        block_n = rocdl.readfirstlane(T.i32, block_n)

        # the m-block: (local expert, first row, rows, chunk)
        tiles = _i32_table(arg_tiles)
        at = block_m * fx.Int32(4)
        zero = fx.Int32(0)
        expert = live.select(rocdl.readfirstlane(T.i32, tiles[at]), zero)
        row0 = live.select(rocdl.readfirstlane(T.i32, tiles[at + fx.Int32(1)]), zero)
        rows = live.select(rocdl.readfirstlane(T.i32, tiles[at + fx.Int32(2)]), zero)
        chunk = live.select(rocdl.readfirstlane(T.i32, tiles[at + fx.Int32(3)]), zero)

        if const_expr(WAITERS > 0):
            _wait_chunk(tid, live, i64_words, i64_sgen, chunk, WAITERS, Q, MAX_CHUNKS, MAX_QUEUES, RANK)

        blk_n = block_n * fx.Int32(tile_n)
        gA = fx.recast_iter(fx.Int8, arg_a)
        gB = fx.recast_iter(fx.Int8, arg_b)
        c_addr = fx.Int64(fx.ptrtoint(fx.recast_iter(fx.Int8, arg_c))) + (
            fx.Int64(row0) * fx.Int64(LDC) + fx.Int64(blk_n)
        ) * fx.Int64(EB)
        kw = dict(
            gA_base=gA,
            lda=LDA,
            a_row0=row0,
            a_rows=rows,
            row_idx_table=tiles,
            row_idx_base=zero,
            gB_base=gB,
            ldb=LDB,
            b_slab=fx.Int64(expert) * fx.Int64(B_GRP_ELEMS * EB),
            blk_n=blk_n,
            c_addr=c_addr,
            ldc=LDC,
            m_rows=rows,
            n_valid=i32_n - blk_n,
            i32_k=i32_k,
            live=live,
            tile_n=tile_n,
            tile_k=tile_k,
            m_warp=m_warp,
            n_warp=n_warp,
            gather=False,
            b_nn=bool(b_nn),
            i32_n=i32_n,
            c_cache_modifier=CPOL_SYSTEM_STREAM if BUMP else 0,
            issue_first=bool(ISSUE_FIRST),
        )
        if const_expr(SHORT_BUFFERS > 0):
            _tile(base_ptr, rows, kw, SHORT_BUFFERS, bool(cos_full), bool(cos_short), head_pipe)
        else:
            nt_gemm_tile(base_ptr, tile_m=TILE_M, lds_cosched=bool(cos_full), head_pipe=head_pipe, **kw)
        if const_expr(BUMP):
            _bump(tid, live, i64_counters, block_m)

    kernel_zero_ep_ggemm(
        arg_c, arg_a, arg_b, arg_tiles, arg_info, i64_words, i64_sgen, i64_counters, i32_k, i32_n
    ).launch(grid=(i32_grid, 1, 1), block=(block, 1, 1), stream=stream)


_launch_zero_ep_ggemm.compile_hints["llvm_options"] = {"amdgpu-expert-scheduling-mode": True}

_COMPILED: dict = {}
_CONSTEXPR0 = 12


def zero_ep_grouped_gemm_gfx1250(
    a: torch.Tensor,
    b: torch.Tensor,
    out: torch.Tensor,
    tiles: torch.Tensor,
    info: torch.Tensor,
    *,
    b_nn: bool = False,
    chunk_words: torch.Tensor | None = None,
    generation: int = 0,
    num_ranks: int = 0,
    num_queues: int = 0,
    max_chunks: int = 8,
    max_queues: int = 32,
    counters: torch.Tensor | None = None,
    rank: int = 0,
    tile_n: int = 256,
    tile_k: int = 0,
    m_warp: int = 4,
    n_warp: int = 2,
    group_m: int = 16,
    short_buffers: int = 0,
    issue_first: int = 0,
    lds_cosched: int = 0,
    num_xcd: int = 1,
    xcd_band: int = 32,
    wmma_b2b: int = 0,
    head_pipe: int = 0,
) -> torch.Tensor:
    """``out[p] = a[p] @ b[x].T`` (``@ b[x]`` with ``b_nn``) for every row p of each m-block of
    ``tiles`` (int32 ``[max_tiles, 4]``: local expert x, first row, rows, chunk; the first ``info[0]``
    are computed, at most ``a.shape[0] // 256 + G`` as the layout makes them). ``b`` is ``[G, N, K]``, or
    ``[G, K, N]`` with ``b_nn``; ``a`` and ``out`` have a row per row of the layout (``out`` rows beyond
    the m-blocks are left alone).

    ``chunk_words`` (int64, ``[ranks][max_chunks][max_queues]`` of the staging buffer ``a`` lives in):
    wait for ``generation`` in the words of every m-block's chunk, sources ``< num_ranks`` and queues
    ``< num_queues``. ``counters`` (int64 ``[max_tiles]``): add 1 per n-block of m-block j to
    ``counters[j]`` once its stores are visible to the copy engines.
    ``tile_k`` 0 is 128 when it divides K, else 64. ``short_buffers`` (0: off) runs the m-blocks of at most
    128 rows on a 128-row tile with a ring of that many k-tiles, when K has as many. ``issue_first`` and
    ``lds_cosched`` (-1: on where the tile allows it) are ``nt_gemm_tile``'s k-loop schedule, as is
    ``head_pipe`` on the full tile (up to what fits there, 0 without its ``lds_cosched``); ``wmma_b2b``
    turns off the arbitration stall between back-to-back matrix ops. ``num_xcd`` > 1 hands each run of
    ``xcd_band`` consecutive tiles to one of that many XCDs.
    """
    _require_gfx1250(a.device)
    G, N, K = b.shape
    if b_nn:
        K, N = N, K
        assert N >= tile_n, "an NN block backs its B read off into the row, so N >= tile_n"
    tile_k = tile_k or (128 if K % 128 == 0 else 64)
    assert a.dtype == b.dtype == out.dtype == torch.bfloat16
    assert a.dim() == 2 and a.shape[1] == K and out.shape[1] == N
    assert K % tile_k == 0 and K // tile_k >= NUM_BUFFERS, "K must be a whole number of >= 2 k-tiles"
    if K // tile_k < short_buffers:
        short_buffers = 0
    assert a.is_contiguous() and b.is_contiguous() and out.is_contiguous()
    assert tiles.dtype == torch.int32 and tiles.dim() == 2 and tiles.shape[1] == 4 and tiles.is_contiguous()
    assert info.dtype == torch.int32 and info.numel() >= 2
    waiters = 0
    words = 0
    if chunk_words is not None:
        assert chunk_words.dtype == torch.int64 and generation >= 1
        assert 0 < num_ranks and 0 < num_queues <= max_queues
        waiters = num_ranks * num_queues
        words = chunk_words.data_ptr()
    ctr = 0
    if counters is not None:
        assert counters.dtype == torch.int64 and counters.numel() >= tiles.shape[0]
        ctr = counters.data_ptr()
    n_blocks_n = (N + tile_n - 1) // tile_n
    args = (
        _as_ptr(out),
        _as_ptr(a),
        _as_ptr(b),
        _as_ptr(tiles),
        _as_ptr(info),
        words,
        generation,
        ctr,
        torch.cuda.current_stream(),
        K,
        N,
        min(tiles.shape[0], a.shape[0] // TILE_M + G) * n_blocks_n,
        n_blocks_n,
        K,
        N if b_nn else K,
        N,
        N * K,
        tile_n,
        tile_k,
        m_warp,
        n_warp,
        group_m,
        int(b_nn),
        waiters,
        num_queues,
        max_chunks,
        max_queues,
        int(counters is not None),
        rank,
        short_buffers,
        int(issue_first),
        int(lds_cosched),
        num_xcd,
        xcd_band,
        int(wmma_b2b),
        head_pipe,
    )
    key = args[_CONSTEXPR0:]
    fn = _COMPILED.get(key)
    if fn is None:
        fn = flyc.compile(_launch_zero_ep_ggemm, *args)
        if fn is None:
            return out
        _COMPILED[key] = fn
    fn(*args)
    return out
