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

"""All-gather + GEMM for gfx1250: ``out = all_gather(a) @ b.T``.

Every rank holds ``a`` ``[M, K]``, its ``M`` rows of the gathered ``[R * M, K]`` (rank-major), and
the full ``b`` ``[N, K]``. Each rank's rows reach every peer's bank in pieces, each followed by its
flag ``(src, piece)`` raised to the call's epoch:

    ``ag_gemm_sdma``  the copy engines push ``CHUNKS`` pieces per peer (``sdma.py``); no compute
                      unit takes part in the all-gather unless ``head`` > 0: then the launch's first
                      ``num_push`` workgroups push the first ``head`` m-blocks as ``ag_gemm_cu`` does
                      and the copy engines the rest.
    ``ag_gemm_cu``    the launch's first ``num_push`` workgroups move the rows into the peers' banks
                      over XGMI with the Tensor Data Mover, ``tile_m / split`` rows to one peer at a
                      time, in row order.

One launch of the GEMM, one ``tile_m x tile_n`` tile per workgroup (``nt_gemm_tile``), in the order
the rows become available: this rank's own rows first, read straight from ``a``, then piece by piece
the peers' rows, each tile reading them from the bank once its flag holds the call's epoch.
"""

import flydsl.compiler as flyc
import flydsl.expr as fx
import torch
import torch.distributed as dist
from flydsl.compiler.ast_rewriter import ASTRewriter
from flydsl.expr import const_expr, rocdl
from flydsl.expr.rocdl import tdm_ops
from flydsl.expr.typing import Constexpr, T

from primus_turbo.flydsl.fused_collective_gemm.gfx1250.sdma import get_sdma_pusher
from primus_turbo.flydsl.fused_collective_gemm.workspace import (
    FLAG_BYTES,
    FLAG_REGION_BYTES,
    get_collective_gemm_workspace,
)
from primus_turbo.flydsl.grouped_gemm.grouped_gemm_bf16_kernel_gfx1250 import (
    _as_ptr,
    _require_gfx1250,
)
from primus_turbo.flydsl.mega.gfx1250.bf16.gemm_nt_tile import (
    EB,
    GFX1250_LDS_BYTES,
    NUM_BUFFERS,
    WAVE,
    nt_gemm_tile,
    resolve_lds_cosched,
    tile_geometry,
)
from primus_turbo.flydsl.mega.gfx1250.ep_intranode import spin_until_flag_reaches
from primus_turbo.flydsl.mega.gfx1250.prims import (
    CPOL_SYSTEM_STREAM,
    ld,
    st,
    tdm_move_bytes,
)

AG_FLAG_REGION = 0
AG_HEAD_FLAG_REGION = 2
# The flag of piece (src, chunk) is at src * MAX_CHUNKS + chunk whatever the call's chunk count: a peer
# one call ahead with another count must not raise the flag of a different piece than it sends.
MAX_CHUNKS = 64


def _addr(p):
    return fx.Int64(fx.ptrtoint(p))


def _check_arena(tile_m, tile_n, tile_k):
    arena_bytes = tile_geometry(tile_m, tile_n, tile_k)[3]
    if arena_bytes > GFX1250_LDS_BYTES:
        raise ValueError(f"LDS arena {arena_bytes} B exceeds {GFX1250_LDS_BYTES} B")
    return arena_bytes


def _tile_mn(pid, m_blocks: int, n_blocks: int, group_m: int):
    """(m-block, n-block) of tile ``pid``: GROUP_M super-tiles over the m-blocks in launch order."""
    num_pid_in_group = fx.Int32(group_m * n_blocks)
    first_m = (pid // num_pid_in_group) * fx.Int32(group_m)
    rest_m = fx.Int32(m_blocks) - first_m
    group_size_m = (rest_m < fx.Int32(group_m)).select(rest_m, fx.Int32(group_m))
    pid_in_group = pid % num_pid_in_group
    lm = rocdl.readfirstlane(T.i32, first_m + pid_in_group % group_size_m)
    nb = rocdl.readfirstlane(T.i32, pid_in_group // group_size_m)
    return lm, nb


@ASTRewriter.transform
def _ag_tile(
    arena_base,
    pid,
    live,
    arg_c,
    arg_a,
    arg_b,
    i64_bank,
    i64_flags,
    i64_epoch,
    M: int,
    N: int,
    K: int,
    NUM_RANKS: int,
    RANK: int,
    CHUNKS: int,
    SPLIT: int,
    tile_m: int,
    tile_n: int,
    tile_k: int,
    m_warp: int,
    n_warp: int,
    group_m: int,
    issue_first: int,
    lds_cosched: int,
    tag: str,
    seg_swizzle: int = 0,
    HEAD: int = 0,
    i64_head_flags=None,
    FLAG_STRIDE: int = MAX_CHUNKS,
):
    """Tile ``pid`` of the gathered GEMM. A peer's rows wait for flags ``(src * FLAG_STRIDE + chunk) * SPLIT +
    [0, SPLIT)`` to reach ``i64_epoch`` (``CHUNKS`` pieces of ``M / CHUNKS`` rows per rank, each
    published in ``SPLIT`` parts), then come from ``i64_bank``. ``seg_swizzle`` keeps the GROUP_M
    super-tiles inside each arrival segment (the own rows, then each chunk of every peer): a group
    spanning two chunks holds compute units waiting for the later one while the earlier one's tiles
    queue.

    ``HEAD`` > 0: the first ``HEAD`` m-blocks of every rank come in ``SPLIT`` parts with flags
    ``(src * HEAD + m-block) * SPLIT + part`` at ``i64_head_flags``, the rest in ``CHUNKS`` pieces with
    one flag each. Arrival order: own rows, the head m-blocks of all peers (m-block major), then the
    pieces."""
    mb_local = M // tile_m
    mb_chunk = (mb_local - HEAD) // CHUNKS
    m_blocks = NUM_RANKS * mb_local
    n_blocks = (N + tile_n - 1) // tile_n
    peers = NUM_RANKS - 1
    head_blocks = peers * HEAD

    # GROUP_M super-tiles over the m-blocks in arrival order
    if const_expr(seg_swizzle):
        own_tiles = fx.Int32(mb_local * n_blocks)
        lead_tiles = fx.Int32((mb_local + head_blocks) * n_blocks)
        seg_blocks = peers * mb_chunk
        in_own = pid < own_tiles
        r = (pid < lead_tiles).select(fx.Int32(0), pid - lead_tiles)
        lo, nbo = _tile_mn(pid, mb_local, n_blocks, group_m)
        lq, nbq = _tile_mn(r % fx.Int32(seg_blocks * n_blocks), seg_blocks, n_blocks, group_m)
        seg_m = (
            fx.Int32(mb_local + head_blocks)
            + r // fx.Int32(seg_blocks * n_blocks) * fx.Int32(seg_blocks)
            + lq
        )
        lm = in_own.select(lo, seg_m)
        block_n = in_own.select(nbo, nbq)
        if const_expr(HEAD > 0):
            in_head = (pid >= own_tiles) & (pid < lead_tiles)
            lh, nbh = _tile_mn(in_own.select(fx.Int32(0), pid - own_tiles), head_blocks, n_blocks, group_m)
            lm = in_head.select(fx.Int32(mb_local) + lh, lm)
            block_n = in_head.select(nbh, block_n)
    else:
        lm, block_n = _tile_mn(pid, m_blocks, n_blocks, group_m)

    # arrival order: own m-blocks, [the head m-blocks,] then chunk c of peers rank + 1, rank + 2, ...
    own = lm < fx.Int32(mb_local)
    r = own.select(fx.Int32(0), lm - fx.Int32(mb_local))
    tid = fx.Int32(fx.thread_idx.x)
    if const_expr(HEAD > 0):
        head = (lm >= fx.Int32(mb_local)) & (r < fx.Int32(head_blocks))
        rt = head.select(fx.Int32(0), r - fx.Int32(head_blocks))
        rt = own.select(fx.Int32(0), rt)
        per_chunk = fx.Int32(peers * mb_chunk)
        chunk = rt // per_chunk
        q = rt % per_chunk
        peer_h = (fx.Int32(RANK + 1) + r % fx.Int32(peers)) % fx.Int32(NUM_RANKS)
        peer_t = (fx.Int32(RANK + 1) + q // fx.Int32(mb_chunk)) % fx.Int32(NUM_RANKS)
        src = own.select(fx.Int32(RANK), head.select(peer_h, peer_t))
        mb_t = fx.Int32(HEAD) + chunk * fx.Int32(mb_chunk) + q % fx.Int32(mb_chunk)
        mb_src = own.select(lm, head.select(r // fx.Int32(peers), mb_t))
        flag_base = head.select(i64_head_flags, i64_flags)
        flag_idx = head.select(
            (src * fx.Int32(HEAD) + mb_src) * fx.Int32(SPLIT) + tid, src * fx.Int32(FLAG_STRIDE) + chunk
        )
        waiters = head.select(fx.Int32(SPLIT), fx.Int32(1))
        if (tid < waiters) & (lm >= fx.Int32(mb_local)):
            spin_until_flag_reaches(flag_base, flag_idx, i64_epoch, "sys", RANK, tag)
    else:
        per_chunk = fx.Int32(peers * mb_chunk)
        chunk = r // per_chunk
        q = r % per_chunk
        peer = (fx.Int32(RANK + 1) + q // fx.Int32(mb_chunk)) % fx.Int32(NUM_RANKS)
        src = own.select(fx.Int32(RANK), peer)
        mb_src = own.select(lm, chunk * fx.Int32(mb_chunk) + q % fx.Int32(mb_chunk))
        if (tid < fx.Int32(SPLIT)) & (lm >= fx.Int32(mb_local)):
            spin_until_flag_reaches(
                i64_flags,
                (src * fx.Int32(FLAG_STRIDE) + chunk) * fx.Int32(SPLIT) + tid,
                i64_epoch,
                "sys",
                RANK,
                tag,
            )
    m_row = src * fx.Int32(M) + mb_src * fx.Int32(tile_m)
    fx.gpu.barrier()

    # own rows come from ``a``, the peers' from the bank: one base, a signed byte offset
    row_bytes = fx.Int64(K * EB)
    a_off = own.select(
        fx.Int64(mb_src * fx.Int32(tile_m)) * row_bytes,
        i64_bank - _addr(arg_a) + fx.Int64(m_row) * row_bytes,
    )
    blk_n = block_n * fx.Int32(tile_n)
    c_addr = _addr(arg_c) + (fx.Int64(m_row) * fx.Int64(N) + fx.Int64(blk_n)) * fx.Int64(EB)
    nt_gemm_tile(
        arena_base,
        gA_base=fx.recast_iter(fx.Int8, arg_a),
        lda=K,
        a_row0=m_row,
        a_rows=fx.Int32(NUM_RANKS * M),
        row_idx_table=None,
        row_idx_base=None,
        gB_base=fx.recast_iter(fx.Int8, arg_b),
        ldb=K,
        b_slab=fx.Int64(0),
        blk_n=blk_n,
        c_addr=c_addr,
        ldc=N,
        m_rows=fx.Int32(tile_m),
        n_valid=fx.Int32(N) - blk_n,
        i32_k=fx.Int32(K),
        live=live,
        tile_m=tile_m,
        tile_n=tile_n,
        tile_k=tile_k,
        m_warp=m_warp,
        n_warp=n_warp,
        gather=False,
        issue_first=bool(issue_first),
        lds_cosched=bool(lds_cosched),
        a_byte_off=a_off,
    )


@flyc.jit
def _launch_ag_gemm_sdma(
    arg_c: fx.Pointer,
    arg_a: fx.Pointer,
    arg_b: fx.Pointer,
    stream: fx.Stream,
    i64_heaps: fx.Int64,
    i64_bank_off: fx.Int64,
    i64_bank: fx.Int64,
    i64_flags: fx.Int64,
    i64_head_flags: fx.Int64,
    i64_epoch: fx.Int64,
    M: Constexpr[int],
    N: Constexpr[int],
    K: Constexpr[int],
    NUM_RANKS: Constexpr[int],
    RANK: Constexpr[int],
    CHUNKS: Constexpr[int],
    HEAD: Constexpr[int],
    NUM_PUSH: Constexpr[int],
    SPLIT: Constexpr[int],
    GEMM: Constexpr[int],
    tile_m: Constexpr[int],
    tile_n: Constexpr[int],
    tile_k: Constexpr[int],
    m_warp: Constexpr[int],
    n_warp: Constexpr[int],
    group_m: Constexpr[int],
    issue_first: Constexpr[int],
    lds_cosched: Constexpr[int],
    seg_swizzle: Constexpr[int],
):
    block = m_warp * n_warp * WAVE
    arena_bytes = _check_arena(tile_m, tile_n, tile_k)
    op_rows = _push_op_rows(tile_m // SPLIT, K * EB, arena_bytes // (block // WAVE)) if NUM_PUSH else 0
    tiles = NUM_RANKS * (M // tile_m) * ((N + tile_n - 1) // tile_n) if GEMM else 0

    @flyc.kernel(name="ag_gemm_sdma_gfx1250", known_block_size=[block, 1, 1])
    def ag_gemm_sdma(
        arg_c: fx.Pointer,
        arg_a: fx.Pointer,
        arg_b: fx.Pointer,
        i64_heaps: fx.Int64,
        i64_bank_off: fx.Int64,
        i64_bank: fx.Int64,
        i64_flags: fx.Int64,
        i64_head_flags: fx.Int64,
        i64_epoch: fx.Int64,
    ):
        tid = fx.Int32(fx.thread_idx.x)
        bid = fx.Int32(fx.block_idx.x)
        arena = fx.SharedAllocator(static=False)
        arena.allocate(arena_bytes)
        if const_expr(NUM_PUSH > 0):
            if bid < fx.Int32(NUM_PUSH):
                _push_rows(
                    tid,
                    bid,
                    fx.Int32(_addr(arena.base_ptr)),
                    arg_a,
                    i64_heaps,
                    i64_bank_off,
                    i64_epoch,
                    M,
                    K,
                    NUM_RANKS,
                    RANK,
                    NUM_PUSH,
                    SPLIT,
                    op_rows,
                    tile_m,
                    block // WAVE,
                    HEAD,
                    AG_HEAD_FLAG_REGION,
                )
        if const_expr(GEMM):
            pid = bid - fx.Int32(NUM_PUSH)
            live = pid >= fx.Int32(0)
            _ag_tile(
                arena.base_ptr,
                live.select(pid, fx.Int32(0)),
                live,
                arg_c,
                arg_a,
                arg_b,
                i64_bank,
                i64_flags,
                i64_epoch,
                M,
                N,
                K,
                NUM_RANKS,
                RANK,
                CHUNKS,
                SPLIT if HEAD else 1,
                tile_m,
                tile_n,
                tile_k,
                m_warp,
                n_warp,
                group_m,
                issue_first,
                lds_cosched,
                "ag_gemm_sdma",
                seg_swizzle=seg_swizzle,
                HEAD=HEAD,
                i64_head_flags=i64_head_flags,
            )

    ag_gemm_sdma(
        arg_c, arg_a, arg_b, i64_heaps, i64_bank_off, i64_bank, i64_flags, i64_head_flags, i64_epoch
    ).launch(grid=(NUM_PUSH + tiles, 1, 1), block=(block, 1, 1), stream=stream)


_launch_ag_gemm_sdma.compile_hints["llvm_options"] = {"amdgpu-expert-scheduling-mode": True}


@ASTRewriter.transform
def _push_rows(
    tid,
    bid,
    lds_base,
    arg_a,
    i64_heaps,
    i64_bank_off,
    i64_epoch,
    M: int,
    K: int,
    NUM_RANKS: int,
    RANK: int,
    NUM_PUSH: int,
    SPLIT: int,
    OP_ROWS: int,
    tile_m: int,
    waves: int,
    MB_PUSH: int,
    FLAG_REGION: int,
):
    """Workgroup ``bid`` of ``NUM_PUSH``: units ``bid, bid + NUM_PUSH, ...`` of this rank's first ``MB_PUSH``
    m-blocks. Unit ``u`` is part ``u % SPLIT`` (``tile_m / SPLIT`` rows) of piece ``p = u // SPLIT``: m-block
    ``p // (R - 1)`` to peer ``rank + 1 + p % (R - 1)``, flag ``(rank * MB_PUSH + m-block) * SPLIT + part``
    in region ``FLAG_REGION``. Each wave moves ``OP_ROWS`` rows at a time through its own LDS
    buffer with the Tensor Data Mover: a copy through VGPRs keeps too little in flight for the latency
    to a peer (~8 GB/s per CU). A part's flag goes out once all its stores are done."""
    peers = NUM_RANKS - 1
    row_bytes = K * EB
    part_rows = tile_m // SPLIT
    op_bytes = OP_ROWS * row_bytes
    wave = rocdl.readfirstlane(T.i32, tid // fx.Int32(WAVE))
    buf = lds_base + wave * fx.Int32(op_bytes)
    u = bid
    while u < fx.Int32(MB_PUSH * peers * SPLIT):
        piece = u // fx.Int32(SPLIT)
        part = u % fx.Int32(SPLIT)
        mb = piece // fx.Int32(peers)
        dst = (fx.Int32(RANK + 1) + piece % fx.Int32(peers)) % fx.Int32(NUM_RANKS)
        heap = rocdl.readfirstlane(T.i64, ld(i64_heaps, dst, dtype=fx.T.i64))
        row0 = fx.Int64(mb * fx.Int32(tile_m) + part * fx.Int32(part_rows))
        src_addr = _addr(arg_a) + row0 * fx.Int64(row_bytes)
        dst_addr = heap + i64_bank_off + (fx.Int64(RANK * M) + row0) * fx.Int64(row_bytes)
        op = wave
        while op < fx.Int32(part_rows // OP_ROWS):
            off = fx.Int64(op) * fx.Int64(op_bytes)
            tdm_move_bytes(False, buf, src_addr + off, op_bytes)
            tdm_ops.tensor_wait(0)
            tdm_move_bytes(True, buf, dst_addr + off, op_bytes, CPOL_SYSTEM_STREAM)
            tdm_ops.tensor_wait(0)
            op = op + fx.Int32(waves)
        fx.gpu.barrier()
        if tid == fx.Int32(0):
            # every wave's stores are done (tensor_wait) and system scope
            st(
                heap + fx.Int64(FLAG_REGION * FLAG_REGION_BYTES),
                (fx.Int32(RANK * MB_PUSH) + mb) * fx.Int32(SPLIT) + part,
                i64_epoch,
                scope="sys",
            )
        u = u + fx.Int32(NUM_PUSH)


def _push_op_rows(part_rows: int, row_bytes: int, lds_per_wave: int) -> int:
    """Rows a wave moves per TDM op: the largest power of two dividing ``part_rows`` that fits its LDS."""
    if row_bytes > lds_per_wave:
        raise ValueError(f"a {row_bytes} B row does not fit a wave's {lds_per_wave} B of LDS")
    rows = 1
    while part_rows % (2 * rows) == 0 and 2 * rows * row_bytes <= lds_per_wave:
        rows *= 2
    return rows


@flyc.jit
def _launch_ag_gemm_cu(
    arg_c: fx.Pointer,
    arg_a: fx.Pointer,
    arg_b: fx.Pointer,
    stream: fx.Stream,
    i64_heaps: fx.Int64,
    i64_bank_off: fx.Int64,
    i64_bank: fx.Int64,
    i64_flags: fx.Int64,
    i64_epoch: fx.Int64,
    M: Constexpr[int],
    N: Constexpr[int],
    K: Constexpr[int],
    NUM_RANKS: Constexpr[int],
    RANK: Constexpr[int],
    NUM_PUSH: Constexpr[int],
    SPLIT: Constexpr[int],
    GEMM: Constexpr[int],
    tile_m: Constexpr[int],
    tile_n: Constexpr[int],
    tile_k: Constexpr[int],
    m_warp: Constexpr[int],
    n_warp: Constexpr[int],
    group_m: Constexpr[int],
    issue_first: Constexpr[int],
    lds_cosched: Constexpr[int],
):
    block = m_warp * n_warp * WAVE
    arena_bytes = _check_arena(tile_m, tile_n, tile_k)
    op_rows = _push_op_rows(tile_m // SPLIT, K * EB, arena_bytes // (block // WAVE))
    tiles = NUM_RANKS * (M // tile_m) * ((N + tile_n - 1) // tile_n) if GEMM else 0

    @flyc.kernel(name="ag_gemm_cu_gfx1250", known_block_size=[block, 1, 1])
    def ag_gemm_cu(
        arg_c: fx.Pointer,
        arg_a: fx.Pointer,
        arg_b: fx.Pointer,
        i64_heaps: fx.Int64,
        i64_bank_off: fx.Int64,
        i64_bank: fx.Int64,
        i64_flags: fx.Int64,
        i64_epoch: fx.Int64,
    ):
        tid = fx.Int32(fx.thread_idx.x)
        bid = fx.Int32(fx.block_idx.x)
        # the GEMM tile's arena, the pushing workgroups' TDM buffers before that
        arena = fx.SharedAllocator(static=False)
        arena.allocate(arena_bytes)
        if const_expr(NUM_PUSH > 0):
            if bid < fx.Int32(NUM_PUSH):
                _push_rows(
                    tid,
                    bid,
                    fx.Int32(_addr(arena.base_ptr)),
                    arg_a,
                    i64_heaps,
                    i64_bank_off,
                    i64_epoch,
                    M,
                    K,
                    NUM_RANKS,
                    RANK,
                    NUM_PUSH,
                    SPLIT,
                    op_rows,
                    tile_m,
                    block // WAVE,
                    M // tile_m,
                    AG_FLAG_REGION,
                )
        if const_expr(GEMM):
            # the pushing workgroups run a dead tile: the tile stays straight-line code (a dynamic
            # branch over its TDM pipeline is what faults intermittently, see dispatch_gemm_kernel)
            pid = bid - fx.Int32(NUM_PUSH)
            live = pid >= fx.Int32(0)
            _ag_tile(
                arena.base_ptr,
                live.select(pid, fx.Int32(0)),
                live,
                arg_c,
                arg_a,
                arg_b,
                i64_bank,
                i64_flags,
                i64_epoch,
                M,
                N,
                K,
                NUM_RANKS,
                RANK,
                M // tile_m,
                SPLIT,
                tile_m,
                tile_n,
                tile_k,
                m_warp,
                n_warp,
                group_m,
                issue_first,
                lds_cosched,
                "ag_gemm_cu",
                FLAG_STRIDE=M // tile_m,
            )

    ag_gemm_cu(arg_c, arg_a, arg_b, i64_heaps, i64_bank_off, i64_bank, i64_flags, i64_epoch).launch(
        grid=(NUM_PUSH + tiles, 1, 1), block=(block, 1, 1), stream=stream
    )


_launch_ag_gemm_cu.compile_hints["llvm_options"] = {"amdgpu-expert-scheduling-mode": True}

_COMPILED: dict = {}


def ag_gemm_sdma_bank_bytes(M: int, K: int, num_ranks: int) -> int:
    return num_ranks * M * K * EB


def _check_args(a, b, out, group, tile_m, tile_k):
    _require_gfx1250(a.device)
    M, K = a.shape
    N = b.shape[0]
    R = group.size()
    tile_k = tile_k or (128 if K % 128 == 0 else 64)
    assert a.dtype == b.dtype == torch.bfloat16 and b.shape[1] == K
    assert a.is_contiguous() and b.is_contiguous()
    assert K % tile_k == 0 and K // tile_k >= NUM_BUFFERS, "K must be a whole number of >= 2 k-tiles"
    assert M % tile_m == 0, f"M={M} must be a multiple of tile_m={tile_m}"
    if out is None:
        out = torch.empty(R * M, N, dtype=a.dtype, device=a.device)
    assert out.shape == (R * M, N) and out.is_contiguous() and out.dtype == a.dtype
    return M, N, K, tile_k, out


def _launch(launcher, args, num_constexpr):
    """``launcher(*args)``, compiled on first use; ``flyc.compile`` runs the launch itself, so the first
    call must not run it again (a kernel that bumps counters is not idempotent)."""
    key = (launcher,) + args[-num_constexpr:]
    fn = _COMPILED.get(key)
    if fn is None:
        _COMPILED[key] = flyc.compile(launcher, *args)
    else:
        fn(*args)


def ag_gemm_sdma(
    a: torch.Tensor,
    b: torch.Tensor,
    group: dist.ProcessGroup,
    *,
    out: torch.Tensor | None = None,
    chunks: int = 2,
    tile_m: int = 256,
    tile_n: int = 256,
    tile_k: int = 0,
    m_warp: int = 4,
    n_warp: int = 2,
    group_m: int = 16,
    issue_first: int = 1,
    lds_cosched: int = -1,
    seg_swizzle: int = -1,
    head: int = 0,
    num_push: int = 48,
    split: int = 4,
    parts: str = "all",
) -> torch.Tensor:
    """``all_gather(a) @ b.T`` over ``group``: ``a`` ``[M, K]`` per rank, ``b`` ``[N, K]``, the result
    ``[R * M, N]`` in rank-major row order. ``chunks`` pieces per peer push; ``M`` must be a
    multiple of ``chunks * tile_m``.
    ``head`` > 0: ``num_push`` workgroups of the launch push the first ``head`` m-blocks in ``split``
    parts each (``ag_gemm_cu``'s pushes) while the copy engines push the other ``M / tile_m - head`` in
    ``chunks`` pieces (a multiple of ``chunks``). The first peer rows then land within microseconds,
    without the copy engines' ~30 µs per piece. ``tile_k`` 0 is 128 when it divides K, else 64. ``issue_first`` and
    ``lds_cosched`` are ``nt_gemm_tile``'s (``lds_cosched`` -1: wherever the tile allows it).
    ``seg_swizzle`` is ``_ag_tile``'s; -1 turns it on for ``N <= 8192``: a chunk segment's GEMM then
    takes at most ~3x its copy, so a group straddling two chunks can wait. With bigger ``N`` every chunk
    lands long before its tiles start and the global order reuses ``b`` better.

    ``parts`` splits the op for benchmarks: ``"gemm"`` runs the launch alone with no tile waiting
    (peer rows are whatever the bank holds), ``"comm"`` only the pushes; either leaves ``out`` wrong."""
    assert parts in ("all", "gemm", "comm")
    M, N, K, tile_k, out = _check_args(a, b, out, group, tile_m, tile_k)
    R, rank = group.size(), group.rank()
    mb_local = M // tile_m
    assert 0 <= head < mb_local and (mb_local - head) % chunks == 0, (
        f"M / tile_m - head = {mb_local - head} must be a positive multiple of chunks = {chunks}"
    )
    assert 1 <= chunks <= MAX_CHUNKS and R * MAX_CHUNKS <= 1 << 15
    if head:
        assert num_push > 0 and tile_m % split == 0 and R * head * split <= 1 << 15

    pusher = get_sdma_pusher(group, ag_gemm_sdma_bank_bytes(M, K, R))
    epoch = pusher.begin() if parts != "gemm" else pusher.epoch
    constexprs = (
        M,
        N,
        K,
        R,
        rank,
        chunks,
        head,
        num_push if head and parts != "gemm" else 0,
        split if head else 1,
        int(parts != "comm"),
        tile_m,
        tile_n,
        tile_k,
        m_warp,
        n_warp,
        group_m,
        int(issue_first),
        resolve_lds_cosched(lds_cosched, issue_first, tile_m, tile_n, m_warp, n_warp),
        int(N <= 8192) if seg_swizzle < 0 else int(seg_swizzle),
    )
    args = (
        _as_ptr(out),
        _as_ptr(a),
        _as_ptr(b),
        torch.cuda.current_stream(),
        pusher.ws.peer_ptrs.data_ptr(),
        pusher.bank_addr(rank, epoch) - pusher.heaps[rank],
        pusher.bank_addr(rank, epoch),
        pusher.flag_addr(rank, AG_FLAG_REGION),
        pusher.flag_addr(rank, AG_HEAD_FLAG_REGION),
        epoch if parts != "gemm" else 0,
    ) + constexprs
    if parts != "comm" or head:
        _launch(_launch_ag_gemm_sdma, args, len(constexprs))
    if parts == "gemm":
        return out

    head_bytes = head * tile_m * K * EB
    chunk_bytes = (M - head * tile_m) // chunks * K * EB
    for c in range(chunks):
        off = rank * M * K * EB + head_bytes + c * chunk_bytes
        pusher.push(
            [pusher.bank_addr(p, epoch) + off for p in pusher.peers],
            a.data_ptr() + head_bytes + c * chunk_bytes,
            chunk_bytes,
            [pusher.flag_addr(p, AG_FLAG_REGION) + (rank * MAX_CHUNKS + c) * 8 for p in pusher.peers],
        )
    pusher.join()
    return out


class _CuEpochs:
    """The host-side epoch of the CU path's workspace (a new workspace restarts at 1)."""

    def __init__(self, ws):
        self.ws = ws
        self.epoch = 0


_CU_EPOCHS: dict = {}


def ag_gemm_cu(
    a: torch.Tensor,
    b: torch.Tensor,
    group: dist.ProcessGroup,
    *,
    out: torch.Tensor | None = None,
    num_push: int = 48,
    split: int = 4,
    tile_m: int = 256,
    tile_n: int = 256,
    tile_k: int = 0,
    m_warp: int = 4,
    n_warp: int = 2,
    group_m: int = 16,
    issue_first: int = 1,
    lds_cosched: int = -1,
    parts: str = "all",
) -> torch.Tensor:
    """``ag_gemm_sdma`` with the all-gather on ``num_push`` compute units of the GEMM's launch, each
    ``tile_m``-row piece to a peer in ``split`` parts (``split`` divides ``tile_m``) on different workgroups.

    ``parts``: ``"gemm"`` launches the tiles alone with no waiting, ``"comm"`` the pushing workgroups
    alone; either leaves ``out`` wrong."""
    assert parts in ("all", "gemm", "comm")
    M, N, K, tile_k, out = _check_args(a, b, out, group, tile_m, tile_k)
    R, rank = group.size(), group.rank()
    assert tile_m % split == 0 and R * (M // tile_m) * split <= 1 << 15

    ws = get_collective_gemm_workspace(group, ag_gemm_sdma_bank_bytes(M, K, R), name="gfx1250_cu")
    state = _CU_EPOCHS.get(group.group_name)
    if state is None or state.ws is not ws:
        state = _CU_EPOCHS[group.group_name] = _CuEpochs(ws)
    if parts != "gemm":
        state.epoch += 1
    epoch = state.epoch
    bank_off = FLAG_BYTES + (epoch & 1) * ws.bank_bytes
    heap = ws.symm_mem.buffer_ptrs[rank]
    constexprs = (
        M,
        N,
        K,
        R,
        rank,
        num_push if parts != "gemm" else 0,
        split,
        int(parts != "comm"),
        tile_m,
        tile_n,
        tile_k,
        m_warp,
        n_warp,
        group_m,
        int(issue_first),
        resolve_lds_cosched(lds_cosched, issue_first, tile_m, tile_n, m_warp, n_warp),
    )
    args = (
        _as_ptr(out),
        _as_ptr(a),
        _as_ptr(b),
        torch.cuda.current_stream(),
        ws.peer_ptrs.data_ptr(),
        bank_off,
        heap + bank_off,
        heap + AG_FLAG_REGION * FLAG_REGION_BYTES,
        epoch if parts != "gemm" else 0,
    ) + constexprs
    _launch(_launch_ag_gemm_cu, args, len(constexprs))
    return out
