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

"""GEMM + reduce-scatter for gfx1250: ``out = reduce_scatter(a @ b.T)``.

Every rank holds ``a`` ``[R * M, K]`` (its slice of the reduction dimension, all ``R * M`` rows,
rank-major) and ``b`` ``[N, K]``; rank ``r`` gets ``out`` ``[M, N]``, the sum over ranks of their
partial products' rows ``r * M ..``. A rank computes the peers' rows first and its own rows last; an
own tile adds the peers' partials of the same tile, received into its bank, before its store (the
bf16 partials summed in fp32):

    ``gemm_rs_sdma``  one launch computes the peers' rows chunk by chunk (row chunk ``c`` of every
                      peer) into a staging buffer, then the own rows. A finished peer tile bumps its
                      chunk's counter; the copy stream, waiting on the counters in the command
                      processor, moves each completed chunk into the peers' banks with the copy
                      engines (``sdma.py``) while the launch goes on, and raises the flag
                      ``(src, chunk)``. An own tile waits for its flags only after its main loop,
                      which runs while the last chunks' copies are still landing. No compute unit
                      copies.
    ``gemm_rs_cu``    one launch, the peers' m-blocks interleaved, then the own ones; a peer tile
                      stores its result straight into the peer's bank over XGMI and raises the
                      flag ``(src, tile)`` its own tile waits for.
"""

import flydsl.compiler as flyc
import flydsl.expr as fx
import torch
import torch.distributed as dist
from flydsl.expr import const_expr, rocdl
from flydsl.expr.typing import Constexpr, T

from primus_turbo.flydsl.fused_collective_gemm.gfx1250 import ag_gemm_kernel as _ag
from primus_turbo.flydsl.fused_collective_gemm.gfx1250.ag_gemm_kernel import (
    _addr,
    _check_arena,
    _launch,
)
from primus_turbo.flydsl.fused_collective_gemm.gfx1250.sdma import (
    NUM_COUNTERS,
    get_sdma_pusher,
)
from primus_turbo.flydsl.fused_collective_gemm.workspace import (
    FLAG_BYTES,
    FLAG_REGION_BYTES,
    FLAGS_PER_REGION,
    get_collective_gemm_workspace,
)
from primus_turbo.flydsl.grouped_gemm.grouped_gemm_bf16_kernel_gfx1250 import (
    _as_ptr,
    _require_gfx1250,
)
from primus_turbo.flydsl.mega.gfx1250.bf16.gemm_nt_tile import (
    EB,
    NUM_BUFFERS,
    WAVE,
    nt_gemm_tile,
    resolve_lds_cosched,
)
from primus_turbo.flydsl.mega.gfx1250.ep_intranode import spin_until_flag_reaches
from primus_turbo.flydsl.mega.gfx1250.prims import (
    CPOL_SYSTEM,
    CPOL_SYSTEM_STREAM,
    atomic_add,
    ld,
    st,
    wait_mem_all,
)

RS_FLAG_REGION = 1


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


def _tile(
    arena_base,
    live,
    arg_a,
    arg_b,
    a_row,
    blk_n,
    c_addr,
    M: int,
    N: int,
    K: int,
    NUM_RANKS: int,
    tile_m: int,
    tile_n: int,
    tile_k: int,
    m_warp: int,
    n_warp: int,
    issue_first: int,
    lds_cosched: int,
    c_cache_modifier: int = 0,
    adds=(),
    add_rows=None,
    add_wait=None,
):
    """``tile_m x tile_n`` block ``(a_row, blk_n)`` of ``a @ b.T`` (plus ``adds``, read after ``add_wait``,
    see ``nt_gemm_tile``) to ``c_addr``."""
    nt_gemm_tile(
        arena_base,
        gA_base=fx.recast_iter(fx.Int8, arg_a),
        lda=K,
        a_row0=a_row,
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
        c_cache_modifier=c_cache_modifier,
        issue_first=bool(issue_first),
        lds_cosched=bool(lds_cosched),
        c_add_addrs=adds,
        c_add_rows=add_rows,
        c_add_cache_modifier=CPOL_SYSTEM,
        c_add_wait=add_wait,
    )


def _part_addr(base, row, blk_n, N: int):
    return base + (fx.Int64(row) * fx.Int64(N) + fx.Int64(blk_n)) * fx.Int64(EB)


@flyc.jit
def _launch_rs_sdma(
    arg_out: fx.Pointer,
    arg_stage: fx.Pointer,
    arg_a: fx.Pointer,
    arg_b: fx.Pointer,
    stream: fx.Stream,
    i64_bank: fx.Int64,
    i64_flags: fx.Int64,
    i64_counters: fx.Int64,
    i64_epoch: fx.Int64,
    M: Constexpr[int],
    N: Constexpr[int],
    K: Constexpr[int],
    NUM_RANKS: Constexpr[int],
    RANK: Constexpr[int],
    CHUNKS: Constexpr[int],
    COMM: Constexpr[int],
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
    mb_local = M // tile_m
    mb_chunk = mb_local // CHUNKS
    n_blocks = (N + tile_n - 1) // tile_n
    peers = NUM_RANKS - 1
    srcs = [(RANK + 1 + i) % NUM_RANKS for i in range(peers)]

    @flyc.kernel(name="gemm_rs_sdma_gfx1250", known_block_size=[block, 1, 1])
    def gemm_rs_sdma(
        arg_out: fx.Pointer,
        arg_stage: fx.Pointer,
        arg_a: fx.Pointer,
        arg_b: fx.Pointer,
        i64_bank: fx.Int64,
        i64_flags: fx.Int64,
        i64_counters: fx.Int64,
        i64_epoch: fx.Int64,
    ):
        arena = fx.SharedAllocator(static=False)
        arena.allocate(arena_bytes)
        # tiles: chunk c of peer rank + 1, rank + 2, ... for c = 0, 1, ..., then the own chunks in the same
        # order, with GROUP_M super-tiles inside each chunk so a chunk's tiles finish before the next
        # chunk's (an own tile waiting for a late chunk would otherwise hold its compute unit while
        # earlier chunks' own tiles queue behind it)
        pid = fx.Int32(fx.block_idx.x)
        peer_tiles = fx.Int32(peers * mb_local * n_blocks)
        own = pid >= peer_tiles
        peer = pid < peer_tiles
        seg_tiles = fx.Int32(peers * mb_chunk * n_blocks)
        own_seg_tiles = fx.Int32(mb_chunk * n_blocks)
        q = pid - peer_tiles
        lp, nbp = _tile_mn(pid % seg_tiles, peers * mb_chunk, n_blocks, group_m)
        lo, nbo = _tile_mn(q % own_seg_tiles, mb_chunk, n_blocks, group_m)
        nb = own.select(nbo, nbp)
        s = lp // fx.Int32(mb_chunk)  # staging slot s holds peer rank + 1 + s's M rows
        chunk = own.select(q // own_seg_tiles, pid // seg_tiles)
        mb = chunk * fx.Int32(mb_chunk) + own.select(lo, lp % fx.Int32(mb_chunk))
        dst = own.select(fx.Int32(RANK), (fx.Int32(RANK + 1) + s) % fx.Int32(NUM_RANKS))
        row = mb * fx.Int32(tile_m)
        blk_n = nb * fx.Int32(tile_n)
        tid = fx.Int32(fx.thread_idx.x)

        def wait_parts():
            if const_expr(COMM):
                if (tid < fx.Int32(peers)) & own:
                    src = (fx.Int32(RANK + 1) + tid) % fx.Int32(NUM_RANKS)
                    spin_until_flag_reaches(
                        i64_flags, src * fx.Int32(CHUNKS) + chunk, i64_epoch, "sys", RANK, "gemm_rs_sdma"
                    )
                fx.gpu.barrier()

        _tile(
            arena.base_ptr,
            fx.Int32(fx.block_idx.x) >= fx.Int32(0),
            arg_a,
            arg_b,
            dst * fx.Int32(M) + row,
            blk_n,
            own.select(
                _part_addr(_addr(arg_out), row, blk_n, N),
                _part_addr(_addr(arg_stage), s * fx.Int32(M) + row, blk_n, N),
            ),
            M,
            N,
            K,
            NUM_RANKS,
            tile_m,
            tile_n,
            tile_k,
            m_warp,
            n_warp,
            issue_first,
            lds_cosched,
            c_cache_modifier=CPOL_SYSTEM_STREAM,
            adds=[_part_addr(i64_bank, fx.Int32(src * M) + row, blk_n, N) for src in srcs],
            add_rows=own.select(fx.Int32(tile_m), fx.Int32(0)),
            add_wait=wait_parts,
        )
        # the stores are system scope; once retired in every wave the copy engines may read the tile
        wait_mem_all()
        fx.gpu.barrier()
        if (tid == fx.Int32(0)) & peer:
            atomic_add(i64_counters, chunk, fx.Int64(1), scope="sys")

    gemm_rs_sdma(arg_out, arg_stage, arg_a, arg_b, i64_bank, i64_flags, i64_counters, i64_epoch).launch(
        grid=(NUM_RANKS * mb_local * n_blocks, 1, 1), block=(block, 1, 1), stream=stream
    )


@flyc.jit
def _launch_rs_cu(
    arg_out: fx.Pointer,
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
    COMM: Constexpr[int],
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
    mb_local = M // tile_m
    n_blocks = (N + tile_n - 1) // tile_n
    peers = NUM_RANKS - 1
    srcs = [(RANK + 1 + i) % NUM_RANKS for i in range(peers)]

    @flyc.kernel(name="gemm_rs_cu_gfx1250", known_block_size=[block, 1, 1])
    def gemm_rs_cu(
        arg_out: fx.Pointer,
        arg_a: fx.Pointer,
        arg_b: fx.Pointer,
        i64_heaps: fx.Int64,
        i64_bank_off: fx.Int64,
        i64_bank: fx.Int64,
        i64_flags: fx.Int64,
        i64_epoch: fx.Int64,
    ):
        arena = fx.SharedAllocator(static=False)
        arena.allocate(arena_bytes)
        lm, nb = _tile_mn(fx.Int32(fx.block_idx.x), NUM_RANKS * mb_local, n_blocks, group_m)
        # m-blocks: block i of peers rank + 1, rank + 2, ... for i = 0, 1, ..., then the own ones
        own = lm >= fx.Int32(peers * mb_local)
        peer = lm < fx.Int32(peers * mb_local)
        mb = own.select(lm - fx.Int32(peers * mb_local), lm // fx.Int32(peers))
        dst = own.select(fx.Int32(RANK), (fx.Int32(RANK + 1) + lm % fx.Int32(peers)) % fx.Int32(NUM_RANKS))
        row = mb * fx.Int32(tile_m)
        blk_n = nb * fx.Int32(tile_n)
        tile_idx = mb * fx.Int32(n_blocks) + nb
        tid = fx.Int32(fx.thread_idx.x)
        if const_expr(COMM):
            heap = rocdl.readfirstlane(T.i64, ld(i64_heaps, dst, dtype=fx.T.i64))
            peer_c = _part_addr(heap + i64_bank_off, fx.Int32(RANK * M) + row, blk_n, N)
            # before the main loop: waiting before the adds, as the SDMA own launch does, is slower
            # here, where own tiles share the launch with peer tiles still storing
            if (tid < fx.Int32(peers)) & own:
                src = (fx.Int32(RANK + 1) + tid) % fx.Int32(NUM_RANKS)
                spin_until_flag_reaches(
                    i64_flags,
                    src * fx.Int32(mb_local * n_blocks) + tile_idx,
                    i64_epoch,
                    "sys",
                    RANK,
                    "gemm_rs_cu",
                )
            fx.gpu.barrier()
        else:
            peer_c = _part_addr(i64_bank, dst * fx.Int32(M) + row, blk_n, N)
        _tile(
            arena.base_ptr,
            fx.Int32(fx.block_idx.x) >= fx.Int32(0),
            arg_a,
            arg_b,
            dst * fx.Int32(M) + row,
            blk_n,
            own.select(_part_addr(_addr(arg_out), row, blk_n, N), peer_c),
            M,
            N,
            K,
            NUM_RANKS,
            tile_m,
            tile_n,
            tile_k,
            m_warp,
            n_warp,
            issue_first,
            lds_cosched,
            c_cache_modifier=CPOL_SYSTEM_STREAM,
            adds=[_part_addr(i64_bank, fx.Int32(src * M) + row, blk_n, N) for src in srcs],
            add_rows=own.select(fx.Int32(tile_m), fx.Int32(0)),
        )
        if const_expr(COMM):
            # the stores are system scope; once retired in every wave the peer may read the tile
            wait_mem_all()
            fx.gpu.barrier()
            if (tid == fx.Int32(0)) & peer:
                st(
                    heap + fx.Int64(RS_FLAG_REGION * FLAG_REGION_BYTES),
                    fx.Int32(RANK * mb_local * n_blocks) + tile_idx,
                    i64_epoch,
                    scope="sys",
                )

    gemm_rs_cu(arg_out, arg_a, arg_b, i64_heaps, i64_bank_off, i64_bank, i64_flags, i64_epoch).launch(
        grid=(NUM_RANKS * mb_local * n_blocks, 1, 1), block=(block, 1, 1), stream=stream
    )


for _launcher in (_launch_rs_sdma, _launch_rs_cu):
    _launcher.compile_hints["llvm_options"] = {"amdgpu-expert-scheduling-mode": True}


def gemm_rs_bank_bytes(M: int, N: int, num_ranks: int) -> int:
    return num_ranks * M * N * EB


def _check_args(a, b, out, group, tile_m, tile_k):
    _require_gfx1250(a.device)
    R = group.size()
    rows, K = a.shape
    N = b.shape[0]
    tile_k = tile_k or (128 if K % 128 == 0 else 64)
    assert a.dtype == b.dtype == torch.bfloat16 and b.shape[1] == K
    assert a.is_contiguous() and b.is_contiguous()
    assert K % tile_k == 0 and K // tile_k >= NUM_BUFFERS, "K must be a whole number of >= 2 k-tiles"
    assert rows % (R * tile_m) == 0, f"rows={rows} must be a multiple of world size * tile_m = {R * tile_m}"
    assert N % 2 == 0
    M = rows // R
    if out is None:
        out = torch.empty(M, N, dtype=a.dtype, device=a.device)
    assert out.shape == (M, N) and out.is_contiguous() and out.dtype == a.dtype
    return M, N, K, tile_k, out


def _tile_constexprs(tile_m, tile_n, tile_k, m_warp, n_warp, group_m, issue_first, lds_cosched):
    return (
        tile_m,
        tile_n,
        tile_k,
        m_warp,
        n_warp,
        group_m,
        int(issue_first),
        resolve_lds_cosched(lds_cosched, issue_first, tile_m, tile_n, m_warp, n_warp),
    )


def default_rs_chunks(M: int, K: int, tile_m: int = 256) -> int:
    """``gemm_rs_sdma``'s copies per peer: one per 2048 rows (at least 2) when ``K`` (per rank) is at
    least 2048, else 2. Copy time over GEMM time goes as 1 / K; from K = 2048 the copies take at most
    ~70% of the GEMM, and starting them earlier hides more than each extra chunk's ~22 µs of copy
    commands costs. Shorter K is copy-bound, where extra chunks only add those commands. Lowered until
    ``M`` splits into whole ``tile_m`` blocks per chunk."""
    chunks = max(2, M // 2048) if K >= 2048 else 2
    while chunks > 1 and M % (chunks * tile_m):
        chunks -= 1
    return chunks


def gemm_rs_sdma(
    a: torch.Tensor,
    b: torch.Tensor,
    group: dist.ProcessGroup,
    *,
    out: torch.Tensor | None = None,
    chunks: int | None = None,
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
    """``reduce_scatter(a @ b.T)`` over ``group``: ``a`` ``[R * M, K]``, ``b`` ``[N, K]``, the result this
    rank's ``[M, N]`` rows of the sum. One launch; ``chunks`` copies per peer, each started by the
    copy stream as soon as the launch has finished that row chunk of every peer; ``M`` must be a
    multiple of ``chunks * tile_m``. ``chunks`` None picks ``default_rs_chunks``. ``tile_k`` 0 is 128
    when it divides K, else 64.

    ``parts`` splits the op for benchmarks: ``"gemm"`` runs the launch alone with no waiting (the
    received partials are whatever the bank holds), ``"comm"`` only the copies; either leaves ``out``
    wrong."""
    assert parts in ("all", "gemm", "comm")
    M, N, K, tile_k, out = _check_args(a, b, out, group, tile_m, tile_k)
    R, rank = group.size(), group.rank()
    if chunks is None:
        chunks = default_rs_chunks(M, K, tile_m)
    assert M % (chunks * tile_m) == 0, f"M={M} must be a multiple of chunks * tile_m = {chunks * tile_m}"
    assert R * chunks <= FLAGS_PER_REGION and chunks <= NUM_COUNTERS

    pusher = get_sdma_pusher(group, gemm_rs_bank_bytes(M, N, R))
    epoch = pusher.begin() if parts != "gemm" else pusher.epoch
    tiles = _tile_constexprs(tile_m, tile_n, tile_k, m_warp, n_warp, group_m, issue_first, lds_cosched)
    stage = torch.empty((R - 1) * M, N, dtype=a.dtype, device=a.device)
    if parts != "comm":
        args = (
            _as_ptr(out),
            _as_ptr(stage),
            _as_ptr(a),
            _as_ptr(b),
            torch.cuda.current_stream(),
            pusher.bank_addr(rank, epoch),
            pusher.flag_addr(rank, RS_FLAG_REGION),
            pusher.counters.data_ptr(),
            epoch,
            M,
            N,
            K,
            R,
            rank,
            chunks,
            int(parts == "all"),
        ) + tiles
        _launch(_launch_rs_sdma, args, 7 + len(tiles))
        pusher.add_counts([(R - 1) * (M // tile_m // chunks) * ((N + tile_n - 1) // tile_n)] * chunks)
    if parts != "gemm":
        chunk_rows = M // chunks
        for c in range(chunks):
            if parts == "all":
                pusher.after_counter(c)
            off = (rank * M + c * chunk_rows) * N * EB
            pusher.push(
                [pusher.bank_addr(p, epoch) + off for p in pusher.peers],
                [stage.data_ptr() + (s * M + c * chunk_rows) * N * EB for s in range(R - 1)],
                chunk_rows * N * EB,
                [pusher.flag_addr(p, RS_FLAG_REGION) + (rank * chunks + c) * 8 for p in pusher.peers],
            )
        pusher.join()
    return out


def gemm_rs_cu(
    a: torch.Tensor,
    b: torch.Tensor,
    group: dist.ProcessGroup,
    *,
    out: torch.Tensor | None = None,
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
    """``gemm_rs_sdma`` in one launch, each peer tile storing its result into the peer's bank itself.

    ``parts``: ``"gemm"`` stores the peer tiles into this rank's own bank with no flag and no waiting;
    it leaves ``out`` wrong. There is no ``"comm"``: the copies are the tiles' stores."""
    assert parts in ("all", "gemm")
    M, N, K, tile_k, out = _check_args(a, b, out, group, tile_m, tile_k)
    R, rank = group.size(), group.rank()
    n_blocks = (N + tile_n - 1) // tile_n
    assert R * (M // tile_m) * n_blocks <= FLAGS_PER_REGION

    ws = get_collective_gemm_workspace(group, gemm_rs_bank_bytes(M, N, R), name="gfx1250_cu")
    state = _ag._CU_EPOCHS.get(group.group_name)
    if state is None or state.ws is not ws:
        state = _ag._CU_EPOCHS[group.group_name] = _ag._CuEpochs(ws)
    if parts == "all":
        state.epoch += 1
    epoch = state.epoch
    bank_off = FLAG_BYTES + (epoch & 1) * ws.bank_bytes
    heap = ws.symm_mem.buffer_ptrs[rank]
    tiles = _tile_constexprs(tile_m, tile_n, tile_k, m_warp, n_warp, group_m, issue_first, lds_cosched)
    args = (
        _as_ptr(out),
        _as_ptr(a),
        _as_ptr(b),
        torch.cuda.current_stream(),
        ws.peer_ptrs.data_ptr(),
        bank_off,
        heap + bank_off,
        heap + RS_FLAG_REGION * FLAG_REGION_BYTES,
        epoch,
        M,
        N,
        K,
        R,
        rank,
        int(parts == "all"),
    ) + tiles
    _launch(_launch_rs_cu, args, 6 + len(tiles))
    return out
