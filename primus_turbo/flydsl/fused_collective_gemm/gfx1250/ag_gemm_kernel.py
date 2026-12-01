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

"""All-gather + GEMM for gfx1250 with SDMA pushes: ``out = all_gather(a) @ b.T``.

Every rank holds ``a`` ``[M, K]``, its ``M`` rows of the gathered ``[R * M, K]`` (rank-major), and
the full ``b`` ``[N, K]``. The copy engines push the rows to every peer's bank in ``CHUNKS`` pieces,
each followed by its flag ``(src, chunk)`` (``sdma.py``); no compute unit takes part in the
all-gather.

One launch of the GEMM, one ``tile_m x tile_n`` tile per workgroup (``nt_gemm_tile``), in the order
the rows become available: this rank's own rows first, read straight from ``a``, then chunk by chunk
the peers' rows, each tile reading them from the bank once its flag holds the call's epoch.
"""

import flydsl.compiler as flyc
import flydsl.expr as fx
import torch
import torch.distributed as dist
from flydsl.expr import rocdl
from flydsl.expr.typing import Constexpr, T

from primus_turbo.flydsl.fused_collective_gemm.gfx1250.sdma import get_sdma_pusher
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

AG_FLAG_REGION = 0


def _addr(p):
    return fx.Int64(fx.ptrtoint(p))


@flyc.jit
def _launch_ag_gemm_sdma(
    arg_c: fx.Pointer,
    arg_a: fx.Pointer,
    arg_b: fx.Pointer,
    stream: fx.Stream,
    i64_bank: fx.Int64,
    i64_flags: fx.Int64,
    i64_epoch: fx.Int64,
    M: Constexpr[int],
    N: Constexpr[int],
    K: Constexpr[int],
    NUM_RANKS: Constexpr[int],
    RANK: Constexpr[int],
    CHUNKS: Constexpr[int],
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
    arena_bytes = tile_geometry(tile_m, tile_n, tile_k)[3]
    if arena_bytes > GFX1250_LDS_BYTES:
        raise ValueError(f"LDS arena {arena_bytes} B exceeds {GFX1250_LDS_BYTES} B")
    mb_local = M // tile_m
    mb_chunk = mb_local // CHUNKS
    m_blocks = NUM_RANKS * mb_local
    n_blocks = (N + tile_n - 1) // tile_n

    @flyc.kernel(name="ag_gemm_sdma_gfx1250", known_block_size=[block, 1, 1])
    def ag_gemm_sdma(
        arg_c: fx.Pointer,
        arg_a: fx.Pointer,
        arg_b: fx.Pointer,
        i64_bank: fx.Int64,
        i64_flags: fx.Int64,
        i64_epoch: fx.Int64,
    ):
        arena = fx.SharedAllocator(static=False)
        arena.allocate(arena_bytes)

        # GROUP_M super-tiles over the m-blocks in arrival order
        pid = fx.Int32(fx.block_idx.x)
        num_pid_in_group = fx.Int32(group_m * n_blocks)
        first_m = (pid // num_pid_in_group) * fx.Int32(group_m)
        rest_m = fx.Int32(m_blocks) - first_m
        group_size_m = (rest_m < fx.Int32(group_m)).select(rest_m, fx.Int32(group_m))
        pid_in_group = pid % num_pid_in_group
        lm = rocdl.readfirstlane(T.i32, first_m + pid_in_group % group_size_m)
        block_n = rocdl.readfirstlane(T.i32, pid_in_group // group_size_m)

        # arrival order: own m-blocks, then chunk c of peers rank + 1, rank + 2, ... for c = 0, 1, ...
        own = lm < fx.Int32(mb_local)
        r = own.select(fx.Int32(0), lm - fx.Int32(mb_local))
        per_chunk = fx.Int32((NUM_RANKS - 1) * mb_chunk)
        chunk = r // per_chunk
        q = r % per_chunk
        peer = (fx.Int32(RANK + 1) + q // fx.Int32(mb_chunk)) % fx.Int32(NUM_RANKS)
        src = own.select(fx.Int32(RANK), peer)
        mb_src = own.select(lm, chunk * fx.Int32(mb_chunk) + q % fx.Int32(mb_chunk))
        m_row = src * fx.Int32(M) + mb_src * fx.Int32(tile_m)

        if (fx.Int32(fx.thread_idx.x) == fx.Int32(0)) & (lm >= fx.Int32(mb_local)):
            spin_until_flag_reaches(
                i64_flags,
                src * fx.Int32(CHUNKS) + chunk,
                i64_epoch,
                "sys",
                RANK,
                "ag_gemm_sdma",
            )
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
            arena.base_ptr,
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
            live=pid >= fx.Int32(0),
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

    ag_gemm_sdma(arg_c, arg_a, arg_b, i64_bank, i64_flags, i64_epoch).launch(
        grid=(m_blocks * n_blocks, 1, 1), block=(block, 1, 1), stream=stream
    )


_launch_ag_gemm_sdma.compile_hints["llvm_options"] = {"amdgpu-expert-scheduling-mode": True}

_COMPILED: dict = {}
_CONSTEXPR0 = 7


def ag_gemm_sdma_bank_bytes(M: int, K: int, num_ranks: int) -> int:
    return num_ranks * M * K * EB


def ag_gemm_sdma(
    a: torch.Tensor,
    b: torch.Tensor,
    group: dist.ProcessGroup,
    *,
    out: torch.Tensor | None = None,
    chunks: int = 4,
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
    """``all_gather(a) @ b.T`` over ``group``: ``a`` ``[M, K]`` per rank, ``b`` ``[N, K]``, the result
    ``[R * M, N]`` in rank-major row order. ``chunks`` pieces per peer push; ``M`` must be a
    multiple of ``chunks * tile_m``. ``tile_k`` 0 is 128 when it divides K, else 64. ``issue_first`` and
    ``lds_cosched`` are ``nt_gemm_tile``'s (``lds_cosched`` -1: wherever the tile allows it).

    ``parts`` splits the op for benchmarks: ``"gemm"`` runs the launch alone with no tile waiting
    (peer rows are whatever the bank holds), ``"comm"`` only the pushes; either leaves ``out`` wrong."""
    assert parts in ("all", "gemm", "comm")
    _require_gfx1250(a.device)
    M, K = a.shape
    N = b.shape[0]
    R, rank = group.size(), group.rank()
    tile_k = tile_k or (128 if K % 128 == 0 else 64)
    assert a.dtype == b.dtype == torch.bfloat16 and b.shape[1] == K
    assert a.is_contiguous() and b.is_contiguous()
    assert M % (chunks * tile_m) == 0, f"M={M} must be a multiple of chunks * tile_m = {chunks * tile_m}"
    assert K % tile_k == 0 and K // tile_k >= NUM_BUFFERS, "K must be a whole number of >= 2 k-tiles"
    assert R * chunks <= 1 << 15
    if out is None:
        out = torch.empty(R * M, N, dtype=a.dtype, device=a.device)
    assert out.shape == (R * M, N) and out.is_contiguous() and out.dtype == a.dtype

    pusher = get_sdma_pusher(group, ag_gemm_sdma_bank_bytes(M, K, R))
    epoch = pusher.begin() if parts != "gemm" else pusher.epoch
    args = (
        _as_ptr(out),
        _as_ptr(a),
        _as_ptr(b),
        torch.cuda.current_stream(),
        pusher.bank_addr(rank, epoch),
        pusher.flag_addr(rank, AG_FLAG_REGION),
        epoch if parts == "all" else 0,
        M,
        N,
        K,
        R,
        rank,
        chunks,
        tile_m,
        tile_n,
        tile_k,
        m_warp,
        n_warp,
        group_m,
        int(issue_first),
        resolve_lds_cosched(lds_cosched, issue_first, tile_m, tile_n, m_warp, n_warp),
    )
    key = args[_CONSTEXPR0:]
    fn = _COMPILED.get(key)
    if fn is None:
        fn = flyc.compile(_launch_ag_gemm_sdma, *args)
        _COMPILED[key] = fn
    if parts != "comm":
        fn(*args)
    if parts == "gemm":
        return out

    chunk_bytes = M // chunks * K * EB
    for c in range(chunks):
        off = rank * M * K * EB + c * chunk_bytes
        pusher.push(
            [pusher.bank_addr(p, epoch) + off for p in pusher.peers],
            a.data_ptr() + c * chunk_bytes,
            chunk_bytes,
            [pusher.flag_addr(p, AG_FLAG_REGION) + (rank * chunks + c) * 8 for p in pusher.peers],
        )
    pusher.join()
    return out
