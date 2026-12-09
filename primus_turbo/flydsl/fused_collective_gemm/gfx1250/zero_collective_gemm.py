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

"""Zero* collective GEMMs for gfx1250: the collective on the SDMA copy engines, posted by the GPU.

Zero: neither a compute unit nor the host moves the collective's data. ``ag_gemm_sdma`` and
``gemm_rs_sdma`` issue their copies from the host (``hipMemcpyBatchAsync`` on a copy stream, gated
on the GEMM's tile counters by ``hipStreamWaitValue64``); here a small kernel ahead of the GEMM on
the current stream writes the SDMA packets into user-mode queues and rings their doorbells, as
ZeroEP does (``csrc/kernels/zero_collective``):

    ``zero_ag_gemm``  ``all_gather(a) @ b.T``: each of ``chunks`` pieces of ``a`` goes to every peer's
                      bank, followed by a FENCE raising the flag ``(src, piece)`` that the GEMM tiles
                      wait for. The GEMM is ``ag_gemm_sdma``'s launch.
    ``zero_gemm_rs``  ``reduce_scatter(a @ b.T)``: each row chunk of the staged peer partials goes to
                      its peer's bank, held in the engine by a POLL_REGMEM until the GEMM's tiles have
                      bumped the chunk's counter by its tile count, so the copy starts as soon as the
                      chunk is written, with no compute unit or command processor waiting. The GEMM
                      is ``gemm_rs_sdma``'s launch.

A join kernel after the GEMM waits until this rank's copies have completed, so the caller may reuse
``a`` and the staging buffer is free once the stream moves on. On every rank, issue all calls on one
group in the same stream order, as for the other fused collective GEMMs. Set ``HSA_ENABLE_SDMA=0``:
ROCr's own SDMA copies share the engines (see ``ZeroEPDispatcher``).
"""

import torch
import torch.distributed as dist

from primus_turbo.flydsl.fused_collective_gemm.gfx1250 import ag_gemm_kernel as _ag
from primus_turbo.flydsl.fused_collective_gemm.gfx1250 import gemm_rs_kernel as _rs
from primus_turbo.flydsl.fused_collective_gemm.workspace import (
    FLAG_BYTES,
    FLAG_REGION_BYTES,
    FLAGS_PER_REGION,
    CollectiveGemmWorkspace,
    get_collective_gemm_workspace,
)
from primus_turbo.flydsl.grouped_gemm.grouped_gemm_bf16_kernel_gfx1250 import _as_ptr
from primus_turbo.flydsl.mega.gfx1250.bf16.gemm_nt_tile import EB, resolve_lds_cosched

__all__ = ["zero_ag_gemm", "zero_collective_available", "zero_gemm_rs"]

WORKSPACE_NAME = "gfx1250_zero"
NUM_COUNTERS = 64
DEFAULT_NUM_QUEUES = 8


def _module():
    try:
        import primus_turbo.pytorch._C.zero_collective as module
    except ImportError:
        return None
    return module


def zero_collective_available() -> bool:
    """Whether this build carries the Zero* SDMA poster (gfx1250 builds only)."""
    return _module() is not None


class ZeroPusher:
    """A group's device-issued SDMA pushes over its Zero* workspace, with the call epochs (a new workspace
    restarts them at 1). Every peer piece of a call lands in the peer's bank ``epoch & 1`` and raises
    its flag to the epoch."""

    def __init__(self, ws: CollectiveGemmWorkspace, num_queues: int):
        module = _module()
        if module is None:
            raise RuntimeError("the Zero* collective GEMMs need a gfx1250 build of Primus-Turbo")
        self.ws = ws
        self.rank, self.num_ranks = ws.rank, ws.num_ranks
        self.heaps = list(ws.symm_mem.buffer_ptrs)
        self.peers = [(self.rank + i) % self.num_ranks for i in range(1, self.num_ranks)]
        self.epoch = 0
        self.poster = module.Poster(f"zero_collective/{ws.group.group_name}", num_queues)
        # tile counters the GEMM bumps and the engines poll; they only grow. ``counts`` is the host's
        # running total of every bump queued so far (the POLL target), matching SdmaPusher.
        self.counters = torch.zeros(NUM_COUNTERS, dtype=torch.int64, device="cuda")
        self.counts = [0] * NUM_COUNTERS

    def bank_addr(self, rank: int, epoch: int) -> int:
        return self.heaps[rank] + FLAG_BYTES + (epoch & 1) * self.ws.bank_bytes

    def flag_addr(self, rank: int, region: int) -> int:
        return self.heaps[rank] + region * FLAG_REGION_BYTES

    def begin(self) -> int:
        self.epoch += 1
        return self.epoch

    def push(
        self,
        src: int,
        src_peer_stride: int,
        chunk_bytes: int,
        chunks: int,
        dst_off: int,
        region: int,
        counter_add: int = 0,
    ) -> None:
        """Post, on the current stream, ``chunks`` pieces of ``chunk_bytes`` to every peer: piece ``c`` for
        peer ``j`` (rank + 1 + j) from ``src + j * src_peer_stride + c * chunk_bytes`` to the peer's bank at
        ``dst_off + c * chunk_bytes``, then the epoch into the peer's flag ``rank * chunks + c`` of ``region``.
        ``counter_add`` > 0: piece ``c`` waits until counter ``c`` has grown by that much (absolute
        host-tracked target, same add on every chunk of the call)."""
        if not self.peers:
            return
        target = 0
        if counter_add:
            for c in range(chunks):
                self.counts[c] += counter_add
            target = self.counts[0]
        self.poster.post(
            chunks,
            src,
            src_peer_stride,
            chunk_bytes,
            [self.bank_addr(p, self.epoch) + dst_off for p in self.peers],
            [self.flag_addr(p, region) + self.rank * chunks * 8 for p in self.peers],
            self.counters.data_ptr() if counter_add else 0,
            target,
            self.epoch,
        )

    def join(self) -> None:
        """The current stream waits until every copy of the latest push has completed."""
        if self.peers:
            self.poster.join()


_PUSHERS: dict = {}


def get_zero_pusher(group, bank_bytes: int, num_queues: int = DEFAULT_NUM_QUEUES) -> ZeroPusher:
    ws = get_collective_gemm_workspace(group, bank_bytes, name=WORKSPACE_NAME)
    old = _PUSHERS.get(group.group_name)
    if old is not None and old.ws is ws and old.poster.num_queues() == num_queues:
        return old
    pusher = ZeroPusher(ws, num_queues)
    # Same heap, new queue count: keep the epoch and counter totals. A reset would make the GEMM
    # see the previous call's flags (still >= the new epoch) and consume a stale bank.
    if old is not None and old.ws is ws:
        pusher.epoch = old.epoch
        pusher.counts = old.counts
        pusher.counters = old.counters
        old.poster.destroy()
    _PUSHERS[group.group_name] = pusher
    return pusher


def zero_ag_gemm(
    a: torch.Tensor,
    b: torch.Tensor,
    group: dist.ProcessGroup,
    *,
    out: torch.Tensor | None = None,
    chunks: int = 2,
    num_queues: int = DEFAULT_NUM_QUEUES,
    tile_m: int = 256,
    tile_n: int = 256,
    tile_k: int = 0,
    m_warp: int = 4,
    n_warp: int = 2,
    group_m: int = 16,
    issue_first: int = 1,
    lds_cosched: int = -1,
    seg_swizzle: int = -1,
    parts: str = "all",
) -> torch.Tensor:
    """``all_gather(a) @ b.T`` over ``group``: ``a`` ``[M, K]`` per rank, ``b`` ``[N, K]``, the result
    ``[R * M, N]`` in rank-major row order. ``chunks`` pieces per peer (``M`` a multiple of
    ``chunks * tile_m``) over ``num_queues`` SDMA queues. The tile parameters and ``seg_swizzle`` are
    ``ag_gemm_sdma``'s.

    ``parts`` splits the op for benchmarks: ``"gemm"`` runs the launch alone with no tile waiting (peer
    rows are whatever the bank holds), ``"comm"`` only the pushes; either leaves ``out`` wrong."""
    assert parts in ("all", "gemm", "comm")
    M, N, K, tile_k, out = _ag._check_args(a, b, out, group, tile_m, tile_k)
    R, rank = group.size(), group.rank()
    assert (M // tile_m) % chunks == 0, f"M={M} must be a multiple of chunks * tile_m = {chunks * tile_m}"
    assert R * chunks <= FLAGS_PER_REGION

    pusher = get_zero_pusher(group, _ag.ag_gemm_sdma_bank_bytes(M, K, R), num_queues)
    epoch = pusher.begin() if parts != "gemm" else pusher.epoch
    chunk_bytes = M // chunks * K * EB
    if parts != "gemm":
        pusher.push(a.data_ptr(), 0, chunk_bytes, chunks, rank * M * K * EB, _ag.AG_FLAG_REGION)
    if parts != "comm":
        constexprs = (
            M,
            N,
            K,
            R,
            rank,
            chunks,
            0,
            0,
            1,
            1,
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
            pusher.flag_addr(rank, _ag.AG_FLAG_REGION),
            pusher.flag_addr(rank, _ag.AG_HEAD_FLAG_REGION),
            epoch if parts != "gemm" else 0,
        ) + constexprs
        _ag._launch(_ag._launch_ag_gemm_sdma, args, len(constexprs))
    if parts != "gemm":
        pusher.join()
    return out


def zero_gemm_rs(
    a: torch.Tensor,
    b: torch.Tensor,
    group: dist.ProcessGroup,
    *,
    out: torch.Tensor | None = None,
    chunks: int | None = None,
    num_queues: int = DEFAULT_NUM_QUEUES,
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
    rank's ``[M, N]`` rows of the sum. One launch; ``chunks`` copies per peer (``M`` a multiple of
    ``chunks * tile_m``; None picks ``default_rs_chunks``), each started by its engine as soon as the
    launch has finished that row chunk of every peer.

    ``parts`` splits the op for benchmarks: ``"gemm"`` runs the launch alone with no waiting (the received
    partials are whatever the bank holds), ``"comm"`` only the copies, not gated on the launch; either
    leaves ``out`` wrong."""
    assert parts in ("all", "gemm", "comm")
    M, N, K, tile_k, out = _rs._check_args(a, b, out, group, tile_m, tile_k)
    R, rank = group.size(), group.rank()
    if chunks is None:
        chunks = _rs.default_rs_chunks(M, K, tile_m)
    assert M % (chunks * tile_m) == 0, f"M={M} must be a multiple of chunks * tile_m = {chunks * tile_m}"
    assert R * chunks <= FLAGS_PER_REGION and chunks <= NUM_COUNTERS

    pusher = get_zero_pusher(group, _rs.gemm_rs_bank_bytes(M, N, R), num_queues)
    epoch = pusher.begin() if parts != "gemm" else pusher.epoch
    stage = torch.empty((R - 1) * M, N, dtype=a.dtype, device=a.device)
    chunk_rows = M // chunks
    if parts != "gemm":
        tiles_per_chunk = (R - 1) * (chunk_rows // tile_m) * ((N + tile_n - 1) // tile_n)
        pusher.push(
            stage.data_ptr(),
            M * N * EB,
            chunk_rows * N * EB,
            chunks,
            rank * M * N * EB,
            _rs.RS_FLAG_REGION,
            counter_add=tiles_per_chunk if parts == "all" else 0,
        )
    if parts != "comm":
        tiles = _rs._tile_constexprs(
            tile_m, tile_n, tile_k, m_warp, n_warp, group_m, issue_first, lds_cosched
        )
        args = (
            _as_ptr(out),
            _as_ptr(stage),
            _as_ptr(a),
            _as_ptr(b),
            torch.cuda.current_stream(),
            pusher.bank_addr(rank, epoch),
            pusher.flag_addr(rank, _rs.RS_FLAG_REGION),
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
        _ag._launch(_rs._launch_rs_sdma, args, 7 + len(tiles))
    if parts != "gemm":
        pusher.join()
    return out
