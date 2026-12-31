###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""``all_to_all(a @ b.T)`` (Ulysses: qkv_proj on this rank's sequence -> the full sequence for this rank's heads)
with the all-to-all on the SDMA engines: production's ``zero_gemm_a2a``, ``default_gemm_a2a_chunks`` and the plan
``_gemm_a2a_plan`` (primus_turbo/pytorch/ops/zero_collective_gemm.py at cacd0a7a) on the Cell's context instead of the
group's cached workspace and pusher. Left out: ``parts`` (benchmark splits that leave ``out`` wrong) and ``wgrad``
(a weight-gradient GEMM in the op); ``assert`` turned into ``ValueError``.

The GEMM stages the peer columns; once its tiles have bumped a row chunk's counter the chunk moves to the receiver
(gfx950: pushed into the receiver's bank, then copied out of it into ``out`` by the receiver's engines; gfx1250: an
engine raises the chunk's flag on every peer and each receiver pulls the piece from the sender's bank)."""

from typing import Optional, Sequence

import torch

from .gemm_tile import _check_operands, _tile
from .plan import Plan, bank, buf, counter, launch
from .pusher import DEFAULT_NUM_QUEUES
from .runtime import arch as _arch
from .runtime import require as _require_module
from .workspace import EB, FLAGS_PER_REGION, GEMM_A2A_FLAG_REGION, MAX_CHUNKS


def _fit_chunks(chunks: int, M: int, tile_m: int) -> int:
    chunks = min(chunks, MAX_CHUNKS)
    while chunks > 1 and M % (chunks * tile_m):
        chunks -= 1
    return chunks


def default_gemm_a2a_chunks(M: int, tile_m: int = 256) -> int:
    """Copies per peer of ``zero_gemm_a2a``: 4 (gfx950: 8), lowered until ``M`` splits into whole ``tile_m``
    blocks per chunk. gfx950 pushes and then copies each chunk out of the receiver's bank, so the op ends
    one chunk's local copy after the last piece lands: 8 chunks halve that tail for ~5 us more per piece
    (fwd QKV, 4 ranks: op geomean 905 -> 842 us against 4 chunks)."""
    return _fit_chunks(8 if _arch() == "gfx950" else 4, M, tile_m)


def zero_gemm_a2a(
    ctx,
    a: torch.Tensor,
    b: torch.Tensor,
    *,
    out: Optional[torch.Tensor] = None,
    chunks: Optional[int] = None,
    num_queues: Optional[int] = DEFAULT_NUM_QUEUES,
    tile: Optional[Sequence[int]] = None,
    group_m: int = 16,
) -> torch.Tensor:
    """``all_to_all(a @ b.T)`` over ``ctx.group``: ``a`` ``[M, K]`` per rank, ``b`` ``[R * N, K]`` whose row
    block ``d`` makes the columns bound for rank ``d``. The result ``[R * M, N]`` holds rank ``src``'s
    ``(a @ b.T)[:, rank * N:(rank + 1) * N]`` at row ``src * M``. ``chunks`` copies per peer (``M`` a
    multiple of ``chunks * tile_m``; None picks ``default_gemm_a2a_chunks``), each moved as soon as the
    sender's GEMM has finished that row chunk of every peer's columns."""
    group = ctx.group
    a, b = _check_operands(a, b)
    R, rank = group.size(), group.rank()
    M, NR = a.shape[0], b.shape[0]
    if NR % R:
        raise ValueError(f"b has {NR} rows, not a multiple of {R} ranks")
    N = NR // R
    tile = _tile(tile, group_m)
    tile_m, tile_n = tile[0], tile[1]
    if chunks is None:
        chunks = default_gemm_a2a_chunks(M, tile_m)
    if M % (chunks * tile_m):
        raise ValueError(f"M={M} must be a multiple of chunks * tile_m = {chunks * tile_m}")
    if not (1 <= chunks <= MAX_CHUNKS and R * MAX_CHUNKS <= FLAGS_PER_REGION):
        raise ValueError(f"chunks={chunks} must be in [1, {MAX_CHUNKS}]")
    if out is None:
        out = torch.empty(R * M, N, dtype=a.dtype, device=a.device)

    pusher = ctx.pusher((R - 1) * M * N * EB, num_queues)
    pusher.start()
    _, epoch, dev = pusher.gemm_args(True)
    # gfx1250: the receivers pull (an engine reads a peer at link speed there). gfx950: an engine reads a
    # peer slowly and the reads slow the GEMMs beside them, so the senders push and the receivers copy
    # out of their own banks (two copies, the second local).
    push = _arch() == "gfx950"
    if R == 1:
        stage = None
    elif push:
        # peer d's columns, pushed into slot (rank - d - 1) % R of d's bank
        stage = torch.empty((R - 1) * M, N, dtype=a.dtype, device=a.device)
    else:
        # peer d's columns at slot (d - rank - 1) % R of the bank; peers read it until they finish this call
        # (gfx1250 waiting: bank 0, the kernel picks the call's)
        stage = pusher.ws.bank(0 if dev else pusher.epoch, (R - 1) * M, N)
    if stage is not None:
        tiles_per_chunk = (R - 1) * (M // chunks // tile_m) * ((N + tile_n - 1) // tile_n)
        bufs = {"out": out.data_ptr(), "stage": stage.data_ptr()}
        launch(pusher, bufs, _gemm_a2a_plan, M, N, chunks, tiles_per_chunk, push)
    _require_module("collective_gemm").gemm_a2a(
        a,
        b,
        out,
        stage,
        pusher.counters(chunks).data_ptr(),
        R,
        rank,
        chunks,
        tile,
        **dev,
    )
    pusher.join()
    return out


def _gemm_a2a_plan(r: int, R: int, M: int, N: int, chunks: int, gate: int, push: bool) -> Plan:
    """``zero_gemm_a2a``: once the GEMM's tiles have bumped a row chunk's counter by ``gate`` (0: at once),
    gfx1250 raises the chunk's flag on every peer and each receiver pulls the piece from the sender's bank
    (where the GEMM staged it) into ``out``; ``push`` (gfx950) pushes the piece from buffer ``stage`` into
    the receiver's bank, which the receiver copies into ``out``."""
    plan = Plan(r, R)
    peers = plan.peers
    block, cb = M * N * EB, M // chunks * N * EB
    dsts = [buf("out", r, p * block) for p in peers]
    if push:
        plan.push(
            src=0,
            src_peer_stride=0,
            chunk_bytes=cb,
            chunks=chunks,
            dst_off=0,
            region=GEMM_A2A_FLAG_REGION,
            counter_add=gate,
            srcs=[buf("stage", r, j * block) for j in range(R - 1)],
            dst_offs=[(r - p - 1) % R * block for p in peers],
            defer=True,
        )
        srcs = [bank(r, j * block) for j in range(R - 1)]
        plan.pull(
            chunk_bytes=cb, chunks=chunks, srcs=srcs, dsts=dsts, region=GEMM_A2A_FLAG_REGION, local=True
        )
        staged = [buf("stage", r, j * block) for j in range(R - 1)]
    else:
        plan.notify(chunks=chunks, region=GEMM_A2A_FLAG_REGION, counter_add=gate, defer=True)
        srcs = [bank(p, (r - p - 1) % R * block) for p in peers]
        plan.pull(chunk_bytes=cb, chunks=chunks, srcs=srcs, dsts=dsts, region=GEMM_A2A_FLAG_REGION)
        staged = [bank(r, j * block) for j in range(R - 1)]
    if gate:
        for c in range(chunks):
            plan.step(
                f"gemm_a2a tiles of chunk {c}",
                writes=[(s + c * cb, cb) for s in staged],
                produces=[counter(r, chunks) + 8 * c],
            )
    return plan
