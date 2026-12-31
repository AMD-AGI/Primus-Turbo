###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""``reduce_scatter(a @ b.T)`` with the reduce-scatter's copies on the SDMA engines: production's ``zero_gemm_rs``,
``default_rs_chunks`` and the plan ``_rs_plan`` (primus_turbo/pytorch/ops/zero_collective_gemm.py at cacd0a7a) on
the Cell's context instead of the group's cached workspace and pusher. Left out: ``parts`` (benchmark splits that
leave ``out`` wrong), ``wgrad`` (a weight-gradient GEMM in the op) and ``zero_gemm_rs_group``; ``assert`` turned into
``ValueError``.

Each row chunk of the staged peer partials goes to its peer's bank, held in the engine by a POLL_REGMEM until the
GEMM's tiles have bumped the chunk's counter by its tile count; the own tiles wait for the peers' partials and add
them. A join kernel after the GEMM waits until this rank's copies have completed."""

from typing import Optional, Sequence

import torch

from .gemm_tile import _check_operands, _tile
from .plan import Plan, bank, buf, counter, flag, launch
from .pusher import DEFAULT_NUM_QUEUES
from .runtime import require as _require_module
from .workspace import EB, FLAGS_PER_REGION, MAX_CHUNKS, RS_FLAG_REGION


def default_rs_chunks(M: int, K: int, tile_m: int = 256) -> int:
    """Copies per peer of ``zero_gemm_rs``: one per 2048 rows (at least 2) when ``K`` (per rank) is at
    least 2048, else 2 (``gemm_rs_sdma``'s rule), lowered until ``M`` splits into whole ``tile_m``
    blocks per chunk."""
    chunks = max(2, M // 2048) if K >= 2048 else 2
    chunks = min(chunks, MAX_CHUNKS)
    while chunks > 1 and M % (chunks * tile_m):
        chunks -= 1
    return chunks


def zero_gemm_rs(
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
    """``reduce_scatter(a @ b.T)`` over ``ctx.group``: ``a`` ``[R * M, K]``, ``b`` ``[N, K]``, the result this
    rank's ``[M, N]`` rows of the sum. ``chunks`` copies per peer (``M`` a multiple of
    ``chunks * tile_m``; None picks ``default_rs_chunks``), each started by its engine as soon as the
    GEMM has finished that row chunk of every peer."""
    group = ctx.group
    a, b = _check_operands(a, b)
    (rows, K), N = a.shape, b.shape[0]
    R, rank = group.size(), group.rank()
    if rows % R:
        raise ValueError(f"a has {rows} rows, not a multiple of {R} ranks")
    M = rows // R
    tile = _tile(tile, group_m)
    tile_m, tile_n = tile[0], tile[1]
    if chunks is None:
        chunks = default_rs_chunks(M, K, tile_m)
    if M % (chunks * tile_m):
        raise ValueError(f"M={M} must be a multiple of chunks * tile_m = {chunks * tile_m}")
    if not (1 <= chunks <= MAX_CHUNKS and R * MAX_CHUNKS <= FLAGS_PER_REGION):
        raise ValueError(f"chunks={chunks} must be in [1, {MAX_CHUNKS}]")
    if out is None:
        out = torch.empty(M, N, dtype=a.dtype, device=a.device)

    pusher = ctx.pusher(R * M * N * EB, num_queues)
    pusher.start()
    bank_addr, epoch, dev = pusher.gemm_args(True)
    stage = torch.empty((R - 1) * M, N, dtype=a.dtype, device=a.device) if R > 1 else None
    if stage is not None:
        launch(pusher, {0: stage.data_ptr()}, _rs_plan, ((M, N, chunks, 0, 0),), tile_m, tile_n, True)
    _require_module("collective_gemm").gemm_rs(
        a,
        b,
        out,
        stage,
        bank_addr,
        pusher.flag_addr(rank, RS_FLAG_REGION),
        pusher.counters(chunks).data_ptr(),
        epoch,
        R,
        rank,
        chunks,
        tile,
        **dev,
    )
    pusher.join()
    return out


def _rs_plan(r: int, R: int, entries: tuple, tile_m: int, tile_n: int, wait: bool) -> Plan:
    """``zero_gemm_rs(_group)``: per op ``slot`` (``entries[slot] = (M, N, chunks, bank offset, first flag
    chunk)``, peer partials staged in buffer ``slot``) each row chunk of every peer's partial to that peer's
    bank, chained after the first op; ``wait``: once the GEMM's peer tiles of the chunk have bumped its
    counter (set ``slot``), and the own tiles of a chunk wait for each peer's partial and read it."""
    plan = Plan(r, R)
    for slot, (M, N, ch, off, base) in enumerate(entries):
        cr = M // ch
        cb = cr * N * EB
        plan.push(
            src=buf(slot, r),
            src_peer_stride=M * N * EB,
            chunk_bytes=cb,
            chunks=ch,
            dst_off=off + r * M * N * EB,
            region=RS_FLAG_REGION,
            counter_add=(R - 1) * (cr // tile_m) * -(-N // tile_n) if wait else 0,
            flag_chunk=base,
            chain=slot > 0,
            counter_slot=slot,
            signal=slot == len(entries) - 1,
        )
        if wait:
            for c in range(ch):
                plan.step(
                    f"gemm_rs {slot} peer tiles of chunk {c}",
                    writes=[(buf(slot, r, j * M * N * EB + c * cb), cb) for j in range(R - 1)],
                    produces=[counter(r, ch, slot) + 8 * c],
                )
                for src in plan.peers:
                    plan.step(
                        f"gemm_rs {slot} own tiles of chunk {c}, rank {src}'s partial",
                        waits=[flag(r, RS_FLAG_REGION, src * MAX_CHUNKS + base + c)],
                        reads=[(bank(r, off + src * M * N * EB + c * cb), cb)],
                    )
    return plan
