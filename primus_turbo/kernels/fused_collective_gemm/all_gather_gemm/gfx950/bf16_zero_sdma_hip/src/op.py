###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""``all_gather(a) @ b.T`` with the all-gather on the SDMA engines: production's ``zero_ag_gemm`` and its plan
``_ag_plan`` (primus_turbo/pytorch/ops/zero_collective_gemm.py at cacd0a7a) on the Cell's context instead of the
group's cached workspace and pusher. Left out: ``parts`` (benchmark splits that leave ``out`` wrong) and
``zero_ag_gemm_group`` (several GEMMs in one op); ``assert`` turned into ``ValueError``.

Each of ``chunks`` pieces of ``a`` goes to every peer's bank, followed by a FENCE raising the flag ``(src, piece)``
that the GEMM tiles on those rows wait for. A join kernel after the GEMM waits until this rank's copies have
completed, so the caller may reuse ``a`` and ``out`` is complete once the stream moves on."""

from typing import Optional, Sequence

import torch

from .gemm_tile import _check_operands, _tile
from .plan import Plan, bank, buf, flag, launch
from .pusher import DEFAULT_NUM_QUEUES
from .runtime import require as _require_module
from .workspace import AG_FLAG_REGION, EB, FLAGS_PER_REGION, MAX_CHUNKS


def zero_ag_gemm(
    ctx,
    a: torch.Tensor,
    b: torch.Tensor,
    *,
    out: Optional[torch.Tensor] = None,
    chunks: int = 2,
    num_queues: Optional[int] = DEFAULT_NUM_QUEUES,
    tile: Optional[Sequence[int]] = None,
    group_m: int = 16,
    seg_swizzle: int = -1,
) -> torch.Tensor:
    """``all_gather(a) @ b.T`` over ``ctx.group``: ``a`` ``[M, K]`` per rank, ``b`` ``[N, K]``, the result
    ``[R * M, N]`` in rank-major row order. ``chunks`` pieces per peer (``M`` a multiple of
    ``chunks * tile_m``) over ``num_queues`` SDMA queues. ``seg_swizzle`` (-1: when ``N <= 8192``) keeps
    each GROUP_M super-tile inside one arrival segment."""
    group = ctx.group
    a, b = _check_operands(a, b)
    (M, K), N = a.shape, b.shape[0]
    R, rank = group.size(), group.rank()
    tile = _tile(tile, group_m)
    if M % (chunks * tile[0]) != 0:
        raise ValueError(f"M={M} must be a multiple of chunks * tile_m = {chunks * tile[0]}")
    if not (1 <= chunks <= MAX_CHUNKS and R * MAX_CHUNKS <= FLAGS_PER_REGION):
        raise ValueError(f"chunks={chunks} must be in [1, {MAX_CHUNKS}]")
    if out is None:
        out = torch.empty(R * M, N, dtype=a.dtype, device=a.device)

    pusher = ctx.pusher(R * M * K * EB, num_queues)
    pusher.start()
    launch(pusher, {0: a.data_ptr()}, _ag_plan, ((M, K, 0, 0),), chunks, True)
    bank_addr, epoch, dev = pusher.gemm_args(True)
    _require_module("collective_gemm").ag_gemm(
        a,
        b,
        out,
        bank_addr,
        pusher.flag_addr(rank, AG_FLAG_REGION),
        epoch,
        R,
        rank,
        chunks,
        bool(N <= 8192 if seg_swizzle < 0 else seg_swizzle),
        tile,
        **dev,
    )
    pusher.join()
    return out


def _ag_plan(r: int, R: int, entries: tuple, chunks: int, wait: bool) -> Plan:
    """``zero_ag_gemm(_group)``: per op ``i`` (``entries[i] = (M, K, bank offset, first flag chunk)``, rows
    from buffer ``i``) each chunk of rank ``r``'s rows to every peer's bank, chained after the first op;
    ``wait``: the GEMM tiles of a chunk of rank ``src``'s rows wait for its flag and read it from the bank."""
    plan = Plan(r, R)
    for i, (M, K, off, base) in enumerate(entries):
        cb = M // chunks * K * EB
        plan.push(
            src=buf(i, r),
            src_peer_stride=0,
            chunk_bytes=cb,
            chunks=chunks,
            dst_off=off + r * M * K * EB,
            region=AG_FLAG_REGION,
            flag_chunk=base,
            chain=i > 0,
            signal=i == len(entries) - 1,
        )
        if wait:
            for c in range(chunks):
                for src in plan.peers:
                    plan.step(
                        f"ag_gemm {i} tiles of rank {src}'s chunk {c}",
                        waits=[flag(r, AG_FLAG_REGION, src * MAX_CHUNKS + base + c)],
                        reads=[(bank(r, off + src * M * K * EB + c * cb), cb)],
                    )
    return plan
