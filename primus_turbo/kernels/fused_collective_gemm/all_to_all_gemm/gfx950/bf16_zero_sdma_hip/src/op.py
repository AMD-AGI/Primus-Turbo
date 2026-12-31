###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""``all_to_all(a) @ b.T`` (Ulysses: attention output over the full sequence for this rank's heads -> o_proj on this
rank's sequence) with the all-to-all on the SDMA engines: production's ``zero_a2a_gemm``, its chunk rules and the
plan ``_a2a_plan`` (primus_turbo/pytorch/ops/zero_collective_gemm.py at cacd0a7a) on the Cell's context instead of
the group's cached workspace and pusher. Left out: ``parts`` (benchmark splits that leave ``out`` wrong) and
``wgrad`` (a weight-gradient GEMM in the op); ``assert`` turned into ``ValueError``.

Each peer's row block of ``a`` goes to that peer's bank in pieces, each raising a flag; a GEMM tile walks K from its
own columns on and waits for a peer's piece before its columns."""

from typing import Optional, Sequence

import torch

from .gemm_tile import _num_cus, _tile
from .plan import Plan, bank, buf, flag, launch
from .pusher import DEFAULT_NUM_QUEUES
from .runtime import max_copy_bytes as _max_copy_bytes
from .runtime import require as _require_module
from .workspace import A2A_GEMM_FLAG_REGION, EB, FLAGS_PER_REGION, MAX_CHUNKS


def _fit_chunks(chunks: int, M: int, tile_m: int) -> int:
    chunks = min(chunks, MAX_CHUNKS)
    while chunks > 1 and M % (chunks * tile_m):
        chunks -= 1
    return chunks


def _a2a_gemm_stagger_chunks(M: int, N: int, K: int, tile: Sequence[int], num_ranks: int) -> int:
    """``(num_ranks - 1) * waves`` when the staggered schedule pays, else 0. A wave's tiles start
    together, so each wave gets its own round of ``num_ranks - 1`` need-ordered pieces per link; beyond
    two waves the start-up wait it removes is amortised and the serial pieces only cost. A wave's tiles
    then read up to ``num_ranks - 1`` peers' ``[N, K]`` weight segments at once, which stops paying
    above 32 MiB per segment."""
    if num_ranks <= 2 or N * K * EB > 32 << 20:
        return 0
    blocks = M // tile[0]
    tiles = blocks * -(-N // tile[1])
    waves = -(-tiles // _num_cus())
    chunks = (num_ranks - 1) * waves
    if (
        waves > 2
        or chunks > min(blocks, MAX_CHUNKS)
        or -(-blocks // chunks) * tile[0] * K * EB > _max_copy_bytes()
    ):
        return 0
    return chunks


def default_a2a_gemm_chunks(M: int, N: int, K: int, tile: Sequence[int], num_ranks: int) -> int:
    """Pieces per peer of ``zero_a2a_gemm`` (``K`` per rank): ``num_ranks - 1`` per wave of tiles,
    staggered, when that pays (``_a2a_gemm_stagger_chunks``), else 8 (lowered until ``M`` splits into
    whole ``tile_m`` blocks per chunk) so the first wave starts on an early piece."""
    return _a2a_gemm_stagger_chunks(M, N, K, tile, num_ranks) or _fit_chunks(8, M, tile[0])


def zero_a2a_gemm(
    ctx,
    a: torch.Tensor,
    b: torch.Tensor,
    *,
    out: Optional[torch.Tensor] = None,
    chunks: Optional[int] = None,
    num_queues: Optional[int] = DEFAULT_NUM_QUEUES,
    tile: Optional[Sequence[int]] = None,
    group_m: int = 16,
    stagger: Optional[bool] = None,
) -> torch.Tensor:
    """``all_to_all(a) @ b.T`` over ``ctx.group``: ``a`` ``[R * M, K]`` per rank, row block ``d`` bound
    for rank ``d``; ``b`` ``[N, R * K]`` with rank ``src``'s columns at ``src * K``. The result ``[M, N]``
    is ``A @ b.T`` where ``A``'s columns ``[src * K, (src + 1) * K)`` are rank ``src``'s rows
    ``[rank * M, (rank + 1) * M)``. ``chunks`` pieces per peer (``chunks <= M / tile_m``, uneven when
    it does not divide it; ``K`` a multiple of ``tile_k``; None picks ``default_a2a_gemm_chunks``).
    ``stagger`` (None: as ``default_a2a_gemm_chunks`` decides) has chunk ``c``'s tiles visit the peers from
    ``rank + 1 + c % (R - 1)`` on and each link send its pieces one after the other in that order of
    need, so a tile's peer segments arrive one K step apart rather than all at the end (``chunks`` a
    multiple of ``R - 1``)."""
    group = ctx.group
    if not (a.dtype == b.dtype == torch.bfloat16 and a.dim() == b.dim() == 2):
        raise ValueError("a and b are bf16 matrices")
    a, b = a.contiguous(), b.contiguous()
    R, rank = group.size(), group.rank()
    (rows, K), N = a.shape, b.shape[0]
    if rows % R or b.shape[1] != R * K:
        raise ValueError(f"a {tuple(a.shape)}, b {tuple(b.shape)}, {R} ranks")
    M = rows // R
    tile = _tile(tile, group_m)
    if chunks is None:
        chunks = default_a2a_gemm_chunks(M, N, K, tile, R)
    if stagger is None:
        stagger = _a2a_gemm_stagger_chunks(M, N, K, tile, R) > 0 and chunks % (R - 1) == 0
    stagger = stagger and R > 1  # the order of the peers' segments; one rank has none
    blocks = M // tile[0]
    even = blocks % chunks == 0
    if not (1 <= chunks <= min(blocks, MAX_CHUNKS) and R * MAX_CHUNKS <= FLAGS_PER_REGION):
        raise ValueError(f"chunks={chunks} must be in [1, min({blocks} row blocks, {MAX_CHUNKS})]")
    if not (even or -(-blocks // chunks) * tile[0] * K * EB <= _max_copy_bytes()):
        raise ValueError("uneven pieces above one COPY_LINEAR")
    if stagger and chunks % (R - 1):
        raise ValueError(f"stagger needs chunks a multiple of {R - 1}")
    if out is None:
        out = torch.empty(M, N, dtype=a.dtype, device=a.device)

    pusher = ctx.pusher(R * M * K * EB, num_queues)
    pusher.start()
    launch(pusher, {0: a.data_ptr()}, _a2a_plan, M, K, chunks, tile[0], bool(stagger), True)
    bank_addr, epoch, dev = pusher.gemm_args(True)
    _require_module("collective_gemm").a2a_gemm(
        a,
        b,
        out,
        bank_addr,
        pusher.flag_addr(rank, A2A_GEMM_FLAG_REGION),
        epoch,
        R,
        rank,
        chunks,
        bool(stagger),
        tile,
        **dev,
    )
    pusher.join()
    return out


def _a2a_plan(r: int, R: int, M: int, K: int, chunks: int, tile_m: int, stagger: bool, wait: bool) -> Plan:
    """``zero_a2a_gemm``: row block ``p`` of ``a`` (buffer 0) to peer ``p``'s bank in ``chunks`` pieces (whole
    ``tile_m`` blocks each, uneven when they do not split evenly; ``stagger``: each link's pieces in the
    receiver's order of need); ``wait``: the GEMM tiles of a chunk wait for each peer's piece and read it."""
    plan = Plan(r, R)
    block, blocks = M * K * EB, M // tile_m
    even = blocks % chunks == 0
    cb = block // chunks if even else tile_m * K * EB
    plan.push(
        src=0,
        src_peer_stride=0,
        chunk_bytes=cb,
        chunks=chunks,
        dst_off=r * block,
        region=A2A_GEMM_FLAG_REGION,
        srcs=[buf(0, r, p * block) for p in plan.peers],
        blocks=0 if even else blocks,
        # the receiver p sees this rank at offset (r - p) % R, needed first by its chunks c with
        # c % (R - 1) == that offset - 1
        order_rot=[(r - p) % R - 1 for p in plan.peers] if stagger else None,
    )
    if wait:
        for c in range(chunks):
            if even:
                off, size = c * cb, cb
            else:
                b0, b1 = -(-c * blocks // chunks), -(-(c + 1) * blocks // chunks)
                off, size = b0 * cb, (b1 - b0) * cb
            for src in plan.peers:
                plan.step(
                    f"a2a_gemm tiles of chunk {c}, rank {src}'s columns",
                    waits=[flag(r, A2A_GEMM_FLAG_REGION, src * MAX_CHUNKS + c)],
                    reads=[(bank(r, src * block + off), size)],
                )
    return plan
