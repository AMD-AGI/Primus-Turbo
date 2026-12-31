###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""``zero_reduce_scatter`` of production's primus_turbo/pytorch/ops/zero_collective.py (cacd0a7a), and the helpers it uses, on the Cell's
context instead of the group's cached workspace and pusher, with the symmetric buffers of the context
(``ZeroContext.symmetric_empty``) instead of a module-level list, the bank cap of the context instead of
PRIMUS_TURBO_ZERO_BANK_MB, and ``assert`` raised as ``ValueError``.

production's module docstring:

Zero* standalone collectives for gfx1250: all-gather, reduce-scatter, all-reduce and (even) all-to-all
whose data only the SDMA copy engines move, with the packets written by a GPU kernel (``Poster.post_xfers``)
into user-mode queues. The reduce-scatter's sum runs on a few compute units and reads this GPU's memory
only. See ``docs/features/zero.md``.

    ``zero_all_gather``      ``x [M, ...] -> [R * M, ...]``, rank-major (``all_gather_into_tensor``)
    ``zero_reduce_scatter``  ``x [R * M, ...] -> [M, ...]``, the sum (``reduce_scatter_tensor``)
    ``zero_all_reduce``      ``x [...] -> [...]``, the sum (``all_reduce``): a reduce-scatter whose pieces
                             go on to every rank as they are reduced
    ``zero_all_to_all``      ``x [R * M, ...] -> [R * M, ...]``, block ``d`` to rank ``d``
                             (``all_to_all_single`` with even splits)

Every call queues its work on the current stream: a post kernel, (reduce-scatter) the reduce kernel,
a join kernel; once the stream moves past it ``out`` is complete and ``x`` may be reused. On every rank,
issue all calls on one group in the same stream order; they share the epochs of the Zero* collective
GEMMs, so both may be mixed. The calls can be captured into a CUDA graph (after one eager call of each
shape: the first creates the SDMA queues and grows the workspace); from the first captured call on the
epochs live on the device (``ZeroPusher``), so replays and eager calls may follow each other on the
stream. Set ``HSA_ENABLE_SDMA=0``.

Paths: the general one moves the peers' data through this rank's bank of the Zero* workspace (two hops:
``push`` lands it there, ``pull`` reads it from the sender's bank; the receiver's engines copy it into
``out``). When ``out`` lies in a buffer from ``zero_symmetric_empty`` (at the same offset on every rank),
the peers' engines write straight into it (one hop), after this rank's engines have told them it entered
the call (``READY``).
"""

from typing import Optional

import torch

from .plan import Plan, bank, buf, flag, launch, piece
from .runtime import arch as _arch
from .runtime import require as _require_module
from .workspace import COLLECTIVES_FLAG_REGION, MAX_CHUNKS

# int64 sub-regions of COLLECTIVES_FLAG_REGION: piece (src, c) of an op, and READY of rank src for piece c,
# at its base + src * MAX_CHUNKS + c
AG_SUB, RS_SUB, A2A_SUB, READY_SUB = 0, 1024, 2048, 3072
# zero_all_reduce: the done flag of this rank's reduced piece c, at its base + rank * MAX_CHUNKS + c
RD_SUB = 4096
# zero_all_reduce: the reduce's tile counter set (ZeroPusher.counters)
AR_TILE_SLOT = "all_reduce"
PIECE_ALIGN = 256
# per-peer block bytes from which a symmetric out takes the one-hop path
ONE_HOP_MIN_BYTES = 2 << 20
MODES = ("push", "pull")


def _bank_cap(ctx) -> int:
    """The bank bytes a segment of a call may use: the context's ``bank_cap`` (production: PRIMUS_TURBO_ZERO_BANK_MB,
    else 1 GiB)."""
    return ctx.bank_cap


def _align(value: int, alignment: int) -> int:
    return (value + alignment - 1) // alignment * alignment


def _check_arch(name: str) -> None:
    if _arch() != "gfx1250":
        raise RuntimeError(f"{name}: the Zero* standalone collectives run on gfx1250 only, not {_arch()}")


def _nbytes(t: torch.Tensor) -> int:
    return t.numel() * t.element_size()


def _slot(owner: int, src: int, R: int) -> int:
    """Bank slot of ``src``'s data at rank ``owner``."""
    return (src - owner - 1) % R


def _flag(owner: int, sub: int, src: int):
    """``src``'s piece-0 flag of sub-region ``sub`` in ``owner``'s heap (piece c: + 8 c); READY_SUB: READY."""
    return flag(owner, COLLECTIVES_FLAG_REGION, sub + src * MAX_CHUNKS)


def default_chunks(per_peer_bytes: int) -> int:
    """Pieces per peer: one per 8 MiB, 1 to 8."""
    return max(1, min(8, per_peer_bytes // (8 << 20)))


def default_ar_chunks(block_bytes: int, R: int) -> int:
    """Pieces per block of ``zero_all_reduce``: about 8 / (R - 1) (8 send queues, a send item per piece and
    peer behind a poll; more items than queues drain one after the other), at most 2 below 32 MiB per
    block, where each piece adds the latency of its push -> reduce -> send chain."""
    c = max(1, round(8 / (R - 1)))
    return c if block_bytes >= (32 << 20) else min(2, c)


def _chunks(chunks: Optional[int], per_peer_bytes: int) -> int:
    chunks = default_chunks(per_peer_bytes) if chunks is None else chunks
    if not 1 <= chunks <= MAX_CHUNKS:
        raise ValueError(f"chunks={chunks} must be in [1, {MAX_CHUNKS}]")
    return chunks


def _out(out: Optional[torch.Tensor], shape, like: torch.Tensor, name: str) -> torch.Tensor:
    if out is None:
        return torch.empty(shape, dtype=like.dtype, device=like.device)
    if not (out.dtype == like.dtype and tuple(out.shape) == tuple(shape) and out.is_contiguous()):
        raise ValueError(
            f"{name}: out must be a contiguous {like.dtype} tensor of shape {tuple(shape)}, got {out.dtype} "
            f"{tuple(out.shape)}"
        )
    return out


def _segments(total: int, per_slot_cap: int):
    """[start, size) segments of at most ``per_slot_cap`` bytes (multiples of PIECE_ALIGN but the last)."""
    seg = max(PIECE_ALIGN, per_slot_cap // PIECE_ALIGN * PIECE_ALIGN)
    start = 0
    while True:
        size = min(seg, total - start)
        yield start, size
        start += size
        if start >= total:
            return


def zero_reduce_scatter(
    ctx,
    x: torch.Tensor,
    *,
    out: Optional[torch.Tensor] = None,
    chunks: Optional[int] = None,
    num_queues: Optional[int] = None,
    num_cus: Optional[int] = None,
) -> torch.Tensor:
    """``reduce_scatter_tensor`` (sum): ``x [R * M, ...]`` per rank -> this rank's ``[M, ...]`` of the sum;
    bf16 or fp32, accumulated in fp32 in src order ``0 .. R - 1`` (bitwise reproducible). The peers' engines
    push their blocks into this rank's bank in ``chunks`` pieces; ``num_cus`` workgroups (None: a default)
    add them as they land."""
    name = "zero_reduce_scatter"
    _check_arch(name)
    group = ctx.group
    if not x.is_contiguous():
        raise ValueError(f"{name}: x must be contiguous")
    if x.dtype not in (torch.bfloat16, torch.float32):
        raise ValueError(f"{name}: bf16 or fp32, got {x.dtype}")
    R, rank = group.size(), group.rank()
    if x.shape[0] % R:
        raise ValueError(f"{name}: {x.shape[0]} rows, not a multiple of {R} ranks")
    out = _out(out, (x.shape[0] // R, *x.shape[1:]), x, name)
    B = _nbytes(x) // R
    eb = x.element_size()
    if B == 0:
        return out
    xp = x.data_ptr()
    if R == 1:
        pusher = ctx.pusher(1, num_queues)
        pusher.start()
        launch(pusher, {"x": xp, "out": out.data_ptr()}, _local_copy_plan, B)
        pusher.join()
        return out
    module = _require_module()
    flat = out.view(-1)
    per_slot = _bank_cap(ctx) // (R - 1)
    for s0, b in _segments(B, per_slot // eb * eb):
        S = _align(b, PIECE_ALIGN)
        pusher = ctx.pusher((R - 1) * S, num_queues)
        pusher.start()
        c = _chunks(chunks, b)
        launch(pusher, {"x": xp + s0}, _rs_plan, B, b, c)
        module.reduce(
            xp + rank * B + s0,
            pusher.call_bank(rank),
            flat[s0 // eb : (s0 + b) // eb],
            pusher.flag_addr(rank, COLLECTIVES_FLAG_REGION) + RS_SUB * 8,
            pusher.call_epoch(),
            S,
            R,
            rank,
            c,
            num_cus or 0,
            **pusher.epoch_args(),
        )
        pusher.join()
    return out


def _local_copy_plan(r: int, R: int, nbytes: int) -> Plan:
    plan = Plan(r, R)
    plan.xfers(1, [[buf("x", r), buf("out", r), nbytes, 0, 0, 0]], [])
    return plan


def _rs_plan(r: int, R: int, B: int, b: int, chunks: int) -> Plan:
    """One segment (``b`` bytes per block, ``x`` at the segment) of the reduce-scatter of rank ``r``: its
    block for every peer into that peer's bank slot, and the reduce reading the peers' slots."""
    plan = Plan(r, R)
    S = _align(b, PIECE_ALIGN)
    send = [
        [buf("x", r, p * B), bank(p, _slot(p, r, R) * S), b, 0, 0, 0, _flag(p, RS_SUB, r)] for p in plan.peers
    ]
    plan.xfers(chunks, send, [])
    for src in plan.peers:
        for c in range(chunks):
            off, size = piece(b, chunks, c)
            if size:
                plan.step(
                    f"reduce of rank {src}'s piece {c}",
                    waits=[_flag(r, RS_SUB, src) + 8 * c],
                    reads=[(bank(r, _slot(r, src, R) * S + off), size)],
                )
    return plan
