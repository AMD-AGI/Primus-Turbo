###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""``zero_all_gather`` of production's primus_turbo/pytorch/ops/zero_collective.py (cacd0a7a), and the helpers it uses, on the Cell's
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

from .plan import Plan, bank, buf, flag, launch
from .runtime import arch as _arch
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


# ---- symmetric buffers (the one-hop path): the context's (production: a module-level list per group) ----


def _symmetric(ctx, t: torch.Tensor):
    """The peers' addresses of ``t`` (``heaps[p] + offset``) if it lies in a symmetric buffer of the context, else
    None."""
    ptr, end = t.data_ptr(), t.data_ptr() + _nbytes(t)
    for base, bend, heaps, _ in ctx.symmetric:
        if base <= ptr and end <= bend:
            return [h + ptr - base for h in heaps]
    return None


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


def _gather_like(name, x, ctx, out, chunks, num_queues, mode, blocks_in):
    """All-gather (``blocks_in`` False: every peer gets all of ``x``) and all-to-all (True: peer d gets
    block d of ``x``): both send one M-byte block per peer and receive one per peer into ``out``."""
    _check_arch(name)
    group = ctx.group
    if not x.is_contiguous():
        raise ValueError(f"{name}: x must be contiguous")
    if mode not in (None,) + MODES:
        raise ValueError(f"{name}: mode {mode!r}")
    # num_queues at most half the lane's (8 by default): one launch posts the sends and the receives,
    # num_queues queues each, and the registry refuses a launch whose queues exceed the lane
    mode = mode or "push"
    R, rank = group.size(), group.rank()
    sub = A2A_SUB if blocks_in else AG_SUB
    if blocks_in:
        if x.shape[0] % R:
            raise ValueError(f"{name}: {x.shape[0]} rows, not a multiple of {R} ranks")
        out = _out(out, x.shape, x, name)
        M = _nbytes(x) // R
    else:
        out = _out(out, (R * x.shape[0], *x.shape[1:]), x, name)
        M = _nbytes(x)
    xp, op = x.data_ptr(), out.data_ptr()
    # the own block moves unless x already is out's (the same on every rank, SPMD)
    own = xp + (rank * M if blocks_in else 0) != op + rank * M

    # small blocks: the one-hop path's READY round trip costs more than the receiver's copy out of the bank
    peer_out = _symmetric(ctx, out) if R > 1 and M > ONE_HOP_MIN_BYTES else None
    if M == 0:
        return out
    if peer_out is not None:
        # nothing on the receiver consumes pieces early: one piece per peer, each on its own engine
        chunks = _chunks(chunks or 1, M)
        pusher = ctx.pusher(1, num_queues)
        pusher.start()
        bufs = {"x": xp, "out": op}
        bufs.update({("out", p): peer_out[p] for p in pusher.peers})
        launch(pusher, bufs, _one_hop_plan, M, chunks, sub, blocks_in, own)
        pusher.join()
        return out
    cap = _bank_cap(ctx)
    per_slot = cap if (mode == "pull" and not blocks_in) else cap // max(1, R - 1)
    for s0, b in _segments(M, per_slot):
        S = _align(b, PIECE_ALIGN)
        bank_need = S if (mode == "pull" and not blocks_in) else (R - 1) * S
        pusher = ctx.pusher(max(bank_need, 1), num_queues)
        pusher.start()
        launch(
            pusher,
            {"x": xp + s0, "out": op + s0},
            _bank_plan,
            M,
            b,
            _chunks(chunks, b),
            mode,
            sub,
            blocks_in,
            own,
        )
        pusher.join()
    return out


def _one_hop_plan(r: int, R: int, M: int, chunks: int, sub: int, blocks_in: bool, own: bool) -> Plan:
    """The one-hop all-gather / all-to-all of rank ``r``: every peer's engines write their blocks straight
    into ``r``'s ``out`` once ``r``'s engines have raised READY (``r`` entered the call)."""
    plan = Plan(r, R)

    def x(d):  # r's block for rank d
        return buf("x", r, d * M if blocks_in else 0)

    # READY: no copy, but one piece per chunk (empty pieces are skipped with their fences)
    send = [[0, 0, chunks * PIECE_ALIGN, 0, 0, 1, *[_flag(p, READY_SUB, r) for p in plan.peers]]]
    send += [
        [x(p), buf("out", p, r * M), M, _flag(r, READY_SUB, p), 8, 0, _flag(p, sub, r)] for p in plan.peers
    ]
    if own:
        send.append([x(r), buf("out", r, r * M), M, 0, 0, 0])
    recv = [[0, 0, M, _flag(r, sub, p), 8, 1] for p in plan.peers]
    plan.xfers(chunks, send, recv)
    return plan


def _bank_plan(
    r: int, R: int, M: int, b: int, chunks: int, mode: str, sub: int, blocks_in: bool, own: bool
) -> Plan:
    """One segment (``b`` bytes per block, buffers at the segment) of the two-hop all-gather / all-to-all
    of rank ``r``."""
    plan = Plan(r, R)
    S = _align(b, PIECE_ALIGN)

    def x(d):
        return buf("x", r, d * M if blocks_in else 0)

    def out(d):
        return buf("out", r, d * M)

    peers = plan.peers
    if mode == "push":
        send = [[x(p), bank(p, _slot(p, r, R) * S), b, 0, 0, 0, _flag(p, sub, r)] for p in peers]
        recv = [[bank(r, _slot(r, p, R) * S), out(p), b, _flag(r, sub, p), 8, 0] for p in peers]
    elif not blocks_in:  # pull all-gather: x once into this rank's bank, every peer told
        send = [[x(r), bank(r), b, 0, 0, 0, *[_flag(p, sub, r) for p in peers]]] if peers else []
        recv = [[bank(p), out(p), b, _flag(r, sub, p), 8, 0] for p in peers]
    else:  # pull all-to-all: block p into this rank's bank slot p, peer p told
        send = [[x(p), bank(r, _slot(r, p, R) * S), b, 0, 0, 0, _flag(p, sub, r)] for p in peers]
        recv = [[bank(p, _slot(p, r, R) * S), out(p), b, _flag(r, sub, p), 8, 0] for p in peers]
    if own:
        send.append([x(r), out(r), b, 0, 0, 0])
    plan.xfers(chunks, send, recv)
    return plan


def zero_all_gather(
    ctx,
    x: torch.Tensor,
    *,
    out: Optional[torch.Tensor] = None,
    chunks: Optional[int] = None,
    num_queues: Optional[int] = None,
    mode: Optional[str] = None,
) -> torch.Tensor:
    """``all_gather_into_tensor``: ``x [M, ...]`` per rank -> ``[R * M, ...]``, rank ``src``'s rows at
    ``src * M``; any dtype (moved as bytes). ``chunks`` pieces per peer (None: ``default_chunks``) over
    ``num_queues`` SDMA queues (None: ``default_num_queues``; at most half the lane's, 8 by default, as a
    launch posts the sends and the receives); ``mode`` ``"push"`` / ``"pull"`` picks the general path (None: push).
    An ``out`` in a ``zero_symmetric_empty`` buffer takes the one-hop path (chunks None: 1; and no copy of
    the own rows when ``x`` is ``out``'s own block)."""
    return _gather_like("zero_all_gather", x, ctx, out, chunks, num_queues, mode, False)
