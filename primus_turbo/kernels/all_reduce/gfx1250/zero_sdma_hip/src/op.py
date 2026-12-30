###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""``zero_all_reduce`` of production's primus_turbo/pytorch/ops/zero_collective.py (cacd0a7a), and the helpers it uses, on the Cell's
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


def zero_all_reduce(
    ctx,
    x: torch.Tensor,
    *,
    out: Optional[torch.Tensor] = None,
    chunks: Optional[int] = None,
    num_queues: Optional[int] = None,
    num_cus: Optional[int] = None,
) -> torch.Tensor:
    """``all_reduce`` (sum): ``x`` per rank -> the sum over the ranks, of ``x``'s shape; bf16 or fp32,
    accumulated in fp32 in src order ``0 .. R - 1``, so every rank gets the same bits. ``out`` may be ``x``
    (in place). One call over the flattened ``x`` in R blocks: the peers' engines push their partials of
    this rank's block into its bank as in ``zero_reduce_scatter``, the reduce writes the sum into this
    rank's block of ``out``, and as each of its ``chunks`` pieces is done this rank's engines send it on to
    every peer: straight into the peer's ``out`` when ``out`` lies in a ``zero_symmetric_empty`` buffer (at
    the same offset on every rank), else through the peer's bank (two hops). The blocks are a multiple of
    256 bytes; the elements past the last whole block (fewer than R blocks of 256 bytes) go the same way
    through a zero-padded copy. ``chunks`` pieces per block (None: ``default_ar_chunks``); ``num_queues``,
    ``num_cus`` as in ``zero_reduce_scatter``."""
    name = "zero_all_reduce"
    _check_arch(name)
    group = ctx.group
    if not x.is_contiguous():
        raise ValueError(f"{name}: x must be contiguous")
    if x.dtype not in (torch.bfloat16, torch.float32):
        raise ValueError(f"{name}: bf16 or fp32, got {x.dtype}")
    out = _out(out, x.shape, x, name)
    n = x.numel()
    if n == 0:
        return out
    R = group.size()
    if R == 1:
        if out.data_ptr() != x.data_ptr():
            out.copy_(x)
        return out
    eb = x.element_size()
    align = PIECE_ALIGN // eb
    B = n // R // align * align
    tail = n - R * B
    if tail:
        bt = -(-tail // R)
        padded = torch.zeros(R * bt, dtype=x.dtype, device=x.device)
        padded[:tail].copy_(x.view(-1)[R * B :])
    if B:
        _all_reduce_blocks(x.data_ptr(), out, B * eb, ctx, chunks, num_queues, num_cus)
    if tail:
        _all_reduce_blocks(padded.data_ptr(), padded, bt * eb, ctx, chunks, num_queues, num_cus)
        out.view(-1)[R * B :].copy_(padded[:tail])
    return out


def _all_reduce_blocks(xp: int, out: torch.Tensor, B: int, ctx, chunks, num_queues, num_cus) -> None:
    """The all-reduce of the R blocks of ``B`` bytes at ``xp`` into the first ``R * B`` bytes of ``out``."""
    group = ctx.group
    R, rank = group.size(), group.rank()
    eb = out.element_size()
    op = out.data_ptr()
    peer_out = _symmetric(ctx, out)
    # bank slot sets: the reduce-scatter's and (two hops) the gathered blocks'
    sets = 1 if peer_out is not None else 2
    module = _require_module()
    flat = out.view(-1)
    for s0, b in _segments(B, _bank_cap(ctx) // (sets * (R - 1)) // eb * eb):
        S = _align(b, PIECE_ALIGN)
        pusher = ctx.pusher(sets * (R - 1) * S, num_queues)
        pusher.start()
        c = _chunks(chunks or default_ar_chunks(b, R), b)
        bufs = {"x": xp + s0, "out": op + s0}
        if peer_out is not None:
            bufs.update({("out", p): peer_out[p] + s0 for p in pusher.peers})
        launch(pusher, bufs, _ar_plan, B, b, c, peer_out is not None)
        flags = pusher.flag_addr(rank, COLLECTIVES_FLAG_REGION)
        module.reduce(
            xp + rank * B + s0,
            pusher.call_bank(rank),
            flat[(rank * B + s0) // eb : (rank * B + s0 + b) // eb],
            flags + RS_SUB * 8,
            pusher.call_epoch(),
            S,
            R,
            rank,
            c,
            num_cus or 0,
            done=flags + (RD_SUB + rank * MAX_CHUNKS) * 8,
            tiles=pusher.counters(c, AR_TILE_SLOT).data_ptr(),
            **pusher.epoch_args(),
        )
        pusher.join()


def _ar_plan(r: int, R: int, B: int, b: int, chunks: int, one_hop: bool) -> Plan:
    """One segment (``b`` bytes per block, buffers at the segment) of the all-reduce of rank ``r``: the
    reduce-scatter's pushes, then on the same queues the sends of this rank's reduced pieces, each behind
    the reduce's done flag of the piece. The pushes never wait, so the sends cannot hold them up."""
    plan = Plan(r, R)
    S = _align(b, PIECE_ALIGN)
    peers = plan.peers
    done = _flag(r, RD_SUB, r)
    mine = buf("out", r, r * B)
    rs = [[buf("x", r, p * B), bank(p, _slot(p, r, R) * S), b, 0, 0, 0, _flag(p, RS_SUB, r)] for p in peers]
    if one_hop:
        ag = [[mine, buf("out", p, r * B), b, done, 8, 0, _flag(p, AG_SUB, r)] for p in peers]
        recv = [[0, 0, b, _flag(r, AG_SUB, p), 8, 1] for p in peers]
    else:
        G = (R - 1) * S
        ag = [[mine, bank(p, G + _slot(p, r, R) * S), b, done, 8, 0, _flag(p, AG_SUB, r)] for p in peers]
        recv = [
            [bank(r, G + _slot(r, p, R) * S), buf("out", r, p * B), b, _flag(r, AG_SUB, p), 8, 0]
            for p in peers
        ]
    plan.xfers(chunks, rs, recv)
    plan.xfers(chunks, ag, [])
    for c in range(chunks):
        off, size = piece(b, chunks, c)
        if size:
            plan.step(
                f"reduce of piece {c}",
                waits=[_flag(r, RS_SUB, p) + 8 * c for p in peers],
                reads=[(bank(r, _slot(r, p, R) * S + off), size) for p in peers],
                writes=[(mine + off, size)],
                produces=[done + 8 * c],
            )
    return plan
