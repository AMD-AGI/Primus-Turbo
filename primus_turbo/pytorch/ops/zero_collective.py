###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""Zero* standalone collectives for gfx1250 (all-gather and all-to-all: gfx950 too): all-gather,
reduce-scatter, all-reduce and (even) all-to-all whose data only the SDMA copy engines move, with the
packets written by a GPU kernel (``Poster.post_xfers``) into user-mode queues. The reduce-scatter's sum
runs on a few compute units and reads this GPU's memory only. See ``docs/features/zero.md``.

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

gfx950 (MI355X): all-gather and all-to-all only (no reduce kernel yet); the epochs stay on the host, so
no CUDA graph capture; and ``num_queues`` is not used: every xfer has a queue of its own, the copies to
a peer on that link's SDMA engine and everything else on the engines no link uses
(``ZeroPusher._xfer_engines``).

Paths: the general one moves the peers' data through this rank's bank of the Zero* workspace (two hops:
``push`` lands it there, ``pull`` reads it from the sender's bank; the receiver's engines copy it into
``out``). When ``out`` lies in a buffer from ``zero_symmetric_empty`` (at the same offset on every rank),
the peers' engines write straight into it (one hop), after this rank's engines have told them it entered
the call (``READY``).
"""

from typing import Optional, Sequence

import torch
import torch.distributed as dist

from primus_turbo.common import envs
from primus_turbo.pytorch.core.symm_mem import SymmetricMemory
from primus_turbo.pytorch.kernels.zero.plan import Plan, bank, buf, flag, launch, piece
from primus_turbo.pytorch.kernels.zero.pusher import get_zero_pusher
from primus_turbo.pytorch.kernels.zero.runtime import arch as _arch
from primus_turbo.pytorch.kernels.zero.runtime import require as _require_module
from primus_turbo.pytorch.kernels.zero.workspace import COLLECTIVES_FLAG_REGION, MAX_CHUNKS

__all__ = [
    "zero_all_gather",
    "zero_all_reduce",
    "zero_all_to_all",
    "zero_reduce_scatter",
    "zero_symmetric_empty",
]

# int64 sub-regions of COLLECTIVES_FLAG_REGION: piece (src, c) of an op, and READY of rank src for piece c,
# at its base + src * MAX_CHUNKS + c
AG_SUB, RS_SUB, A2A_SUB, READY_SUB = 0, 1024, 2048, 3072
# zero_all_reduce: the done flag of this rank's reduced piece c, at its base + rank * MAX_CHUNKS + c
RD_SUB = 4096
# zero_all_reduce: the reduce's tile counter set (ZeroPusher.counters)
AR_TILE_SLOT = "all_reduce"
PIECE_ALIGN = 256
# a segment boundary drains the pipeline (the next segment's pushes wait for this one's reduce / copies),
# so cover reduce-scatters up to 1 GiB per rank at R = 4 in one segment; the banks grow only on demand
DEFAULT_BANK_CAP = 1 << 30
# per-peer block bytes from which a symmetric out takes the one-hop path
ONE_HOP_MIN_BYTES = 2 << 20
MODES = ("push", "pull")


def _bank_cap() -> int:
    mb = envs.PRIMUS_TURBO_ZERO_BANK_MB
    return mb << 20 if mb else DEFAULT_BANK_CAP


def _align(value: int, alignment: int) -> int:
    return (value + alignment - 1) // alignment * alignment


def _check_arch(name: str, archs: tuple = ("gfx1250",)) -> None:
    if _arch() not in archs:
        raise RuntimeError(f"{name}: runs on {' and '.join(archs)} only, not {_arch()}")


# all-gather and all-to-all only move bytes; reduce-scatter and all-reduce need the reduce kernel, which
# gfx950 has none of
GATHER_ARCHS = ("gfx1250", "gfx950")

_ABSENT = [0, 0, 0, 0, 0, 1]  # an xfer of no bytes: no packets


def _send(peers: Sequence, own=None, signal=None, local=None, spread: bool = False) -> list:
    """The send list of an Xfer post: ``peers`` the xfers to the peers (one each, or none), ``own`` the copy
    of the own block, ``signal`` an xfer that copies nothing, ``local`` a copy into the own bank. gfx950
    gives each a queue by its place in the list (``ZeroPusher._xfer_engines``): xfer j to peer j, then
    the copy that stays on this rank (``local``, else ``own``) and last the signal (with a ``local``: the
    own copy), absent ones as empty xfers; not for a ``spread`` post (``ZeroPusher.xfers``)."""
    if _arch() != "gfx950" or spread:
        return (
            [x for x in (signal, local) if x is not None] + list(peers) + ([own] if own is not None else [])
        )
    assert signal is None or local is None
    first, second = (local, own) if local is not None else (own, signal)
    return list(peers) + [_ABSENT if x is None else x for x in (first, second)]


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
    assert 1 <= chunks <= MAX_CHUNKS, f"chunks={chunks}"
    return chunks


# ---- symmetric buffers (the one-hop path) ----

_SYMMETRIC: dict = {}  # group name -> [(base, end, heaps, symm_mem)]


def zero_symmetric_empty(shape: Sequence[int], dtype: torch.dtype, group: dist.ProcessGroup) -> torch.Tensor:
    """A buffer mapped on every rank of ``group`` (collective: every rank, same order, same shape). An
    ``out`` of ``zero_all_gather`` / ``zero_all_to_all`` inside it, at the same offset on every rank, takes
    the one-hop path.     Buffers live until the process exits."""
    _check_arch("zero_symmetric_empty", GATHER_ARCHS)
    if torch.cuda.is_current_stream_capturing():
        raise RuntimeError(
            "zero_symmetric_empty maps memory on every rank; call it before CUDA graph capture"
        )
    shape = tuple(shape)
    numel = 1
    for s in shape:
        numel *= s
    nbytes = numel * torch.empty((), dtype=dtype).element_size()
    sm = SymmetricMemory(group, max(nbytes, PIECE_ALIGN), signal_pad_size=0)
    heaps = list(sm.buffer_ptrs)
    base = heaps[group.rank()]
    _SYMMETRIC.setdefault(group.group_name, []).append((base, base + nbytes, heaps, sm))
    return sm.get_buffer(group.rank(), shape, dtype)


def _symmetric(group: dist.ProcessGroup, t: torch.Tensor):
    """The peers' addresses of ``t`` (``heaps[p] + offset``) if it lies in a symmetric buffer, else None."""
    ptr, end = t.data_ptr(), t.data_ptr() + _nbytes(t)
    for base, bend, heaps, _ in _SYMMETRIC.get(group.group_name, ()):
        if base <= ptr and end <= bend:
            return [h + ptr - base for h in heaps]
    return None


# ---- the ops ----


def _out(out: Optional[torch.Tensor], shape, like: torch.Tensor, name: str) -> torch.Tensor:
    if out is None:
        return torch.empty(shape, dtype=like.dtype, device=like.device)
    assert out.dtype == like.dtype and tuple(out.shape) == tuple(shape) and out.is_contiguous(), (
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


def _gather_like(name, x, group, out, chunks, num_queues, mode, blocks_in):
    """All-gather (``blocks_in`` False: every peer gets all of ``x``) and all-to-all (True: peer d gets
    block d of ``x``): both send one M-byte block per peer and receive one per peer into ``out``."""
    _check_arch(name, GATHER_ARCHS)
    assert x.is_contiguous(), f"{name}: x must be contiguous"
    assert mode in (None,) + MODES, f"{name}: mode {mode!r}"
    # num_queues at most half the lane's (8 by default): one launch posts the sends and the receives,
    # num_queues queues each, and the registry refuses a launch whose queues exceed the lane
    mode = mode or "push"
    R, rank = group.size(), group.rank()
    sub = A2A_SUB if blocks_in else AG_SUB
    if blocks_in:
        assert x.shape[0] % R == 0, f"{name}: {x.shape[0]} rows, not a multiple of {R} ranks"
        out = _out(out, x.shape, x, name)
        M = _nbytes(x) // R
    else:
        out = _out(out, (R * x.shape[0], *x.shape[1:]), x, name)
        M = _nbytes(x)
    xp, op = x.data_ptr(), out.data_ptr()
    # the own block moves unless x already is out's (the same on every rank, SPMD)
    own = xp + (rank * M if blocks_in else 0) != op + rank * M

    # small blocks: the one-hop path's READY round trip costs more than the receiver's copy out of the bank
    peer_out = _symmetric(group, out) if R > 1 and M > ONE_HOP_MIN_BYTES else None
    if M == 0:
        return out
    if _arch() == "gfx950":
        # the Xfer posts have queues of their own, a fixed one per xfer (ZeroPusher._xfer_engines)
        num_queues = None
        if R == 1:  # no SDMA queues without a peer
            if own:
                out.copy_(x)
            return out
    if peer_out is not None:
        # nothing on the receiver consumes pieces early: one piece per peer, each on its own engine
        chunks = _chunks(chunks or 1, M)
        pusher = get_zero_pusher(group, 1, num_queues)
        pusher.start()
        bufs = {"x": xp, "out": op}
        bufs.update({("out", p): peer_out[p] for p in pusher.peers})
        launch(pusher, bufs, _one_hop_plan, M, chunks, sub, blocks_in, own)
        pusher.join()
        return out
    cap = _bank_cap()
    per_slot = cap if (mode == "pull" and not blocks_in) else cap // max(1, R - 1)
    for s0, b in _segments(M, per_slot):
        S = _align(b, PIECE_ALIGN)
        bank_need = S if (mode == "pull" and not blocks_in) else (R - 1) * S
        pusher = get_zero_pusher(group, max(bank_need, 1), num_queues)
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
            _spread(pusher, mode, blocks_in),
        )
        pusher.join()
    return out


def _spread(pusher, mode: str, blocks_in: bool) -> bool:
    """gfx950, the pull all-gather when the receive copies run on the link engines (too few free ones,
    ``ZeroPusher._xfer_engines``): its sends are two copies that stay on this rank (``x`` into the bank,
    the own block) and its links are idle until the bank fills, so the pieces of the two go round all
    the link engines rather than one after the other on the one free engine."""
    return _arch() == "gfx950" and mode == "pull" and not blocks_in and pusher.xfer_poll_queues > 0


def _one_hop_plan(r: int, R: int, M: int, chunks: int, sub: int, blocks_in: bool, own: bool) -> Plan:
    """The one-hop all-gather / all-to-all of rank ``r``: every peer's engines write their blocks straight
    into ``r``'s ``out`` once ``r``'s engines have raised READY (``r`` entered the call)."""
    plan = Plan(r, R)

    def x(d):  # r's block for rank d
        return buf("x", r, d * M if blocks_in else 0)

    # READY: no copy, but one piece per chunk (empty pieces are skipped with their fences)
    send = _send(
        [[x(p), buf("out", p, r * M), M, _flag(r, READY_SUB, p), 8, 0, _flag(p, sub, r)] for p in plan.peers],
        own=[x(r), buf("out", r, r * M), M, 0, 0, 0] if own else None,
        signal=[0, 0, chunks * PIECE_ALIGN, 0, 0, 1, *[_flag(p, READY_SUB, r) for p in plan.peers]],
    )
    recv = [[0, 0, M, _flag(r, sub, p), 8, 1] for p in plan.peers]
    plan.xfers(chunks, send, recv)
    return plan


def _bank_plan(
    r: int,
    R: int,
    M: int,
    b: int,
    chunks: int,
    mode: str,
    sub: int,
    blocks_in: bool,
    own: bool,
    spread: bool = False,
) -> Plan:
    """One segment (``b`` bytes per block, buffers at the segment) of the two-hop all-gather / all-to-all
    of rank ``r``. ``spread`` (gfx950, pull all-gather): see ``_spread``."""
    plan = Plan(r, R)
    S = _align(b, PIECE_ALIGN)

    def x(d):
        return buf("x", r, d * M if blocks_in else 0)

    def out(d):
        return buf("out", r, d * M)

    peers, local = plan.peers, None
    if mode == "push":
        send = [[x(p), bank(p, _slot(p, r, R) * S), b, 0, 0, 0, _flag(p, sub, r)] for p in peers]
        recv = [[bank(r, _slot(r, p, R) * S), out(p), b, _flag(r, sub, p), 8, 0] for p in peers]
    elif not blocks_in:  # pull all-gather: x once into this rank's bank, every peer told
        send = [_ABSENT] * len(peers) if _arch() == "gfx950" and not spread else []
        local = [x(r), bank(r), b, 0, 0, 0, *[_flag(p, sub, r) for p in peers]] if peers else None
        recv = [[bank(p), out(p), b, _flag(r, sub, p), 8, 0] for p in peers]
    else:  # pull all-to-all: block p into this rank's bank slot p, peer p told
        send = [[x(p), bank(r, _slot(r, p, R) * S), b, 0, 0, 0, _flag(p, sub, r)] for p in peers]
        recv = [[bank(p, _slot(p, r, R) * S), out(p), b, _flag(r, sub, p), 8, 0] for p in peers]
    spread = spread and mode == "pull" and not blocks_in
    send = _send(send, own=[x(r), out(r), b, 0, 0, 0] if own else None, local=local, spread=spread)
    plan.xfers(chunks, send, recv, spread)
    return plan


def zero_all_gather(
    x: torch.Tensor,
    group: dist.ProcessGroup,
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
    return _gather_like("zero_all_gather", x, group, out, chunks, num_queues, mode, False)


def zero_all_to_all(
    x: torch.Tensor,
    group: dist.ProcessGroup,
    *,
    out: Optional[torch.Tensor] = None,
    chunks: Optional[int] = None,
    num_queues: Optional[int] = None,
    mode: Optional[str] = None,
) -> torch.Tensor:
    """``all_to_all_single`` with even splits: ``x [R * M, ...]``, row block ``d`` for rank ``d``; ``out``
    block ``src`` from rank ``src``; any dtype. ``chunks``, ``num_queues``, ``mode`` and the one-hop path as
    in ``zero_all_gather``."""
    return _gather_like("zero_all_to_all", x, group, out, chunks, num_queues, mode, True)


def zero_reduce_scatter(
    x: torch.Tensor,
    group: dist.ProcessGroup,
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
    assert x.is_contiguous(), f"{name}: x must be contiguous"
    assert x.dtype in (torch.bfloat16, torch.float32), f"{name}: bf16 or fp32, got {x.dtype}"
    R, rank = group.size(), group.rank()
    assert x.shape[0] % R == 0, f"{name}: {x.shape[0]} rows, not a multiple of {R} ranks"
    out = _out(out, (x.shape[0] // R, *x.shape[1:]), x, name)
    B = _nbytes(x) // R
    eb = x.element_size()
    if B == 0:
        return out
    xp = x.data_ptr()
    if R == 1:
        pusher = get_zero_pusher(group, 1, num_queues)
        pusher.start()
        launch(pusher, {"x": xp, "out": out.data_ptr()}, _local_copy_plan, B)
        pusher.join()
        return out
    module = _require_module()
    flat = out.view(-1)
    per_slot = _bank_cap() // (R - 1)
    for s0, b in _segments(B, per_slot // eb * eb):
        S = _align(b, PIECE_ALIGN)
        pusher = get_zero_pusher(group, (R - 1) * S, num_queues)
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


def zero_all_reduce(
    x: torch.Tensor,
    group: dist.ProcessGroup,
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
    assert x.is_contiguous(), f"{name}: x must be contiguous"
    assert x.dtype in (torch.bfloat16, torch.float32), f"{name}: bf16 or fp32, got {x.dtype}"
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
        _all_reduce_blocks(x.data_ptr(), out, B * eb, group, chunks, num_queues, num_cus)
    if tail:
        _all_reduce_blocks(padded.data_ptr(), padded, bt * eb, group, chunks, num_queues, num_cus)
        out.view(-1)[R * B :].copy_(padded[:tail])
    return out


def _all_reduce_blocks(xp: int, out: torch.Tensor, B: int, group, chunks, num_queues, num_cus) -> None:
    """The all-reduce of the R blocks of ``B`` bytes at ``xp`` into the first ``R * B`` bytes of ``out``."""
    R, rank = group.size(), group.rank()
    eb = out.element_size()
    op = out.data_ptr()
    peer_out = _symmetric(group, out)
    # bank slot sets: the reduce-scatter's and (two hops) the gathered blocks'
    sets = 1 if peer_out is not None else 2
    module = _require_module()
    flat = out.view(-1)
    for s0, b in _segments(B, _bank_cap() // (sets * (R - 1)) // eb * eb):
        S = _align(b, PIECE_ALIGN)
        pusher = get_zero_pusher(group, sets * (R - 1) * S, num_queues)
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
