###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""Ulysses all-to-all of a context-parallel pair, relayed over all GPUs of the node.

With two GPUs per context-parallel group, the Ulysses all-to-all sends each rank's block for its partner
over the one link between the two GPUs while the GPU's other links idle. The relay splits that block into a
direct part D1, one piece per GPU outside the pair, and a direct part D2, and moves them with two
all-to-alls on a group of all the node's GPUs (``relay_group``):

1. D1 to the partner, each piece to one GPU outside the pair;
2. every GPU forwards the pieces it received to the partner they are for, and D2 goes to the partner.

With n GPUs in the relay group, the direct parts take 2 / n of the block, so each link carries about 1 / n
of it per call (an eighth on 8 GPUs). Pieces are multiples of 64 elements (unaligned pieces slow the
collectives down); D2 takes the rest. The result is bitwise equal to the pair's all-to-all.

Every rank of ``relay_group`` must make the same relayed calls in the same order with the same shapes,
otherwise a call can hang, or return wrong data without an error.
"""

from functools import lru_cache
from typing import List, Optional, Tuple

import torch
import torch.distributed as dist

from primus_turbo.common.logger import logger

__all__ = ["MIN_RELAY_BYTES", "RELAY_CHUNK_BYTES", "relay_plan", "relay_applies", "relayed_all_to_all"]

_ALIGN = 64

# Smaller inputs take the pair's exchange: issuing the relay (two collectives and three copies) takes a roughly
# fixed host time, more in the functional form, which its bandwidth has to win back. Set from a sweep of
# benchmark/ops/training/bench_ulysses_relay_a2a.py on one node of 8 gfx950 GPUs: the in-place form breaks even at
# about half this size and the functional form at about three quarters of it; at this size both are faster.
MIN_RELAY_BYTES = 32 << 20

# (buffer, offset, numel): buffer "x" is the input, "r1" / "r2" the receive buffers of the two calls.
Segment = Tuple[str, int, int]


@lru_cache(maxsize=None)
def relay_plan(
    me: int, n: int, e: int, align: int = _ALIGN
) -> Tuple[List[int], List[Segment], List[int], List[Segment], List[Segment]]:
    """Plan for rank ``me`` of an ``n``-rank relay group whose pairs are ranks (2i, 2i + 1).

    The input holds two blocks of ``e`` elements in pair order (the block for rank 2i, then the one for
    2i + 1). Returns ``(sizes1, send1, sizes2, send2, out)``: the per-rank element counts of the two calls
    (each rank sends and receives the same count per peer), their send segments in rank order, and the
    segments of the output in order.
    """
    pair = (me // 2 * 2, me // 2 * 2 + 1)
    peer = me ^ 1
    outside = [k for k in range(n) if k not in pair]
    m = len(outside)
    er = e // n // align * align
    ed = e - er * m
    ed1 = ed // 2 // align * align
    ed2 = ed - ed1
    own, theirs = (me & 1) * e, (peer & 1) * e

    def sizes(direct):
        return [direct if k == peer else er if k in outside else 0 for k in range(n)]

    sizes1, sizes2 = sizes(ed1), sizes(ed2)
    start1 = [sum(sizes1[:k]) for k in range(n)]
    start2 = [sum(sizes2[:k]) for k in range(n)]
    send1, send2 = [], []
    for k in range(n):
        if k == peer:
            send1.append(("x", theirs, ed1))
            send2.append(("x", theirs + e - ed2, ed2))
        elif k in outside:
            send1.append(("x", theirs + ed1 + outside.index(k) * er, er))
            # what k's partner gave this rank for k in the first call
            send2.append(("r1", start1[k ^ 1], er))
    out = []
    for s in pair:
        if s == me:
            out.append(("x", own, e))
            continue
        out.append(("r1", start1[peer], ed1))
        out += [("r2", start2[k], er) for k in outside]
        out.append(("r2", start2[peer], ed2))
    return sizes1, send1, sizes2, send2, out


@torch.compiler.assume_constant_result  # runs while torch.compile traces, which cannot trace a logger call
def _log_unused(why: str) -> bool:
    logger.warning(f"ulysses_relay_group is not used, the Ulysses group exchanges directly: {why}", once=True)
    return True


def relay_applies(x: torch.Tensor, ulysses_group: dist.ProcessGroup, relay_group: dist.ProcessGroup) -> bool:
    """Whether the equal-split all-to-all of ``x`` on ``ulysses_group`` goes through ``relay_group``: the
    pair is ranks 2i and 2i + 1 of ``relay_group`` in the same order, the relay group has an even number of
    ranks, at least 4, and ``x`` is contiguous with an even number of elements and at least
    ``MIN_RELAY_BYTES``. Ranks with the same shapes decide the same. Groups the relay cannot use are logged
    once; an ``x`` it does not take is not."""
    if ulysses_group.size() != 2:
        _log_unused(f"it has {ulysses_group.size()} ranks, the relay needs 2")
        return False
    n = relay_group.size()
    if n < 4 or n % 2:
        _log_unused(f"the relay group has {n} ranks, the relay needs an even number, at least 4")
        return False
    if not x.is_contiguous() or x.numel() % 2:
        return False
    if x.numel() == 0 or x.numel() * x.element_size() < MIN_RELAY_BYTES:
        return False
    ranks = dist.get_process_group_ranks(relay_group)
    first = dist.get_rank(relay_group) // 2 * 2
    if dist.get_process_group_ranks(ulysses_group) != ranks[first : first + 2]:
        _log_unused("its two ranks are not ranks 2i and 2i + 1 of the relay group, in that order")
        return False
    return True


def _exchange(
    send: torch.Tensor,
    sizes: List[int],
    group: dist.ProcessGroup,
    functional: bool,
    recv: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    if functional:
        out = torch.ops._c10d_functional.all_to_all_single(send, sizes, sizes, group.group_name)
        return torch.ops._c10d_functional.wait_tensor(out)
    out = send.new_empty(sum(sizes)) if recv is None else recv
    dist.all_to_all_single(out, send, sizes, sizes, group=group)
    return out


# Peak memory. The relay's temporaries (two send buffers, two receive buffers) scale with the chunk, not
# with the input: the input's two blocks are relayed in chunks of at most RELAY_CHUNK_BYTES, every chunk's
# pieces are copied straight into one output allocated up front, and the first receive buffer is released
# before the second call. Eagerly (not under torch.compile), the send / receive buffers come from one
# workspace per (device, dtype), reused by every chunk and every call; the collectives are synchronous, so
# the current stream has waited for a chunk's exchange before the next chunk writes the buffers.
#
# Choosing the chunk size (``ulysses_relay_chunk_bytes`` of flash_attn_usp_func and TurboAttention, default
# RELAY_CHUNK_BYTES; 0 or negative = one chunk, no chunking):
#
#   Exchange size per call and rank:
#       S = MBS * (seq_len / cp) * heads * head_dim * element_size * t
#   where seq_len is the full sequence, cp = 2 (the relay's pair), and t is the number of tensors exchanged in
#   one call: 3 when Q, K and V go concatenated (the forward exchange of flash_attn_usp_func and its dQKV
#   backward), 1 for the output and its gradient. The output of each call (S bytes) is needed anyway; the
#   chunk sets what the relay adds on top:
#       compiled or functional path: about 1 x chunk of temporaries while a call runs, freed afterwards. Not
#       freed under a policy that saves the functional all-to-all: it keeps both receive buffers of every chunk
#       until the backward, (n - 1) / n of S with n ranks in the relay group. The chunk size does not change
#       that, so the steps below do not bound it;
#       eager in-place path (the backward, and the forward outside a selective activation checkpoint): a
#       workspace of about 2 x chunk, held between calls.
#   Number of chunks per call = ceil(S / chunk); each chunk costs two collectives and the copies around them.
#
#   1. Memory headroom H = device memory - peak reserved memory of the training step without the relay
#      (torch.cuda.max_memory_reserved, not max_memory_allocated: the caching allocator's reserved blocks are
#      what a new request has to fit next to).
#   2. If 2 * S <= H, use one chunk (chunk >= S): fewest collectives and copies.
#   3. Otherwise take the largest chunk with 2 * chunk <= H, and not below a few times MIN_RELAY_BYTES, so
#      each chunk still moves enough bytes to keep the links busy. A chunk of S / t (one of Q, K, V) is a
#      good first value when Q, K and V go concatenated.
#   4. Check with torch.cuda.memory_stats(): "num_alloc_retries" growing step to step (or hipFree / cudaFree
#      calls inside the step in a profiler trace) means the allocator frees and re-allocates device memory
#      to serve the relay, which stalls the GPU and delays FSDP's prefetch; lower the chunk until it stops.
#
#   S grows with MBS * seq_len / cp, the same product that sets activation memory, so at the largest MBS that
#   fits, a longer sequence comes with a smaller MBS and S stays about the same; headroom is what changes
#   between recipes (recompute policy, kept activations, model size). Re-check step 1 when they change.
RELAY_CHUNK_BYTES = 1 << 30
_WORKSPACE = {}


def _workspace(like: torch.Tensor, numel: int) -> torch.Tensor:
    key = (like.device, like.dtype)
    buf = _WORKSPACE.get(key)
    if buf is None or buf.numel() < numel:
        _WORKSPACE.pop(key, None)
        buf = None  # free the smaller buffer before the larger one is allocated
        buf = like.new_empty(numel)
        _WORKSPACE[key] = buf
    return buf[:numel]


def _num_chunks(e: int, element_size: int, chunk_bytes: int) -> int:
    if chunk_bytes <= 0:
        return 1
    c = -(-(2 * e * element_size) // chunk_bytes)
    return max(1, min(c, e // _ALIGN or 1))


def relayed_all_to_all(
    x: torch.Tensor,
    relay_group: dist.ProcessGroup,
    functional: bool,
    chunk_bytes: Optional[int] = None,
) -> torch.Tensor:
    """The pair's equal-split all-to-all of ``x`` along dim 0, relayed through ``relay_group``.

    Call only when ``relay_applies`` holds. ``functional=True`` uses ``_c10d_functional.all_to_all_single``
    (activation checkpointing can keep both calls' outputs), otherwise ``dist.all_to_all_single``.
    ``chunk_bytes``: the most bytes of the two blocks relayed per chunk (``None``: ``RELAY_CHUNK_BYTES``;
    0 or negative: one chunk). All ranks of ``relay_group`` must pass the same value.
    """
    flat = x.view(-1)
    me, n = dist.get_rank(relay_group), relay_group.size()
    e = flat.numel() // 2
    chunks = _num_chunks(e, flat.element_size(), RELAY_CHUNK_BYTES if chunk_bytes is None else chunk_bytes)
    ec = -(-e // chunks)
    ec = -(-ec // _ALIGN) * _ALIGN if chunks > 1 else ec
    reuse = not functional and not torch.compiler.is_compiling()
    result = torch.empty_like(flat)
    peer_blk = (me ^ 1) & 1

    for start in range(0, e, ec):
        ce = min(ec, e - start)
        sizes1, send1, sizes2, send2, out = relay_plan(me, n, ce)

        def src(b, o, k, bufs, ce=ce, start=start):
            if b == "x":  # chunk-local offset in the two-block layout -> offset in the input
                return flat[(o // ce) * e + start + o % ce :][:k]
            return bufs[b][o : o + k]

        def gather(segments, bufs, dst):
            parts = [src(b, o, k, bufs) for b, o, k in segments if k]
            if dst is None:
                return torch.cat(parts) if parts else flat.new_empty(0)
            return torch.cat(parts, out=dst) if parts else dst

        n1, n2 = sum(sizes1), sum(sizes2)
        ws = _workspace(flat, 2 * n1 + 2 * n2) if reuse else None
        bufs = {}
        s1 = gather(send1, bufs, ws[:n1] if reuse else None)
        bufs["r1"] = _exchange(s1, sizes1, relay_group, functional, ws[n1 : 2 * n1] if reuse else None)
        del s1
        s2 = gather(send2, bufs, ws[2 * n1 : 2 * n1 + n2] if reuse else None)
        # the output's pieces, in order: this rank's own block, then the partner's from r1 and r2
        pos = peer_blk * e + start
        _, o, k = next(seg for seg in out if seg[0] == "r1")  # one r1 piece, first in the partner's block
        result[pos : pos + k].copy_(bufs["r1"][o : o + k])
        bufs.pop("r1")
        bufs["r2"] = _exchange(s2, sizes2, relay_group, functional, ws[2 * n1 + n2 :] if reuse else None)
        del s2
        for b, o, k in out:
            if b == "x":  # own block: offset o is the block start
                blk = o // ce
                result[blk * e + start : blk * e + start + k].copy_(flat[blk * e + start :][:k])
            elif b == "r2":
                result[pos : pos + k].copy_(bufs["r2"][o : o + k])
            if b != "x":
                pos += k
        bufs.clear()
    return result.view_as(x)
