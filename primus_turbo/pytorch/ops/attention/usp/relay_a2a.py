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
otherwise the group's collectives hang.
"""

from functools import lru_cache
from typing import List, Tuple

import torch
import torch.distributed as dist

__all__ = ["MIN_RELAY_BYTES", "relay_plan", "relay_applies", "relayed_all_to_all"]

_ALIGN = 64

# Smaller inputs take the pair's exchange: below this, issuing the relay (two collectives and three copies)
# costs more host time than its bandwidth saves, most of all in the functional form.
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


def relay_applies(x: torch.Tensor, ulysses_group: dist.ProcessGroup, relay_group: dist.ProcessGroup) -> bool:
    """Whether the equal-split all-to-all of ``x`` on ``ulysses_group`` goes through ``relay_group``: the
    pair is ranks 2i and 2i + 1 of ``relay_group`` in the same order, the relay group has an even number of
    ranks, at least 4, and ``x`` is contiguous with an even number of elements and at least
    ``MIN_RELAY_BYTES``. Ranks with the same shapes decide the same."""
    if ulysses_group.size() != 2:
        return False
    n = relay_group.size()
    if n < 4 or n % 2 or not x.is_contiguous() or x.numel() % 2:
        return False
    if x.numel() == 0 or x.numel() * x.element_size() < MIN_RELAY_BYTES:
        return False
    ranks = dist.get_process_group_ranks(relay_group)
    first = dist.get_rank(relay_group) // 2 * 2
    return dist.get_process_group_ranks(ulysses_group) == ranks[first : first + 2]


def _exchange(
    send: torch.Tensor, sizes: List[int], group: dist.ProcessGroup, functional: bool
) -> torch.Tensor:
    if functional:
        out = torch.ops._c10d_functional.all_to_all_single(send, sizes, sizes, group.group_name)
        return torch.ops._c10d_functional.wait_tensor(out)
    out = send.new_empty(sum(sizes))
    dist.all_to_all_single(out, send, sizes, sizes, group=group)
    return out


def relayed_all_to_all(x: torch.Tensor, relay_group: dist.ProcessGroup, functional: bool) -> torch.Tensor:
    """The pair's equal-split all-to-all of ``x`` along dim 0, relayed through ``relay_group``.

    Call only when ``relay_applies`` holds. ``functional=True`` uses ``_c10d_functional.all_to_all_single``
    (activation checkpointing can keep both calls' outputs), otherwise ``dist.all_to_all_single``.
    """
    flat = x.view(-1)
    sizes1, send1, sizes2, send2, out = relay_plan(
        dist.get_rank(relay_group), relay_group.size(), flat.numel() // 2
    )
    bufs = {"x": flat}

    def gather(segments):
        parts = [bufs[b][o : o + k] for b, o, k in segments if k]
        return torch.cat(parts) if parts else flat.new_empty(0)

    bufs["r1"] = _exchange(gather(send1), sizes1, relay_group, functional)
    bufs["r2"] = _exchange(gather(send2), sizes2, relay_group, functional)
    return gather(out).view_as(x)
