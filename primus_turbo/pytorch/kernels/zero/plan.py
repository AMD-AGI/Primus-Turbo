###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""Static plans of the Zero* SDMA calls (``Zero research notes 06`` §4.4, §6.5): what one call of an op posts on
this rank's SDMA queues, as the ``ZeroPusher`` posts that move it, and what the op's kernels (GEMM tiles,
the reduce) wait for, read, write and signal. A plan is built once per shape for every rank of the group,
checked, cached, and launched through the pusher, which writes the packets a direct call would.

The checks take every rank's plan together, with each post expanded into its queues' items as the post
kernel lays them out (``csrc/kernels/zero/collective/zero_collective.cu``):

- every polled flag or counter has a producer in the call (else its queue waits forever);
- no flag or counter has two producers (a poll for at least the value lets the first one through);
- the wait-for graph is acyclic (edges: an item to the next on its queue, a producer to whoever polls
  its signal);
- two accesses of the same bytes, one of them a write, are ordered by a signal: one access's producer
  signal is polled on the way to the other. The queue order alone is not taken to order two copies.

The ring space of the posts and the queues of a launch against the lane stay with the post kernel's host
checks, which every post passes through. Accesses across calls (a bank reused two calls later, ``x`` or
``out`` reused after the join) are the epochs' and the join's, not the plan's."""

import inspect
from typing import Callable, Sequence

from primus_turbo.pytorch.kernels.zero.pusher import ZeroPusher
from primus_turbo.pytorch.kernels.zero.runtime import arch as _arch
from primus_turbo.pytorch.kernels.zero.workspace import MAX_CHUNKS

XFER_ALIGN = 256  # zero_collective.h kXferAlign


class PlanError(RuntimeError):
    pass


class Sym:
    """A symbolic address: ``kind`` ``"buf"`` (the call's buffer ``name`` on rank ``owner``), ``"bank"``
    (``owner``'s bank of the call), ``"flag"`` (``owner``'s flag region ``name``) or ``"ctr"`` (``owner``'s
    tile counter set ``name`` = ``(chunks, slot)``, which the pusher resolves itself), plus ``off`` bytes."""

    __slots__ = ("kind", "name", "owner", "off")

    def __init__(self, kind: str, name, owner: int, off: int = 0):
        self.kind, self.name, self.owner, self.off = kind, name, owner, off

    def __add__(self, n: int) -> "Sym":
        return Sym(self.kind, self.name, self.owner, self.off + n)

    def space(self) -> tuple:
        return (self.kind, self.name, self.owner)

    def key(self) -> tuple:
        return (self.kind, self.name, self.owner, self.off)

    def __repr__(self) -> str:
        if self.kind == "flag":
            return f"flag(rank {self.owner}, region {self.name}, {self.off // 8})"
        if self.kind == "ctr":
            return f"counter(rank {self.owner}, set {self.name}, {self.off // 8})"
        name = f" {self.name}" if self.kind == "buf" else ""
        return f"{self.kind}{name}(rank {self.owner}) + {self.off}"


def buf(name, owner: int, off: int = 0) -> Sym:
    return Sym("buf", name, owner, off)


def bank(owner: int, off: int = 0) -> Sym:
    return Sym("bank", None, owner, off)


def flag(owner: int, region: int, index: int) -> Sym:
    return Sym("flag", region, owner, index * 8)


def counter(owner: int, chunks: int, slot: int = 0) -> Sym:
    return Sym("ctr", (chunks, slot), owner, 0)


def piece(nbytes: int, chunks: int, c: int) -> tuple:
    """(offset, size) of piece ``c`` of an Xfer of ``nbytes`` in ``chunks`` pieces (``xfer_piece``)."""
    P = -(-nbytes // chunks)
    P = -(-P // XFER_ALIGN) * XFER_ALIGN
    off = min(c * P, nbytes)
    return off, min(nbytes - off, P)


class Step:
    """A kernel's part that the plan's items depend on or feed (e.g. a GEMM's tiles of one chunk): it
    waits for ``waits``, then reads ``reads`` and writes ``writes`` (``(Sym, bytes)``), then raises
    ``produces``."""

    __slots__ = ("name", "waits", "reads", "writes", "produces")

    def __init__(self, name, waits=(), reads=(), writes=(), produces=()):
        self.name, self.waits, self.reads, self.writes, self.produces = name, waits, reads, writes, produces


class Plan:
    """One call of an op on rank ``rank`` of ``num_ranks``: its posts, in order, as the ``ZeroPusher`` method
    and keyword arguments (addresses as ``Sym``; ``"buf"`` ones come from the call's buffers at launch),
    and the steps of its kernels."""

    def __init__(self, rank: int, num_ranks: int):
        self.rank, self.num_ranks = rank, num_ranks
        self.peers = [(rank + i) % num_ranks for i in range(1, num_ranks)]
        self.posts: list = []
        self.steps: list = []

    def xfers(self, chunks: int, send: Sequence, recv: Sequence, spread: bool = False) -> None:
        kw = dict(chunks=chunks, send=list(send), recv=list(recv))
        if spread:
            kw["spread"] = True
        self.posts.append(("xfers", kw))

    def push(self, **kw) -> None:
        self.posts.append(("push", kw))

    def notify(self, **kw) -> None:
        self.posts.append(("notify", kw))

    def pull(self, **kw) -> None:
        self.posts.append(("pull", kw))

    def step(self, name, waits=(), reads=(), writes=(), produces=()) -> None:
        self.steps.append(Step(name, list(waits), list(reads), list(writes), list(produces)))


def launch(pusher, bufs: dict, describe: Callable[..., Plan], *args) -> None:
    """Post this rank's plan ``describe(rank, num_ranks, *args)`` of the call ``pusher`` has started, with the
    call's buffers: ``bufs[name]`` the address of buffer ``name`` on this rank, ``bufs[(name, rank)]`` on
    another rank. ``args`` (hashable) must hold everything the plan depends on but the rank; the plan is
    built and checked on its first call (``get_plan``), then resolved once per bank variant on ``pusher``."""
    key = (describe, args, pusher.bank_variant())
    posts = pusher.plans.get(key)
    if posts is None:
        posts = pusher.plans[key] = _prepare(get_plan(pusher, describe, *args), pusher)
    rank = pusher.rank
    for method, a, patches, copies in posts:
        if patches:
            a = list(a)
            for i in copies:
                a[i] = [v[:] if v.__class__ is list else v for v in a[i]]
            for path, s in patches:
                value = (bufs[s.name] if s.owner == rank else bufs[(s.name, s.owner)]) + s.off
                if len(path) == 1:
                    a[path[0]] = value
                elif len(path) == 2:
                    a[path[0]][path[1]] = value
                else:
                    a[path[0]][path[1]][path[2]] = value
        getattr(pusher, method)(*a)


def _positional(method: str, kw: dict) -> list:
    """``kw`` of a ``ZeroPusher`` method as its positional arguments, up to the last one that differs from
    the default (a call by position costs the host a fraction of one by keyword)."""
    params = list(inspect.signature(getattr(ZeroPusher, method)).parameters.values())[1:]
    unknown = set(kw) - {p.name for p in params}
    if unknown:
        raise PlanError(f"ZeroPusher.{method} takes no {sorted(unknown)}")

    def given(p):
        if p.name not in kw:
            return False
        v, d = kw[p.name], p.default
        return d is inspect.Parameter.empty or type(v) is not type(d) or v != d

    last = max((i for i, p in enumerate(params) if given(p)), default=-1)
    return [kw[p.name] if p.name in kw else p.default for p in params[: last + 1]]


def _prepare(plan: Plan, pusher) -> list:
    """The plan's posts with the flags and banks resolved on ``pusher`` for its current bank variant, and
    where the buffers go: (method, positional arguments, [(path, Sym)], arguments whose lists the launch
    copies)."""

    def walk(v, path, patches):
        if isinstance(v, Sym):
            if v.kind == "buf":
                patches.append((path, v))
                return 0
            if v.kind == "bank":
                return pusher.call_bank(v.owner) + v.off
            if v.kind == "flag":
                return pusher.flag_addr(v.owner, v.name) + v.off
            raise PlanError(f"{v!r}: the pusher resolves counters itself")
        if isinstance(v, list):
            return [walk(x, path + (i,), patches) for i, x in enumerate(v)]
        return v

    out = []
    for method, kw in plan.posts:
        patches: list = []
        a = [walk(v, (i,), patches) for i, v in enumerate(_positional(method, kw))]
        out.append((method, a, patches, sorted({p[0] for p, _ in patches if len(p) > 1})))
    return out


# ---- expansion into queue items (csrc/kernels/zero/collective/zero_collective.cu: PushItems, XferItems) ----


class _Item:
    __slots__ = ("polls", "fences", "reads", "writes", "desc")

    def __init__(self, polls, fences, reads, writes, desc):
        self.polls, self.fences, self.reads, self.writes, self.desc = polls, fences, reads, writes, desc


def _role(method: str, kw: dict, arch: str) -> str:
    """The pusher's poster of a post (``ZeroPusher._gated_or_send``, ``pull``)."""
    if method == "pull":
        return "local" if arch == "gfx950" and kw.get("local") else "recv"
    if method in ("push", "notify"):
        return "gated" if arch != "gfx950" and kw.get("counter_add") and not kw.get("defer") else "send"
    raise PlanError(f"post {method}")


def _xfer_items(chunks: int, xfers: Sequence, Q: int):
    """(queue, item) of an Xfer post in each queue's order: item ``it = c * X + x`` on queue ``it % Q``."""
    X = len(xfers)
    for it in range(X * chunks):
        x, c = it % X, it // X
        src, dst, nbytes, poll, stride, nocopy, *fences = xfers[x]
        off, size = piece(nbytes, chunks, c)
        if size == 0:  # absent: no packets
            continue
        copy = not nocopy
        yield (
            it % Q,
            _Item(
                [poll + c * stride] if poll else [],
                [f + 8 * c for f in fences],
                [(src + off, size)] if copy else [],
                [(dst + off, size)] if copy else [],
                f"xfer {x} piece {c}",
            ),
        )


def _block_start(c: int, blocks: int, chunks: int) -> int:
    return (c * blocks + chunks - 1) // chunks


def _piece_items(plan: Plan, method: str, kw: dict, Q: int):
    """(queue, item) of a push, notify or pull in each queue's order (``PushItems``, ``piece_of``)."""
    r, peers = plan.rank, plan.peers
    P, chunks = len(peers), kw["chunks"]
    blocks, order_rot = kw.get("blocks", 0), kw.get("order_rot")
    srcs = dsts = fences = polls = None
    if method == "push":
        chunk_bytes = kw["chunk_bytes"]
        srcs = kw.get("srcs") or [kw["src"] + j * kw["src_peer_stride"] for j in range(P)]
        dst_offs = kw.get("dst_offs")
        dsts = [bank(p, dst_offs[j] if dst_offs is not None else kw["dst_off"]) for j, p in enumerate(peers)]
        fences = [flag(p, kw["region"], r * MAX_CHUNKS + kw.get("flag_chunk", 0)) for p in peers]
        if kw.get("counter_add"):
            polls = [counter(r, chunks, kw.get("counter_slot", 0))] * P
    elif method == "notify":
        chunk_bytes = 0
        fences = [flag(p, kw["region"], r * MAX_CHUNKS) for p in peers]
        if kw.get("counter_add"):
            polls = [counter(r, chunks)] * P
    else:
        chunk_bytes, srcs, dsts = kw["chunk_bytes"], kw["srcs"], kw["dsts"]
        polls = [flag(r, kw["region"], p * MAX_CHUNKS) for p in peers]
    if order_rot:
        order = [(j, k // P * P + (order_rot[j] - k % P) % P, j) for j in range(P) for k in range(chunks)]
    else:
        order = [(it % Q, it // P, it % P) for it in range(P * chunks)]
    for q, c, j in order:
        off, size = c * chunk_bytes, chunk_bytes
        if blocks:
            b0 = _block_start(c, blocks, chunks)
            off, size = b0 * chunk_bytes, (_block_start(c + 1, blocks, chunks) - b0) * chunk_bytes
        yield (
            q,
            _Item(
                [polls[j] + 8 * c] if polls else [],
                [fences[j] + 8 * c] if fences else [],
                [(srcs[j] + off, size)] if srcs and size else [],
                [(dsts[j] + off, size)] if dsts and size else [],
                f"peer {peers[j]} piece {c}",
            ),
        )


def _expand(plan: Plan, method: str, kw: dict, num_queues: int, arch: str, poll_queues: int = 0):
    """(poster, queue, item) of a post."""
    if method == "xfers":
        if arch == "gfx950" and not kw.get("spread"):
            # ZeroPusher._xfers_gfx950: posters of their own, a queue per xfer
            P = len(plan.peers)
            if not P:
                return
            send, recv = kw["send"], kw["recv"]
            if send and len(send) != P + 2:
                raise PlanError(
                    f"gfx950: {len(send)} send xfers, not one per peer, the own and the signal ({P + 2})"
                )
            posts = [("xfer send", send, P + 2)]
            if poll_queues and all(x[5] for x in recv):
                posts.append(("xfer poll", recv, poll_queues))
            else:
                if recv and len(recv) != P:
                    raise PlanError(f"gfx950: {len(recv)} receive xfers, not one per peer ({P})")
                posts.append(("xfer recv", recv, P))
        else:
            posts = [("send", kw["send"], num_queues), ("recv", kw["recv"], num_queues)]
        for role, xs, Q in posts:
            for q, it in _xfer_items(kw["chunks"], xs, Q):
                yield role, q, it
        return
    if not plan.peers:
        return
    role = _role(method, kw, arch)
    Q = len(plan.peers) if role == "local" else num_queues
    for q, it in _piece_items(plan, method, kw, Q):
        yield role, q, it


# ---- the checks ----


def check(
    plans: Sequence[Plan], num_queues: int, arch: str, name: str = "plan", poll_queues: int = 0
) -> None:
    """Check one call's plans of every rank (``plans[r]`` rank r's); raises ``PlanError``. ``poll_queues``:
    ``ZeroPusher.xfer_poll_queues``."""
    descs: list = []
    succ: list = []
    producers: dict = {}
    consumers: dict = {}
    accesses: dict = {}

    def node(desc, polls, fences, reads, writes):
        n = len(descs)
        descs.append(desc)
        succ.append([])
        for s in polls:
            consumers.setdefault(s.key(), []).append(n)
        for s in fences:
            producers.setdefault(s.key(), []).append(n)
        for a, size in reads:
            accesses.setdefault(a.space(), []).append((a.off, a.off + size, n, False))
        for a, size in writes:
            accesses.setdefault(a.space(), []).append((a.off, a.off + size, n, True))
        return n

    for r, plan in enumerate(plans):
        last: dict = {}
        for i, (method, kw) in enumerate(plan.posts):
            for role, q, it in _expand(plan, method, kw, num_queues, arch, poll_queues):
                n = node(
                    f"rank {r} post {i} ({method}) {role} queue {q}: {it.desc}",
                    it.polls,
                    it.fences,
                    it.reads,
                    it.writes,
                )
                prev = last.get((role, q))
                if prev is not None:
                    succ[prev].append(n)
                last[(role, q)] = n
        for st in plan.steps:
            node(f"rank {r} {st.name}", st.waits, st.produces, st.reads, st.writes)

    def sym(key):
        return repr(Sym(key[0], key[1], key[2], key[3]))

    for key, cons in consumers.items():
        if key not in producers:
            raise PlanError(
                f"{name}: {descs[cons[0]]} waits for {sym(key)}, which nothing in the call raises"
            )
    for key, prods in producers.items():
        if len(prods) > 1:
            raise PlanError(f"{name}: {sym(key)} raised by both {descs[prods[0]]} and {descs[prods[1]]}")
        for c in consumers.get(key, ()):
            succ[prods[0]].append(c)

    N = len(descs)
    indeg = [0] * N
    for n in range(N):
        for s in succ[n]:
            indeg[s] += 1
    order = [n for n in range(N) if indeg[n] == 0]
    for n in order:
        for s in succ[n]:
            indeg[s] -= 1
            if indeg[s] == 0:
                order.append(s)
    if len(order) < N:
        left = {n for n in range(N) if indeg[n] > 0}
        n, seen = next(iter(left)), []
        while n not in seen:
            seen.append(n)
            n = next(s for s in succ[n] if s in left)
        cycle = seen[seen.index(n) :]
        raise PlanError(f"{name}: a wait cycle: " + " -> ".join(descs[m] for m in cycle[:8]))

    reach = [0] * N
    for n in reversed(order):
        m = 1 << n
        for s in succ[n]:
            m |= reach[s]
        reach[n] = m
    after = [0] * N  # what n's signals order behind it
    for key, prods in producers.items():
        for c in consumers.get(key, ()):
            after[prods[0]] |= reach[c]

    for space, acc in accesses.items():
        acc.sort()
        for i, (lo, hi, n, w) in enumerate(acc):
            for lo2, hi2, n2, w2 in acc[i + 1 :]:
                if lo2 >= hi:
                    break
                if n2 == n or not (w or w2) or (after[n] >> n2) & 1 or (after[n2] >> n) & 1:
                    continue
                what = Sym(space[0], space[1], space[2], max(lo, lo2))
                raise PlanError(
                    f"{name}: {descs[n]} ({'writes' if w else 'reads'}) and {descs[n2]} "
                    f"({'writes' if w2 else 'reads'}) {what!r} with no signal between them"
                )


# ---- the cache ----

_PLANS: dict = {}


def get_plan(pusher, describe: Callable[..., Plan], *args) -> Plan:
    """This rank's plan ``describe(rank, num_ranks, *args)`` on ``pusher``'s group: built for every rank and
    checked on the first call, then cached."""
    R = pusher.num_ranks
    poll_queues = getattr(pusher, "xfer_poll_queues", 0)
    key = (describe, args, R, pusher.rank, pusher.num_queues, poll_queues)
    plan = _PLANS.get(key)
    if plan is None:
        plans = [describe(r, R, *args) for r in range(R)]
        check(plans, pusher.num_queues, _arch(), describe.__name__.strip("_"), poll_queues)
        plan = _PLANS[key] = plans[pusher.rank]
    return plan
