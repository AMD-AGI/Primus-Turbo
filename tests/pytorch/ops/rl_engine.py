###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""A small serving engine around the RL attention, and the matching packed trainer, for tests.

Pieces:

* ``Corpus``: per-sequence q / k / v for every position, and optionally per-token visibility in
  sequence positions ("positions": causal written out; "mixed": causal with bidirectional groups and
  one restart after which earlier tokens are no longer visible).
* ``Scheduler``: engine ticks under a token budget. Each tick serves the running decodes first, then
  continues running prefills, then admits arrivals; a prefill chunk never ends inside a
  bidirectional group. The row order inside a tick is rotated or shuffled.
* ``KVPool``: a bf16 paged cache whose pages are handed out on demand from a shuffled free list as
  sequences grow; unused slots hold finite garbage; K and V pages either in two halves of one buffer
  or alternating page by page. ``high_offsets`` keeps every page below the 2**31-element mark out of
  circulation.
* ``GraphBank``: one HIP graph per padded batch size of any step function, captured once.
* ``Engine``: runs ticks eagerly (prefill or mixed ticks) or through the bank (decode-only ticks):
  q as a row-strided view of a fused QKV buffer, output into a NaN-filled view of a larger buffer
  with a guard band, block tables ``max_len`` keys wide with stale page ids after each sequence's
  pages, and, in a graph, padding sequences with no queries, length 0 and table rows of -1.
* ``pack_forward``: every sequence as one document of a packed training forward, in a shuffled
  order with a filler document.
* ``mismatch_report``: per-token bitwise comparison, counted by kind.
"""

import itertools
import random
from collections import deque
from dataclasses import dataclass, field
from typing import Callable, Dict, List, Optional

import torch

from primus_turbo.pytorch.ops.attention.rl_attention import (
    create_block_mask,
    rl_flash_attn_varlen_func,
    rl_paged_attention_func,
)

DEV = "cuda"
KIND_PREFILL, KIND_EAGER, KIND_GRAPH = "prefill", "eager decode", "graph decode"
# Padded decode batch sizes graphs exist for.
BATCH_BUCKETS = (1, 2, 3, 4, 6, 8, 12, 16, 20, 24, 32, 40, 48, 64, 80, 96, 128, 160, 192, 256, 320, 384, 512)
MAX_LEN = 1 << 17
GUARD_VALUE = 5.25  # exact in bf16
GUARD_BAND = 3


def bucket(n: int) -> int:
    return next(b for b in BATCH_BUCKETS if b >= n)


# ------------------------------------------------------------------------------------------- corpus


@dataclass(frozen=True)
class Req:
    sid: int
    prompt_len: int
    gen_len: int
    arrive: int = 0

    @property
    def length(self) -> int:
        return self.prompt_len + self.gen_len


def requests(prompt_lens, gen_lens, arrivals=None) -> List[Req]:
    return [Req(i, p, g, arrivals[i] if arrivals else 0) for i, (p, g) in enumerate(zip(prompt_lens, gen_lens))]


def _mixed_visibility(total: int, prompt: int, rng: random.Random):
    """Causal rows, bidirectional groups inside the prompt (each member sees its whole group), and one
    restart: from it on, the tokens before it are invisible."""
    lo = torch.zeros(total, dtype=torch.int32)
    hi = torch.arange(total, dtype=torch.int32)
    groups = []
    cursor = 1
    while True:
        start = cursor + rng.randint(8, 300)
        stop = start + rng.randint(4, 60)
        if stop > prompt:
            break
        hi[start:stop] = stop - 1
        groups.append((start, stop))
        cursor = stop
    if prompt >= 96:
        cut = rng.randint(prompt // 4, prompt // 2)
        if all(not (a < cut < b) for a, b in groups):
            lo[cut:] = cut
    return lo, hi, groups


class Corpus:
    """Fixed random q / k / v for each position of each request, and optional visibility."""

    def __init__(self, reqs: List[Req], heads, *, mask: Optional[str] = None, seed: int = 0, q_gain: float = 1.3):
        hq, hkv, d = heads
        self.reqs, self.heads, self.mask = reqs, heads, mask
        gen = torch.Generator(device=DEV).manual_seed(seed)
        rng = random.Random(seed + 101)
        self.q, self.k, self.v, self.lo, self.hi, self.groups = {}, {}, {}, {}, {}, {}
        for r in reqs:
            n = r.length
            self.q[r.sid] = (torch.randn(n, hq, d, device=DEV, generator=gen) * q_gain).bfloat16()
            self.k[r.sid] = torch.randn(n, hkv, d, device=DEV, generator=gen).bfloat16()
            self.v[r.sid] = torch.randn(n, hkv, d, device=DEV, generator=gen).bfloat16()
            self.groups[r.sid] = []
            if mask == "positions":
                lo, hi = torch.zeros(n, dtype=torch.int32), torch.arange(n, dtype=torch.int32)
            elif mask == "mixed":
                lo, hi, self.groups[r.sid] = _mixed_visibility(n, r.prompt_len, rng)
            elif mask is None:
                continue
            else:
                raise ValueError(f"unknown mask kind {mask!r}")
            self.lo[r.sid], self.hi[r.sid] = lo.to(DEV), hi.to(DEV)


def sink_logits(hq: int, seed: int) -> torch.Tensor:
    return torch.randn(hq, device=DEV, generator=torch.Generator(device=DEV).manual_seed(seed * 7 + 3)) * 1.8


# ------------------------------------------------------------------------------------------- scheduling


@dataclass
class Tick:
    rows: list  # (sid, first position, end position), in batch order
    decode_only: bool

    @property
    def tokens(self) -> int:
        return sum(stop - start for _, start, stop in self.rows)


class Scheduler:
    """Engine ticks under a token budget: running decodes first, then running prefills, then
    arrivals. ``order``: "rotate" turns the row order by the tick index; "shuffle" shuffles it."""

    def __init__(self, corpus: Corpus, budget: int, rng: random.Random, *, order="rotate", max_active=512):
        self.corpus, self.budget, self.rng, self.order, self.max_active = corpus, budget, rng, order, max_active

    def _cut(self, sid, start, stop):
        for a, b in self.corpus.groups[sid]:
            if a < stop < b:
                return b if a <= start else a
        return stop

    def ticks(self) -> List[Tick]:
        reqs = {r.sid: r for r in self.corpus.reqs}
        waiting = deque(sorted(self.corpus.reqs, key=lambda r: (r.arrive, r.sid)))
        active, progress, out, clock = [], {}, [], -1
        while waiting or active:
            clock += 1
            room, rows = self.budget, []

            def emit(sid, stop):
                nonlocal room
                rows.append((sid, progress[sid], stop))
                room -= stop - progress[sid]

            in_decode = [s for s in active if progress[s] >= reqs[s].prompt_len]
            in_prefill = [s for s in active if progress[s] < reqs[s].prompt_len]
            for sid in in_decode[: max(room, 0)]:
                emit(sid, progress[sid] + 1)
            for sid in in_prefill:
                if room > 0:
                    emit(sid, self._cut(sid, progress[sid], progress[sid] + min(room, reqs[sid].prompt_len - progress[sid])))
            while waiting and waiting[0].arrive <= clock and room > 0 and len(active) < self.max_active:
                fresh = waiting.popleft().sid
                active.append(fresh)
                progress[fresh] = 0
                emit(fresh, self._cut(fresh, 0, min(room, reqs[fresh].prompt_len)))
            if not rows:
                continue
            finished = set()
            for sid, _, stop in rows:
                progress[sid] = stop
                if stop >= reqs[sid].length:
                    finished.add(sid)
            active = [s for s in active if s not in finished]
            if self.order == "shuffle":
                self.rng.shuffle(rows)
            else:
                turn = (clock + 1) % len(rows)
                rows = rows[turn:] + rows[:turn]
            out.append(Tick(rows, all(start >= reqs[sid].prompt_len for sid, start, _ in rows)))
        return out


# ------------------------------------------------------------------------------------------- paged KV


class KVPool:
    """Paged bf16 K / V with pages handed out on demand from a shuffled free list."""

    def __init__(self, num_pages, page, hkv, d, *, interleaved=False, high_offsets=False, seed=0):
        self.page = page
        pair_axis = 1 if interleaved else 0
        dims = [num_pages, page, hkv, d]
        dims.insert(pair_axis, 2)
        store = torch.empty(dims, device=DEV, dtype=torch.bfloat16)
        for piece in store.view(-1).split(1 << 27):
            piece.uniform_(-12.0, 12.0)
        self.k, self.v = store.unbind(pair_axis)
        order = list(range(num_pages))
        rng = random.Random(seed + 9)
        rng.shuffle(order)
        if high_offsets:
            first_high = -(-(1 << 31) // self.k.stride(0))
            order = [p for p in order if p >= first_high]
        self.free = deque(order)
        self.dummy_page = self.free.pop()
        self.num_pages = num_pages
        self.owned: Dict[int, List[int]] = {}
        self._stale = torch.Generator().manual_seed(seed + 77)

    @staticmethod
    def pages_needed(reqs, page, *, high_offsets=False, page_elems=None, interleaved=False):
        need = sum(-(-r.length // page) for r in reqs)
        pages = need * 5 // 4 + 6
        if high_offsets:
            pages += -(-(1 << 31) // (page_elems * (2 if interleaved else 1)))
        return pages

    def slots(self, sid, start, stop):
        """(page ids, offsets in page) of positions [start, stop), allocating pages as needed."""
        owned = self.owned.setdefault(sid, [])
        while len(owned) * self.page < stop:
            owned.append(self.free.popleft())
        pos = torch.arange(start, stop)
        return torch.tensor(owned, dtype=torch.int64)[pos // self.page], pos % self.page

    def put(self, sid, start, k, v):
        if k.shape[0] == 0:
            return
        pages, offs = self.slots(sid, start, start + k.shape[0])
        pages, offs = pages.to(DEV), offs.to(DEV)
        self.k[pages, offs] = k
        self.v[pages, offs] = v

    def table(self, sids, width) -> torch.Tensor:
        rows = torch.randint(0, self.num_pages, (len(sids), width), generator=self._stale, dtype=torch.int32)
        for r, sid in enumerate(sids):
            owned = self.owned.get(sid, [])
            rows[r, : len(owned)] = torch.tensor(owned, dtype=torch.int32)
        return rows


# ------------------------------------------------------------------------------------------- graphs


class GraphBank:
    """Graphs of ``body(static)`` captured once per padded batch size, ``make_static(size)`` giving
    the static buffers; ``run(n, fill)`` fills the bucket's buffers and replays it."""

    def __init__(self, make_static: Callable, body: Callable, max_batch: int, *, inference=True):
        self.inference, self.entries, self.used = inference, {}, set()
        for size in BATCH_BUCKETS[: BATCH_BUCKETS.index(bucket(max_batch)) + 1]:
            static = make_static(size)
            with torch.inference_mode(inference):
                stream = torch.cuda.Stream()
                stream.wait_stream(torch.cuda.current_stream())
                with torch.cuda.stream(stream):
                    body(static)
                torch.cuda.current_stream().wait_stream(stream)
                torch.cuda.synchronize()
                graph = torch.cuda.CUDAGraph()
                with torch.cuda.graph(graph):
                    result = body(static)
            self.entries[size] = (graph, static, result)

    def run(self, n: int, fill: Callable):
        size = bucket(n)
        graph, static, result = self.entries[size]
        with torch.inference_mode(self.inference):
            fill(static, size)
            graph.replay()
        self.used.add(size)
        return static, result


# ------------------------------------------------------------------------------------------- engine


@dataclass
class AttnSetup:
    scale: float
    window_left: int = -1
    sinks: Optional[torch.Tensor] = None
    options: Optional[dict] = None
    fused_q: bool = True
    inference: bool = True
    max_len: int = MAX_LEN
    # Deliberate bugs for negative controls: options merged into decode-only calls, and
    # "stale_key_starts" (sequence positions converted with the key starts of the first call).
    decode_options: Optional[dict] = None
    bug: Optional[str] = None
    _first_starts: Optional[torch.Tensor] = field(default=None, repr=False)


@dataclass
class _GraphInputs:
    out: torch.Tensor
    q: torch.Tensor
    ints: torch.Tensor
    cu: torch.Tensor
    table: torch.Tensor


def _pad_rows(x: torch.Tensor, size: int) -> torch.Tensor:
    """``x`` with zero rows appended up to ``size`` rows."""
    return torch.cat([x, x.new_zeros(size - x.shape[0], *x.shape[1:])]) if x.shape[0] < size else x


def _as_fused_rows(x: torch.Tensor, kv_heads: int) -> torch.Tensor:
    rows, hq, d = x.shape
    buf = torch.empty(rows, hq + 2 * kv_heads, d, device=x.device, dtype=x.dtype).normal_(0.0, 2.0)
    buf[:, :hq].copy_(x)
    return buf[:, :hq]


def paged_attention(setup: AttnSetup, pool: KVPool, q, cu, lens, table, max_q, max_k, lo, hi, out):
    """One rollout attention call as the engine makes it."""
    mask = None
    if lo is not None:
        if setup.bug == "stale_key_starts":
            if setup._first_starts is None:
                setup._first_starts = torch.cumsum(torch.cat([lens.new_zeros(1), lens]), 0).int()
            starts = setup._first_starts
            if starts.numel() < lens.numel() + 1:
                starts = torch.cat([starts, starts[-1:].repeat(lens.numel() + 1 - starts.numel())])
            mask = create_block_mask(lo, hi, cu_seqlens_q=cu, cu_seqlens_k=starts[: lens.numel() + 1])
        else:
            mask = create_block_mask(lo, hi, cu_seqlens_q=cu, seq_lens=lens)
    options = dict(setup.options or {})
    if setup.decode_options and max_q == 1:
        options.update(setup.decode_options)
    rl_paged_attention_func(
        q, pool.k, pool.v, cu, lens, table, max_q, max_k, setup.scale, window_left=setup.window_left,
        block_mask=mask, sinks=setup.sinks, kernel_options=options, out=out,
    )  # fmt: skip


class Engine:
    """Runs attention-only ticks over a corpus: KV writes, metadata, eager or graph calls."""

    def __init__(self, corpus: Corpus, pool: KVPool, setup: AttnSetup, *, graphs=True, padding_vis="zeros"):
        self.corpus, self.pool, self.setup, self.graphs = corpus, pool, setup, graphs
        self.width = setup.max_len // pool.page
        self.padding_vis = padding_vis  # "zeros", or "random" (arbitrary values a kernel must ignore)
        self.bank = None

    # metadata --------------------------------------------------------------------------------
    def gather(self, rows, positions_end=None):
        """q, lens, table, lo, hi of rows [(sid, start, stop)] (host-side lens and table)."""
        c = self.corpus
        q = torch.cat([c.q[s][a:b] for s, a, b in rows])
        lens = torch.tensor([b for _, _, b in rows], dtype=torch.int32)
        table = self.pool.table([s for s, _, _ in rows], self.width)
        lo = hi = None
        if c.mask:
            lo = torch.cat([c.lo[s][a:b] for s, a, b in rows])
            hi = torch.cat([c.hi[s][a:b] for s, a, b in rows])
        return q, lens, table, lo, hi

    def eager(self, q, lens, table, lo, hi, q_lens):
        hkv = self.corpus.heads[1]
        n = q.shape[0]
        sink = torch.full((n + GUARD_BAND, *q.shape[1:]), GUARD_VALUE, device=DEV, dtype=torch.bfloat16)
        sink[:n] = float("nan")
        cu = torch.tensor([0, *itertools.accumulate(q_lens)], dtype=torch.int32, device=DEV)
        with torch.inference_mode(self.setup.inference):
            paged_attention(self.setup, self.pool, _as_fused_rows(q, hkv) if self.setup.fused_q else q, cu,
                            lens.to(DEV), table.to(DEV), max(q_lens), int(lens.max()), lo, hi, sink[:n])  # fmt: skip
        assert bool((sink[n:] == GUARD_VALUE).all()), "the call wrote past its out view"
        return sink[:n].clone()

    def _make_static(self, size):
        hq, hkv, d = self.corpus.heads
        rows = torch.zeros(size, hq, d, device=DEV, dtype=torch.bfloat16)
        ints = torch.zeros(4, size, device=DEV, dtype=torch.int32)  # lens, lo, hi, row index
        ints[0] = 1
        ints[3] = torch.arange(size, device=DEV, dtype=torch.int32)
        return _GraphInputs(
            out=torch.full((size + GUARD_BAND, hq, d), GUARD_VALUE, device=DEV, dtype=torch.bfloat16),
            q=_as_fused_rows(rows, hkv), ints=ints,
            cu=torch.cat([ints[3], ints.new_full((1,), size)]),
            table=ints.new_full((size, self.width), self.pool.dummy_page),
        )  # fmt: skip

    def _graph_body(self, gi):
        size = gi.ints.shape[1]
        masked = self.corpus.mask is not None
        paged_attention(self.setup, self.pool, gi.q, gi.cu, gi.ints[0], gi.table, 1, self.setup.max_len,
                        gi.ints[1] if masked else None, gi.ints[2] if masked else None, gi.out[:size])  # fmt: skip
        return gi.out

    def prepare_graphs(self, max_batch):
        self.bank = GraphBank(self._make_static, self._graph_body, max_batch, inference=self.setup.inference)

    def replay(self, q, lens, table, lo, hi):
        b = q.shape[0]

        def fill(gi, size):
            real = gi.ints[3] < b  # rows of real sequences; the rest pad the batch
            gi.q.copy_(torch.where(real[:, None, None], _pad_rows(q, size), torch.empty_like(gi.q).uniform_(-40, 40)))
            gi.cu.copy_(torch.clamp(torch.arange(size + 1, device=DEV, dtype=torch.int32), max=b))
            gi.ints[0].copy_(torch.where(real, _pad_rows(lens.to(DEV), size), 0))
            gi.table.copy_(torch.where(real[:, None], _pad_rows(table.to(DEV), size), -1))
            if lo is not None:
                pad_lo = pad_hi = 0
                if self.padding_vis == "random":
                    pad_lo, pad_hi = (torch.randint(0, 1 << 28, (size,), device=DEV, dtype=torch.int32) for _ in range(2))
                gi.ints[1].copy_(torch.where(real, _pad_rows(lo, size), pad_lo))
                gi.ints[2].copy_(torch.where(real, _pad_rows(hi, size), pad_hi))
            gi.out[:size] = float("nan")

        gi, out = self.bank.run(b, fill)
        size = gi.ints.shape[1]
        assert bool((out[size:] == GUARD_VALUE).all()), f"the size-{size} graph wrote past its out view"
        return out[:b].clone()

    # ticks -------------------------------------------------------------------------------------
    def run(self, ticks: List[Tick]):
        """Every tick in order; returns ({sid: [length, Hq, D]}, {sid: [kind per position]})."""
        c = self.corpus
        outs = {r.sid: torch.full_like(c.q[r.sid], float("nan")) for r in c.reqs}
        kinds = {r.sid: [None] * r.length for r in c.reqs}
        if self.graphs and any(t.decode_only for t in ticks):
            self.prepare_graphs(max(len(t.rows) for t in ticks if t.decode_only))
        for tick in ticks:
            with torch.inference_mode(self.setup.inference):
                for sid, a, b in tick.rows:
                    self.pool.put(sid, a, c.k[sid][a:b], c.v[sid][a:b])
            q, lens, table, lo, hi = self.gather(tick.rows)
            if self.bank is not None and tick.decode_only:
                res, kind = self.replay(q, lens, table, lo, hi), KIND_GRAPH
            else:
                res, kind = self.eager(q, lens, table, lo, hi, [b - a for _, a, b in tick.rows]), None
            at = 0
            for sid, a, b in tick.rows:
                outs[sid][a:b] = res[at : at + b - a]
                prompt = next(r.prompt_len for r in c.reqs if r.sid == sid)
                for p in range(a, b):
                    kinds[sid][p] = kind or (KIND_PREFILL if p < prompt else KIND_EAGER)
                at += b - a
        return outs, kinds


# ------------------------------------------------------------------------------------------- training


def pack_forward(corpus: Corpus, *, scale, window_left=-1, sinks=None, options=None, seed=0, fold_window=True,
                 with_mask=True, fused=True, loose_max=False, filler_len=197):  # fmt: skip
    """One packed varlen forward over all sequences (random order, plus a filler document). With
    ``with_mask`` the visibility goes in per token in global key indices (causal for sequences
    without one), the window folded in (``fold_window``) or passed as window_left. Returns
    {sid: output}."""
    hq, hkv, d = corpus.heads
    rng = random.Random(seed + 23)
    members = [r.sid for r in corpus.reqs]
    rng.shuffle(members)
    members.insert(rng.randrange(len(members) + 1), None)
    sizes = [filler_len if m is None else corpus.q[m].shape[0] for m in members]
    starts = [0, *itertools.accumulate(sizes)]
    total = starts[-1]
    qkv = torch.empty(total, hq + 2 * hkv, d, device=DEV, dtype=torch.bfloat16)
    lo = torch.empty(total, dtype=torch.int32, device=DEV)
    hi = torch.empty(total, dtype=torch.int32, device=DEV)
    filler = torch.Generator(device=DEV).manual_seed(seed + 31)
    for m, a, b in zip(members, starts[:-1], starts[1:]):
        if m is None:
            qkv[a:b].copy_(torch.randn(b - a, hq + 2 * hkv, d, device=DEV, generator=filler))
        else:
            qkv[a:b, :hq], qkv[a:b, hq : hq + hkv], qkv[a:b, hq + hkv :] = corpus.q[m], corpus.k[m], corpus.v[m]
        if m is not None and m in corpus.lo:
            lo[a:b], hi[a:b] = corpus.lo[m] + a, corpus.hi[m] + a
        else:
            lo[a:b] = a
            hi[a:b] = torch.arange(a, b, device=DEV, dtype=torch.int32)
    q, k, v = qkv.split([hq, hkv, hkv], dim=1)
    if not fused:
        q, k, v = q.contiguous(), k.contiguous(), v.contiguous()
    mask, window = None, window_left
    if with_mask:
        mask = create_block_mask(lo, hi, window_left=window_left if fold_window else -1)
        window = -1 if fold_window else window_left
    cu = torch.tensor(starts, dtype=torch.int32, device=DEV)
    bound = max(sizes) * (3 if loose_max else 1)
    out = rl_flash_attn_varlen_func(q, k, v, cu, cu, bound, bound, scale, window, block_mask=mask, sinks=sinks,
                                    kernel_options=options)  # fmt: skip
    return {m: out[a:b] for m, a, b in zip(members, starts[:-1], starts[1:]) if m is not None}


def mismatch_report(rollout: dict, kinds: dict, training: dict) -> str:
    """'' if every token's rollout output equals its training output bitwise, else counts per kind."""
    seen, wrong, where = {}, {}, []
    for sid, got in rollout.items():
        bad = (got.view(torch.int16) != training[sid].view(torch.int16)).flatten(1).any(1).tolist()
        for pos, (kind, b) in enumerate(zip(kinds[sid], bad)):
            seen[kind] = seen.get(kind, 0) + 1
            if b:
                wrong[kind] = wrong.get(kind, 0) + 1
                if len(where) < 6:
                    where.append(f"seq {sid} pos {pos} ({kind})")
    if not wrong:
        return ""
    return "rollout != training: " + ", ".join(f"{k} {wrong.get(k, 0)}/{n}" for k, n in sorted(seen.items())) + \
        "; e.g. " + ", ".join(where)  # fmt: skip


# ------------------------------------------------------------------------------------------- probe


def padding_probe(backend, heads, page, with_sinks, ticks=20, seed=5):
    """Decode graphs whose padding rows carry arbitrary visibility: real rows must equal eager calls
    (run in a subprocess: an out-of-bounds read can fault). Returns the number of differing rows."""
    reqs = requests([3, 75, 1010, 1040, 2900, 8100, 16500, 444, 1], [ticks] * 9)
    corpus = Corpus(reqs, heads, mask="positions", seed=seed)
    pool = KVPool(KVPool.pages_needed(reqs, page), page, heads[1], heads[2], seed=seed)
    setup = AttnSetup(heads[2] ** -0.5, sinks=sink_logits(heads[0], seed) if with_sinks else None,
                      options={"BACKEND": backend})  # fmt: skip
    engine = Engine(corpus, pool, setup, padding_vis="random")
    with torch.inference_mode():
        for r in reqs:
            pool.put(r.sid, 0, corpus.k[r.sid][: r.prompt_len - 1], corpus.v[r.sid][: r.prompt_len - 1])
    engine.prepare_graphs(len(reqs))
    length = {r.sid: r.prompt_len - 1 for r in reqs}
    differ = 0
    for t in range(ticks):
        members = [r.sid for r in reqs if (r.sid * 5 + t * 3) % 7 != 0]
        rows = [(s, length[s], length[s] + 1) for s in members]
        with torch.inference_mode():
            for s, a, b in rows:
                pool.put(s, a, corpus.k[s][a:b], corpus.v[s][a:b])
                length[s] = b
        q, lens, table, lo, hi = engine.gather(rows)
        graph = engine.replay(q, lens, table, lo, hi)
        eager = engine.eager(q, lens, table, lo, hi, [1] * len(rows))
        differ += int((graph.view(torch.int16) != eager.view(torch.int16)).flatten(1).any(1).sum())
    torch.cuda.synchronize()
    return differ
