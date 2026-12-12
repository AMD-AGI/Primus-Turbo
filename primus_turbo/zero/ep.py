###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""ZeroEP: MoE expert-parallel dispatch over user-mode SDMA queues (gfx1250).

Zero: no CU moves a row between ranks, the SDMA copy engines do. The CUs still route the tokens, write the
SDMA packets, wait for the arrivals and sum the combine partials (the name is unrelated to DeepSpeed's
ZeRO).

The GPU writes one SDMA copy per (token, expert) row from the token buffer straight into the receiving
rank's expert-contiguous region, so what arrives is already the grouped-GEMM operand: no permute and no
host sync for the row counts. A token routed to several experts of one rank is sent once per expert;
with ``combine=True`` (rows a multiple of 16 bytes) it goes to each other rank once and that rank's
wait copies it into the token's other rows there. The copy engines move the rows between ranks; the
rows a rank sends to itself (16-byte aligned) and those receiver-side copies run on the CUs.

The rows land in a process-wide pool of receive slots (``ZeroEPPool``), shared by every layer on the
same expert-parallel group: each dispatch takes a payload slot of ``capacity`` rows (its grouped-GEMM
operand) and a routing slot (its counts and combine metadata), and holds them until ``release``. Any
number of dispatches can be in flight, so several layers and micro-batches (pipeline parallelism)
share the pool, which grows by four slots at a time when it runs out. Every call is asynchronous on
the current stream::

    pool = ZeroEPPool.get(group, num_experts=256, num_topk=8, hidden=7168, max_tokens=4096)
    h = pool.dispatch(x, topk_idx, probs)   # takes a slot, starts moving
    recv = pool.wait(h)                     # rows and group_lens/offs ready on the stream
    y = expert_mlp(recv.x, recv.group_lens, recv.group_offs)
    out = pool.combine(y, h)                # out[t] = sum_k probs[t, k] * y[row of (t, k)]
    pool.release(h)                         # after every reader of recv.x

Combine: each rank first sums the outputs of its own experts per source token (CUs), the SDMA engines
move those partial rows back in large blocks, and the source adds the partials of the ranks the token
went to.

Backward reuses the routing of a dispatch h that is not released: ``replay(grad_out, h)`` sends the rows
of a [T, hidden] tensor into a fresh payload slot exactly where h sent the same (token, k), and
``combine(grad_y, g, weighted=False, grad_permuted_probs=gp)`` sums them back per token and also
returns gp of each (token, k) to its source. ``zero_ep_dispatch`` / ``zero_ep_combine`` wrap this in
autograd and release the slots at the end of the dispatch's backward; ``zero_ep_dispatch_post`` /
``zero_ep_dispatch_wait`` and ``zero_ep_combine_post`` / ``zero_ep_combine_final`` split them so that
work issued in between (e.g. a shared expert) runs on the CUs while the copy engines move the rows.

Buffered (``buffered=True``, as DeepEP holds its buffer): the payload slots only stage the rows. The
wait of a dispatch or replay puts its rows into a tensor of the torch allocator, of exactly the rows
received (one host sync for a dispatch, up to the end of its dispatch kernel, where the counts are in):
its CUs copy each row from another rank out of the slot as it lands into all of the token's entries
here, and this rank's rows to itself straight from the source. The payload slot goes back right after,
so the pool keeps two payload slots however many dispatches are in flight; only the routing slots wait
for the backward.

Capacity. A payload slot holds ``capacity`` rows, by default 1.5x the mean rows per rank
(``max_tokens * num_topk``). A dispatch that would deliver more to some rank is dropped on every rank
of the group alike: nothing is sent, the received row counts are zero, combine returns zeros and the
pool's overflow flag is set. A training loop checks once per iteration with
``zero_ep_overflow_check()`` (one all-reduce), skips the optimizer step if it is set and calls
``zero_ep_grow_capacity()``.
"""

import heapq
import math
import os
import warnings
import weakref
from dataclasses import dataclass
from typing import Optional

import torch
import torch.distributed as dist

from primus_turbo.pytorch.core.symm_mem import SymmetricMemory

__all__ = [
    "ZeroEPHandle",
    "ZeroEPPool",
    "ZeroEPRecv",
    "ZeroEPTransfer",
    "zero_ep_available",
    "zero_ep_combine",
    "zero_ep_combine_final",
    "zero_ep_combine_post",
    "zero_ep_dispatch",
    "zero_ep_dispatch_post",
    "zero_ep_dispatch_wait",
    "zero_ep_grow_capacity",
    "zero_ep_overflow_check",
]

# Slots added per growth step (one symmetric allocation each).
_CHUNK = 4


def _module():
    try:
        import primus_turbo.zero._C.ep as module
    except ImportError:
        return None
    return module


def zero_ep_available() -> bool:
    """Whether primus_turbo.zero._C is built (gfx1250 builds, or zero/build.sh)."""
    return _module() is not None


@dataclass
class ZeroEPRecv:
    epoch: int
    # [capacity, hidden]: rows group_offs[x] .. group_offs[x + 1] belong to local expert x; rows past
    # group_offs[-1] are stale. Valid until the transfer is released.
    x: torch.Tensor
    group_lens: torch.Tensor  # int64 [num_local_experts], on the device
    group_offs: torch.Tensor  # int64 [num_local_experts + 1], on the device


class _Routing:
    """A dispatch's routing slot, shared with its replays; released with the last of them."""

    __slots__ = ("slot", "gen", "epoch", "tokens", "refs", "waited", "rows")

    def __init__(self, slot: int, gen: int, epoch: int, tokens: int):
        self.slot, self.gen, self.epoch, self.tokens = slot, gen, epoch, tokens
        self.refs = 1
        self.waited = False
        self.rows = 0  # rows the dispatch delivered to this rank, known after its wait in a buffered pool


class ZeroEPTransfer:
    """One dispatch or replay through a ``ZeroEPPool``: its epoch, its payload slot and the routing it
    follows (its own for a dispatch, the dispatch's for a replay)."""

    __slots__ = (
        "pool",
        "epoch",
        "routing",
        "slot",
        "gen",
        "is_replay",
        "src",
        "recv",
        "released",
        "payload_released",
        "__weakref__",
    )

    def __init__(self, pool, epoch: int, routing: _Routing, slot: int, gen: int, is_replay: bool, src):
        self.pool, self.epoch, self.routing = pool, epoch, routing
        self.slot, self.gen, self.is_replay = slot, gen, is_replay
        # The copy engines read the rows until the wait: keep them out of the allocator until then.
        self.src: Optional[torch.Tensor] = src
        self.recv: Optional[ZeroEPRecv] = None
        self.released = False
        self.payload_released = False

    @property
    def num_tokens(self) -> int:
        return self.routing.tokens


# Pools from ZeroEPPool.get, by configuration; every pool of the process, in creation order (the same
# on every rank of a group, which the collective growth relies on).
_SHARED: dict = {}
_ALL: list = []


def _pools() -> list:
    alive = [p for p in (r() for r in _ALL) if p is not None and p._impl is not None]
    _ALL[:] = [weakref.ref(p) for p in alive]
    return alive


class ZeroEPPool:
    @staticmethod
    def worst_case_rows(world: int, num_experts: int, num_topk: int, max_tokens: int) -> int:
        """Most rows one dispatch can deliver to a rank: every token of every rank to its experts there."""
        return world * max_tokens * min(num_topk, num_experts // world)

    @staticmethod
    def default_capacity(
        world: int, num_experts: int, num_topk: int, max_tokens: int, capacity_factor: float = 1.5
    ) -> int:
        """capacity_factor x the mean rows per rank (max_tokens * num_topk), at most the worst case."""
        worst = ZeroEPPool.worst_case_rows(world, num_experts, num_topk, max_tokens)
        return max(1, min(worst, math.ceil(capacity_factor * max_tokens * num_topk)))

    @classmethod
    def get(
        cls,
        group: dist.ProcessGroup,
        num_experts: int,
        num_topk: int,
        hidden: int,
        max_tokens: int,
        dtype: torch.dtype = torch.bfloat16,
        capacity_factor: float = 1.5,
        recv_rows: Optional[int] = None,
        num_queues: int = 16,
        combine: bool = True,
        buffered: bool = False,
    ) -> "ZeroEPPool":
        """The process's pool for this group and shape, created on first use (collective).

        Every layer of the same shape on the group gets the same pool. ``recv_rows`` sets the capacity
        (rows per payload slot) directly, else ``capacity_factor`` (see ``default_capacity``); a request
        for more than the existing pool's capacity grows it while it is idle."""
        world = group.size()
        capacity = (
            recv_rows
            if recv_rows is not None
            else cls.default_capacity(world, num_experts, num_topk, max_tokens, capacity_factor)
        )
        key = (
            group.group_name,
            torch.cuda.current_device(),
            num_experts,
            num_topk,
            hidden,
            max_tokens,
            dtype,
            num_queues,
            combine,
            buffered,
        )
        pool = _SHARED.get(key)
        if pool is None or pool._impl is None:
            pool = cls(
                group,
                num_experts,
                num_topk,
                hidden,
                max_tokens,
                dtype,
                capacity,
                num_queues,
                combine,
                buffered,
            )
            _SHARED[key] = pool
        elif pool.capacity < capacity and pool.idle():
            pool.resize_capacity(capacity)
        return pool

    def __init__(
        self,
        group: dist.ProcessGroup,
        num_experts: int,
        num_topk: int,
        hidden: int,
        max_tokens: int,
        dtype: torch.dtype = torch.bfloat16,
        capacity: Optional[int] = None,
        num_queues: int = 16,
        combine: bool = True,
        buffered: bool = False,
    ):
        """
        Args:
            group: the expert-parallel group (one process per GPU, one host).
            num_experts: global expert count; rank r owns experts [r * E / R, (r + 1) * E / R).
            max_tokens: upper bound of the tokens of one dispatch on any rank.
            capacity: rows of a payload slot, the most one dispatch may deliver to a rank (default:
                ``default_capacity``, at most the worst case).
            num_queues: SDMA queues of this rank; rows of every expert are split across them.
                Queue i runs on SDMA engine i % 16. Queues sharing an engine add no throughput (the
                engine serves them by priority), so more than 16 queues is slower.
            combine: also allocate for ``combine`` (bf16 only): every rank's combine receive buffer
                (2 * world * max_tokens rows plus fp32 prob gradients, uncached) and a partial buffer
                of the same size.
            buffered: the waits copy the rows out of the payload slots and free them (see the module
                docstring); ``wait`` then returns the rows in a tensor of their own.

        Use ``ZeroEPPool.get`` to share one pool between layers. The pools of a process share its SDMA
        queues: drive all of them from one stream. ROCr's own SDMA copies (e.g. non-blocking
        host-to-device copies) run on the same engines, and one waiting on its stream polls its engine,
        slowing the queue there for as long (5x the dispatch time in a DeepSeek-V3 proxy training run):
        set HSA_ENABLE_SDMA=0 so ROCr copies with kernels instead.
        """
        if os.environ.get("HSA_ENABLE_SDMA") != "0":
            warnings.warn(
                "ZeroEP: HSA_ENABLE_SDMA is not 0, so ROCr's copies share the SDMA engines and can stall "
                "the dispatch; see ZeroEPPool",
                stacklevel=2,
            )
        module = _module()
        if module is None:
            raise RuntimeError("primus_turbo was built without ZeroEP (gfx1250 only)")
        world, rank = group.size(), group.rank()
        if num_experts % world:
            raise ValueError(f"num_experts {num_experts} is not a multiple of the group size {world}")
        if combine and dtype != torch.bfloat16:
            raise ValueError("combine supports bfloat16 only")
        self.group = group
        self.rank, self.world = rank, world
        self.num_experts, self.num_local_experts = num_experts, num_experts // world
        self.num_topk, self.hidden, self.dtype = num_topk, hidden, dtype
        self.max_tokens = max_tokens
        self.row_bytes = hidden * torch.empty((), dtype=dtype).element_size()
        self.worst_rows = self.worst_case_rows(world, num_experts, num_topk, max_tokens)
        if capacity is None:
            capacity = self.default_capacity(world, num_experts, num_topk, max_tokens)
        if capacity < 1:
            raise ValueError(f"capacity {capacity} < 1")
        self.capacity = min(capacity, self.worst_rows)
        self._combine = combine
        self.buffered = buffered
        # the waits free a buffered pool's payload slots, so two cover the next dispatch while a peer
        # still copies out of the previous one
        self._payload_chunk = 2 if buffered else _CHUNK
        dev = torch.cuda.current_device()
        self._csymm, self._part, crecv_ptrs, cctrl_ptrs, part_ptr = None, None, [], [], 0
        self._combine_bytes = 0
        if combine:
            self._combine_bytes = 2 * world * max_tokens * (self.row_bytes + num_topk * 4)
            self._csymm = SymmetricMemory(
                group,
                self._combine_bytes,
                signal_pad_size=module.Engine.combine_ctrl_bytes(),
                uncached_signal_pad=True,
                uncached_buffer=True,
            )
            self._part = torch.empty(self._combine_bytes, dtype=torch.uint8, device=dev)
            crecv_ptrs, cctrl_ptrs = self._csymm.buffer_ptrs, self._csymm.signal_pad_ptrs
            part_ptr = self._part.data_ptr()
        self._impl = module.Engine(
            rank,
            world,
            num_experts,
            num_topk,
            max_tokens,
            num_queues,
            self.row_bytes,
            self.capacity,
            crecv_ptrs,
            cctrl_ptrs,
            part_ptr,
            buffered,
        )
        self._routing_bytes = module.Engine.routing_slot_bytes(
            world, num_experts, max_tokens, num_topk, combine
        )
        self._signal_bytes = module.Engine.payload_signal_bytes()
        self._rchunks, self._rfree, self._rgen = [], [], []
        self._pchunks, self._pfree, self._pgen, self._views = [], [], [], []
        self._epoch = 0  # last dispatch or replay
        self._seq = 0  # last combine
        self._posted = None  # (transfer, seq, with prob gradients) between combine_post and combine_final
        self._live = 0  # transfers not released
        _ALL.append(weakref.ref(self))
        group.barrier()

    # Slots. Every rank takes and frees the same slots in the same order (lowest free index first), so
    # they agree on the slot of every transfer without talking; growth is collective at the same point.

    def _zeroed(self) -> None:
        # A new heap is zeroed on the null stream, possibly behind this rank's in-flight work, and a
        # peer writes into a fresh slot without waiting: every rank finishes zeroing first.
        torch.cuda.synchronize()
        self.group.barrier()

    def _grow_routing(self) -> None:
        symm = SymmetricMemory(
            self.group, _CHUNK * self._routing_bytes, signal_pad_size=0, uncached_buffer=True
        )
        self._zeroed()
        first = len(self._rgen)
        self._impl.add_routing_slots(_CHUNK, symm.buffer_ptrs)
        self._rchunks.append(symm)
        self._rgen += [0] * _CHUNK
        for s in range(first, first + _CHUNK):
            heapq.heappush(self._rfree, s)

    def _grow_payload(self) -> None:
        symm = SymmetricMemory(
            self.group,
            self._payload_chunk * self.capacity * self.row_bytes,
            signal_pad_size=self._payload_chunk * self._signal_bytes,
            uncached_signal_pad=True,
        )
        self._zeroed()
        first = len(self._pgen)
        self._impl.add_payload_slots(self._payload_chunk, symm.buffer_ptrs, symm.signal_pad_ptrs)
        self._pchunks.append(symm)
        rows = symm.get_buffer(self.rank, (self._payload_chunk, self.capacity, self.hidden), self.dtype)
        self._views += [rows[j] for j in range(self._payload_chunk)]
        self._pgen += [0] * self._payload_chunk
        for s in range(first, first + self._payload_chunk):
            heapq.heappush(self._pfree, s)

    def _take_routing(self) -> int:
        if not self._rfree:
            self._grow_routing()
        s = heapq.heappop(self._rfree)
        self._rgen[s] += 1
        return s

    def _take_payload(self) -> int:
        if not self._pfree:
            self._grow_payload()
        s = heapq.heappop(self._pfree)
        self._pgen[s] += 1
        return s

    def _untake(self, free: list, gens: list, s: int) -> None:
        gens[s] -= 1
        heapq.heappush(free, s)

    def _check(self, t: Optional[ZeroEPTransfer] = None) -> None:
        if self._impl is None:
            raise RuntimeError("ZeroEPPool destroyed")
        if t is not None:
            if t.pool is not self:
                raise RuntimeError("transfer of another pool")
            if t.released:
                raise RuntimeError(f"transfer of epoch {t.epoch} already released")

    def dispatch(
        self, x: torch.Tensor, topk_idx: torch.Tensor, probs: Optional[torch.Tensor] = None
    ) -> ZeroEPTransfer:
        """Queue the dispatch of x [T, hidden] by topk_idx [T, num_topk] (int64; -1 = no expert).

        probs (fp32 [T, num_topk]) are the combine weights, required with ``combine=True``. The
        copy engines read ``x`` until the transfer's ``wait``: the transfer holds it until then, and
        nothing may write it in between. Hold the returned transfer until its rows, replays and
        combines are done, then ``release`` it.
        """
        self._check()
        if self._combine and probs is None:
            raise ValueError("combine=True needs the probs at dispatch")
        if x.size(0) > self.max_tokens:
            raise ValueError(f"{x.size(0)} tokens > max_tokens {self.max_tokens}")
        r, p = self._take_routing(), self._take_payload()
        self._epoch += 1
        routing = _Routing(r, self._rgen[r], self._epoch, x.size(0))
        t = ZeroEPTransfer(self, self._epoch, routing, p, self._pgen[p], False, x)
        try:
            self._impl.dispatch(
                x, topk_idx, probs if self._combine else None, t.epoch, r, routing.gen, p, t.gen
            )
        except Exception:
            self._epoch -= 1
            self._untake(self._rfree, self._rgen, r)
            self._untake(self._pfree, self._pgen, p)
            raise
        self._live += 1
        return t

    def replay(self, x: torch.Tensor, transfer: ZeroEPTransfer) -> ZeroEPTransfer:
        """Queue the rows of x [T, hidden] (T of the transfer's dispatch) to where that dispatch sent the
        same (token, k), in a new transfer with its own payload slot. Any unreleased dispatch (or one of
        its replays, for the same routing) can be replayed. Nothing may write ``x`` before the new
        transfer's ``wait``."""
        self._check(transfer)
        routing = transfer.routing
        if x.size(0) != routing.tokens:
            raise ValueError(f"replay of epoch {routing.epoch} needs {routing.tokens} rows, got {x.size(0)}")
        p = self._take_payload()
        self._epoch += 1
        g = ZeroEPTransfer(self, self._epoch, routing, p, self._pgen[p], True, x)
        try:
            self._impl.replay(x, g.epoch, routing.epoch, routing.slot, routing.gen, p, g.gen)
        except Exception:
            self._epoch -= 1
            self._untake(self._pfree, self._pgen, p)
            raise
        routing.refs += 1
        self._live += 1
        return g

    def wait(self, transfer: ZeroEPTransfer) -> ZeroEPRecv:
        """Make the current stream wait for the transfer's rows. A replay's wait comes after the wait of
        its dispatch."""
        self._check(transfer)
        if transfer.recv is not None:
            raise RuntimeError(f"epoch {transfer.epoch} already waited for")
        routing = transfer.routing
        if transfer.is_replay and not routing.waited:
            raise RuntimeError(f"wait for a replay of epoch {routing.epoch} before the wait of that dispatch")
        dev = self._views[transfer.slot].device
        lens = torch.empty(self.num_local_experts, dtype=torch.int64, device=dev)
        offs = torch.empty(self.num_local_experts + 1, dtype=torch.int64, device=dev)
        rows, out = self._views[transfer.slot], None
        if self.buffered:
            # The counts are in once the dispatch kernel is done, long before its rows: the host
            # syncs up to there to size out. A replay delivers the rows of its dispatch.
            if not transfer.is_replay:
                self._impl.counts(routing.epoch, routing.slot, routing.gen, lens, offs)
                routing.rows = int(offs[-1])
            rows = out = torch.empty(routing.rows, self.hidden, dtype=self.dtype, device=dev)
        self._impl.wait(
            transfer.epoch,
            routing.epoch,
            routing.slot,
            routing.gen,
            transfer.slot,
            transfer.gen,
            lens,
            offs,
            out,
            transfer.src if self.buffered else None,
        )
        routing.waited |= not transfer.is_replay
        transfer.src = None
        transfer.recv = ZeroEPRecv(transfer.epoch, rows, lens, offs)
        if self.buffered:
            self.release_payload(transfer)
        return transfer.recv

    def permuted_probs(self, transfer: ZeroEPTransfer) -> torch.Tensor:
        """fp32 [capacity]: the prob of the (token, k) received at each row of a waited dispatch (zero
        past group_offs[-1]); buffered: fp32 [group_offs[-1]]."""
        self._check(transfer)
        if not self._combine:
            raise RuntimeError("created without combine=True")
        if transfer.is_replay or transfer.recv is None:
            raise RuntimeError(f"permuted_probs({transfer.epoch}): not a waited dispatch")
        r = transfer.routing
        out = torch.zeros(self.capacity, dtype=torch.float32, device=transfer.recv.x.device)
        self._impl.permuted_probs(r.epoch, r.slot, r.gen, out)
        return out[: r.rows] if self.buffered else out

    def combine(
        self,
        y: torch.Tensor,
        transfer: ZeroEPTransfer,
        weighted: bool = True,
        grad_permuted_probs: Optional[torch.Tensor] = None,
    ):
        """Combine the transfer's rows y (bf16, one row per received row, at least group_offs[-1] rows)
        back to this rank's tokens of its routing: returns bf16 [T, hidden] (zero for a token without
        experts), the probs-weighted sum per token if ``weighted``, else the plain sum. With
        grad_permuted_probs (fp32, one per received row) returns (out, grad_probs), where grad_probs
        [T, num_topk] (fp32) holds each (token, k)'s value (zero for k = -1); every rank must pass it
        or none. A transfer is combined after its ``wait``, on the same stream as the other calls.
        """
        self.combine_post(y, transfer, weighted, grad_permuted_probs)
        return self.combine_final(transfer)

    def combine_post(
        self,
        y: torch.Tensor,
        transfer: ZeroEPTransfer,
        weighted: bool = True,
        grad_permuted_probs: Optional[torch.Tensor] = None,
    ) -> None:
        """First half of ``combine``: reduce y per source token and queue the copies. Work issued on the
        stream before ``combine_final(transfer)`` runs while they move; no other combine of this pool may
        start in between."""
        self._check(transfer)
        if not self._combine:
            raise RuntimeError("created without combine=True")
        if self._posted is not None:
            raise RuntimeError(f"combine of epoch {self._posted[0].epoch} is not finished")
        if transfer.recv is None:
            raise RuntimeError(f"combine of epoch {transfer.epoch} before its wait")
        r = transfer.routing
        self._impl.combine_post(y, r.epoch, r.slot, r.gen, self._seq + 1, weighted, grad_permuted_probs)
        self._seq += 1
        self._posted = (transfer, self._seq, grad_permuted_probs is not None)

    def combine_final(self, transfer: ZeroEPTransfer):
        """Second half of ``combine``: waits for every rank's partials and returns what ``combine``
        returns."""
        if self._posted is None or self._posted[0] is not transfer:
            raise RuntimeError(f"combine_final({transfer.epoch}) without its combine_post")
        _, seq, with_grad = self._posted
        self._posted = None
        r = transfer.routing
        dev = self._views[transfer.slot].device
        out = torch.empty(r.tokens, self.hidden, dtype=self.dtype, device=dev)
        grad_probs = (
            torch.empty(r.tokens, self.num_topk, dtype=torch.float32, device=dev) if with_grad else None
        )
        self._impl.combine_final(r.epoch, r.slot, r.gen, seq, out, grad_probs)
        return (out, grad_probs) if with_grad else out

    def release(self, *transfers: Optional[ZeroEPTransfer]) -> None:
        """Give back the transfers' payload slots (and a dispatch's routing slot with its last replay),
        on the stream of their last reader. Every rank releases the same transfers in the same order;
        views of their rows (``recv.x``) must not be read afterwards."""
        self._check()
        transfers = list(dict.fromkeys(t for t in transfers if t is not None and not t.released))
        for t in transfers:
            if t.pool is not self:
                raise RuntimeError("transfer of another pool")
            if self._posted is not None and self._posted[0] is t:
                raise RuntimeError(f"release of epoch {t.epoch} between combine_post and combine_final")
        rs, rg, ps, pg = [], [], [], []
        for t in transfers:
            # an autograd node keeps its handle, and so the transfer, until its graph is freed: a
            # buffered transfer's rows must go with the release
            t.released, t.src, t.recv = True, None, None
            if not t.payload_released:
                t.payload_released = True
                ps.append(t.slot)
                pg.append(t.gen)
            t.routing.refs -= 1
            if t.routing.refs == 0:
                rs.append(t.routing.slot)
                rg.append(t.routing.gen)
        if ps or rs:
            self._impl.release(rs, rg, ps, pg)
        self._live -= len(transfers)
        for s in rs:
            heapq.heappush(self._rfree, s)
        for s in ps:
            heapq.heappush(self._pfree, s)

    def release_payload(self, transfer: ZeroEPTransfer) -> None:
        """Give back only the payload slot of a waited transfer, on the stream of the last reader of its
        rows in the slot; the routing stays until ``release``."""
        self._check(transfer)
        if transfer.recv is None:
            raise RuntimeError(f"release_payload of epoch {transfer.epoch} before its wait")
        if transfer.payload_released:
            return
        transfer.payload_released = True
        self._impl.release([], [], [transfer.slot], [transfer.gen])
        heapq.heappush(self._pfree, transfer.slot)

    def idle(self) -> bool:
        """No transfer held and no combine half done."""
        return self._live == 0 and self._posted is None

    def overflowed(self) -> bool:
        """Whether some dispatch since the last reset did not fit the capacity (host sync)."""
        self._check()
        return bool(self._impl.overflow_flag().item())

    def reset_overflow(self) -> None:
        self._check()
        self._impl.overflow_flag().zero_()

    def resize_capacity(self, capacity: int) -> None:
        """Collective, with no transfer held: drop the payload slots and use ``capacity`` rows (at most
        the worst case) for the next ones."""
        self._check()
        if not self.idle():
            raise RuntimeError(f"resize_capacity with {self._live} transfers held")
        capacity = min(max(1, int(capacity)), self.worst_rows)
        if capacity == self.capacity:
            return
        torch.cuda.synchronize()
        self.group.barrier()
        for symm in self._pchunks:
            symm.destroy(barrier=True)
        self._impl.reset_payload_slots(capacity)
        self._pchunks, self._pfree, self._pgen, self._views = [], [], [], []
        self.capacity = capacity

    def memory(self) -> dict:
        """Bytes this rank holds: per payload and routing slot, their counts, the combine buffers and the
        total."""
        payload = self.capacity * self.row_bytes + self._signal_bytes
        stats = {
            "capacity_rows": self.capacity,
            "payload_slot_bytes": payload,
            "payload_slots": len(self._pgen),
            "routing_slot_bytes": self._routing_bytes,
            "routing_slots": len(self._rgen),
            "combine_bytes": 2 * self._combine_bytes,
        }
        stats["total_bytes"] = (
            payload * len(self._pgen) + self._routing_bytes * len(self._rgen) + stats["combine_bytes"]
        )
        return stats

    def destroy(self) -> None:
        """Collective: free every slot and buffer (outstanding transfers become invalid)."""
        if self._impl is None:
            return
        torch.cuda.synchronize()
        self.group.barrier()
        self._impl.destroy()
        self._impl = None
        for symm in [*self._rchunks, *self._pchunks, self._csymm]:
            if symm is not None:
                symm.destroy(barrier=True)
        self._rchunks, self._pchunks, self._views = [], [], []
        for key, pool in list(_SHARED.items()):
            if pool is self:
                del _SHARED[key]

    def __del__(self):
        if getattr(self, "_impl", None) is not None:
            try:
                self._impl.destroy()
            except Exception:
                pass


def zero_ep_overflow_check(group: Optional[dist.ProcessGroup] = None) -> bool:
    """Collective over ``group`` (default: the world): whether any dispatch on any rank's pools
    overflowed since the last check, then reset the flags. One all-reduce and one host sync; call it
    once per iteration before ``optimizer.step`` and skip the step if it returns True (the overflowed
    dispatches delivered nothing, so their layers' outputs and gradients were zero)."""
    pools = _pools()
    flag = torch.zeros(1, dtype=torch.int32, device=torch.cuda.current_device())
    for pool in pools:
        flag = torch.maximum(flag, pool._impl.overflow_flag())
    dist.all_reduce(flag, op=dist.ReduceOp.MAX, group=group)
    for pool in pools:
        pool.reset_overflow()
    return bool(flag.item())


def zero_ep_grow_capacity(factor: float = 1.5) -> list:
    """Collective, with no transfer held (e.g. after a skipped step): multiply the capacity of every
    pool of the process by ``factor`` (at most the worst case). Returns the new capacities, in pool
    creation order."""
    pools = _pools()
    for pool in pools:
        pool.resize_capacity(math.ceil(pool.capacity * factor))
    return [pool.capacity for pool in pools]


class ZeroEPHandle:
    """One dispatch through ``zero_ep_dispatch`` and its ``zero_ep_combine``, and their backward."""

    def __init__(self, pool: ZeroEPPool):
        self.pool = pool
        self.transfer: Optional[ZeroEPTransfer] = None  # the dispatch
        self.grad: Optional[ZeroEPTransfer] = None  # its replay, in the backward of the combine
        self.recv: Optional[ZeroEPRecv] = None
        self.differentiable = False
        self.token: Optional[torch.Tensor] = None  # links the two halves of a dispatch or combine


class _ZeroEPDispatchPost(torch.autograd.Function):
    """Queues the dispatch; its backward is the second half of the gradient combine, then releases."""

    @staticmethod
    def forward(ctx, x, probs, topk_idx, handle):
        handle.transfer = handle.pool.dispatch(x, topk_idx, probs)
        ctx.handle = handle
        return x.new_empty(0)

    @staticmethod
    def backward(ctx, _):
        h = ctx.handle
        grad_in, grad_probs = h.pool.combine_final(h.grad)
        h.pool.release(h.grad, h.transfer)
        h.recv = None
        return grad_in, grad_probs, None, None


class _ZeroEPDispatchWait(torch.autograd.Function):
    """Waits for the dispatch; its backward is the first half of the gradient combine."""

    @staticmethod
    def forward(ctx, token, handle):
        pool = handle.pool
        handle.recv = pool.wait(handle.transfer)
        ctx.handle = handle
        return handle.recv.x.view_as(handle.recv.x), pool.permuted_probs(handle.transfer)

    @staticmethod
    def backward(ctx, grad_x, grad_pp):
        h = ctx.handle
        pool = h.pool
        if h.grad is None:
            raise RuntimeError("ZeroEP dispatch backward before the backward of its combine")
        if grad_x is None:
            grad_x = torch.zeros_like(h.recv.x)
        if grad_pp is None:
            grad_pp = torch.zeros(pool.capacity, dtype=torch.float32, device=grad_x.device)
        pool.combine_post(
            grad_x.to(pool.dtype).contiguous(),
            h.grad,
            weighted=False,
            grad_permuted_probs=grad_pp.float().contiguous(),
        )
        return grad_x.new_empty(0, dtype=pool.dtype), None


class _ZeroEPCombinePost(torch.autograd.Function):
    """Queues the combine copies; its backward waits for the replayed output gradient."""

    @staticmethod
    def forward(ctx, y, handle):
        ctx.handle, ctx.rows = handle, y.size(0)
        handle.pool.combine_post(y, handle.transfer, weighted=False)
        return y.new_empty(0)

    @staticmethod
    def backward(ctx, _):
        recv = ctx.handle.pool.wait(ctx.handle.grad)
        return recv.x[: ctx.rows], None


class _ZeroEPCombineFinal(torch.autograd.Function):
    """Waits for the partials; its backward replays the routing for the output gradient."""

    @staticmethod
    def forward(ctx, token, handle):
        ctx.handle, ctx.token_dtype = handle, token.dtype
        return handle.pool.combine_final(handle.transfer)

    @staticmethod
    def backward(ctx, grad_out):
        h = ctx.handle
        h.grad = h.pool.replay(grad_out.to(h.pool.dtype).contiguous(), h.transfer)
        return grad_out.new_empty(0, dtype=ctx.token_dtype), None


def zero_ep_dispatch(
    pool: ZeroEPPool,
    x: torch.Tensor,
    topk_idx: torch.Tensor,
    probs: torch.Tensor,
):
    """Differentiable dispatch for an expert MLP that applies the probs itself (Megatron style).

    Args:
        pool: created with ``combine=True``; every call on the current stream.
        x: [T, hidden] tokens; topk_idx: int64 [T, num_topk] (-1 = no expert); probs: fp32
            [T, num_topk].

    Returns (recv_x, permuted_probs, group_lens, group_offs, handle): recv_x [capacity, hidden] is
    expert-contiguous (rows past group_offs[-1] are stale), permuted_probs [capacity] the prob of each
    row. Pass the expert output and ``handle`` to ``zero_ep_combine``. In backward, the combine's
    gradient replays the routing and this dispatch's gradient combines the expert-input and
    permuted-prob gradients back, then releases the slots. Any number of these may be in flight (layers,
    micro-batches); each must be backpropagated, or run under no_grad, for its slots to return.
    """
    handle = zero_ep_dispatch_post(pool, x, topk_idx, probs)
    return (*zero_ep_dispatch_wait(handle), handle)


def zero_ep_dispatch_post(
    pool: ZeroEPPool,
    x: torch.Tensor,
    topk_idx: torch.Tensor,
    probs: torch.Tensor,
) -> ZeroEPHandle:
    """First half of ``zero_ep_dispatch``: queues the copies and returns the handle to pass to
    ``zero_ep_dispatch_wait``. Work issued on the stream in between runs while the tokens move. In
    backward, autograd takes ready nodes latest-created first, so that work's backward (if it is ready by
    then) runs between the two halves of this dispatch's gradient combine, again while the copies move;
    it must not combine through ZeroEP itself.
    """
    handle = ZeroEPHandle(pool)
    if torch.is_grad_enabled() and (x.requires_grad or probs.requires_grad):
        handle.differentiable = True
        handle.token = _ZeroEPDispatchPost.apply(x, probs, topk_idx, handle)
    else:
        handle.transfer = pool.dispatch(x, topk_idx, probs)
    return handle


def zero_ep_dispatch_wait(handle: ZeroEPHandle):
    """Second half of ``zero_ep_dispatch``: returns (recv_x, permuted_probs, group_lens, group_offs)."""
    pool = handle.pool
    if handle.differentiable:
        recv_x, permuted_probs = _ZeroEPDispatchWait.apply(handle.token, handle)
        handle.token = None
    else:
        handle.recv = pool.wait(handle.transfer)
        recv_x, permuted_probs = handle.recv.x, pool.permuted_probs(handle.transfer)
    return recv_x, permuted_probs, handle.recv.group_lens, handle.recv.group_offs


def zero_ep_combine(y: torch.Tensor, handle: ZeroEPHandle) -> torch.Tensor:
    """Sum the expert output rows y (bf16, at least group_offs[-1] rows) of ``handle``'s dispatch
    back to its tokens (unweighted: the experts applied the probs). bf16 [T, hidden]."""
    zero_ep_combine_post(y, handle)
    return zero_ep_combine_final(handle)


def zero_ep_combine_post(y: torch.Tensor, handle: ZeroEPHandle) -> None:
    """First half of ``zero_ep_combine``: reduces y per source token and queues the copies. Work
    issued on the stream before ``zero_ep_combine_final(handle)`` runs while the partials move; no
    other ZeroEP combine of the same pool may start in between. In backward, that work's backward (if it is ready by
    then) runs between the replay of the output gradient and its wait, again while the copies move.
    """
    pool = handle.pool
    if handle.differentiable and torch.is_grad_enabled() and y.requires_grad:
        handle.token = _ZeroEPCombinePost.apply(y, handle)
        return
    if not handle.differentiable and torch.is_grad_enabled() and y.requires_grad:
        raise RuntimeError("zero_ep_combine needs grad through x or probs of its dispatch")
    pool.combine_post(y, handle.transfer, weighted=False)


def zero_ep_combine_final(handle: ZeroEPHandle) -> torch.Tensor:
    """Second half of ``zero_ep_combine``: returns bf16 [T, hidden]."""
    pool = handle.pool
    if handle.token is not None:
        out = _ZeroEPCombineFinal.apply(handle.token, handle)
        handle.token = None
        return out
    out = pool.combine_final(handle.transfer)
    pool.release(handle.transfer)
    handle.recv = None
    handle.differentiable = False
    return out
