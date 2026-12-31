###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""ZeroEP: MoE expert-parallel dispatch over user-mode SDMA queues (gfx1250 / MI455X), as an explicit context.

Copied from main's primus_turbo/pytorch/kernels/moe/zero_ep_impl.py (cacd0a7a): its ``ZeroEPPool`` is
``ZeroEPContext`` here, created by the caller (``context`` entry) and given back with ``release()``, with no
process-wide registry of pools (main's ``ZeroEPPool.get``, ``zero_ep_overflow_check`` and
``zero_ep_grow_capacity`` iterate over every pool of the process; a caller does that over the contexts it holds).
The engine comes from this Cell's own library (src/engine.py), not from the package's extension. Besides that, two
renames: a transfer is given back with ``release_transfers`` (main: ``release``), the context with ``release``
(main: ``destroy``).

Zero: no CU moves a row between ranks, the SDMA copy engines do. The CUs still route the tokens, write the
SDMA packets, wait for the arrivals and sum the combine partials (the name is unrelated to DeepSpeed's ZeRO).

The GPU writes one SDMA copy per (token, other rank) row from the token buffer straight into a staging
buffer on the receiving rank. The wait of a dispatch or replay puts its rows into a tensor of the torch
allocator of exactly the rows received, expert-contiguous, so what it returns is already the grouped-GEMM
operand (no permute). To size that tensor, a dispatch's wait blocks the host until its dispatch kernel has
every rank's row counts and writes this rank's total into host memory; no stream is synced. Rows are a
multiple of 16 bytes, bf16. Every call is asynchronous on the current stream::

    ctx = ZeroEPContext(native, group, num_experts=256, num_topk=8, hidden=7168, max_tokens=4096)
    t = ctx.dispatch(x, topk_idx, probs)       # takes the buffers, starts moving
    recv = ctx.wait(t)                         # rows and group_lens/offs ready on the stream
    y = expert_mlp(recv.x, recv.group_lens, recv.group_offs)
    out = ctx.combine(y, t)                    # out[t] = sum_k probs[t, k] * y[row of (t, k)]
    ctx.release_transfers(t)                   # after the backward's replays and combines
    ctx.release()                              # collective, at the end

Each dispatch or replay takes a staging buffer of ``capacity`` rows until its wait, and each dispatch a routing
buffer (its counts and combine metadata) until ``release_transfers``. Backward reuses the routing of a dispatch
that is not given back: ``replay(grad_out, t)`` sends the rows of a [T, hidden] tensor to the rows where t's wait
put the same (token, k), and ``combine(grad_y, g, weighted=False, grad_permuted_probs=gp)`` sums them back per
token and also returns gp of each (token, k) to its source.

SDMA queues (gfx1250): a rank's ``num_queues`` queues (default 16, at most the queues of its lane) run on engines
i % 16, leased from the process's SDMA queue registry on its "ep" lane (else "main"; PRIMUS_TURBO_ZERO_SDMA_LANES),
and each sends to every rank.

Capacity: a dispatch that would deliver more than ``capacity`` rows to some rank is dropped on every rank of the
group alike: nothing is sent, the received row counts are zero, combine returns zeros and ``overflowed()`` turns
true. A training loop checks it once per step over the group, skips the step and ``resize_capacity``.
"""

import heapq
import math
import os
import warnings
from dataclasses import dataclass
from typing import Optional

import torch
import torch.distributed as dist

from .hip_runtime import get_hip_runtime_lib
from .symm_mem import SymmetricMemory

# Buffers added per growth step (one symmetric allocation each). The waits free the staging buffers, so
# two cover the next dispatch while a peer still copies out of the previous one.
_ROUTING_CHUNK = 4
_STAGING_CHUNK = 2


def _device_arch() -> Optional[str]:
    if not torch.cuda.is_available():
        return None
    return torch.cuda.get_device_properties(torch.cuda.current_device()).gcnArchName.split(":")[0]


def default_num_queues(native) -> int:
    """gfx1250: 16 queues per rank (one per engine), or the queues of its lane if fewer; gfx950: one queue
    per peer link."""
    if native.arch() == "gfx950":
        return 1
    return min(16, native.lane_queues())


@dataclass
class ZeroEPRecv:
    epoch: int
    # [group_offs[-1], hidden]: rows group_offs[x] .. group_offs[x + 1] belong to local expert x.
    x: torch.Tensor
    group_lens: torch.Tensor  # int64 [num_local_experts], on the device
    group_offs: torch.Tensor  # int64 [num_local_experts + 1], on the device


class _Routing:
    """A dispatch's routing buffer, shared with its replays; released with the last of them."""

    __slots__ = ("buf", "gen", "epoch", "tokens", "refs", "waited", "rows")

    def __init__(self, buf: int, gen: int, epoch: int, tokens: int):
        self.buf, self.gen, self.epoch, self.tokens = buf, gen, epoch, tokens
        self.refs = 1
        self.waited = False
        self.rows = 0  # rows the dispatch delivered to this rank, known after its wait


class ZeroEPTransfer:
    """One dispatch or replay through a ``ZeroEPContext``: its epoch, its staging buffer and the routing it
    follows (its own for a dispatch, the dispatch's for a replay)."""

    __slots__ = (
        "pool",
        "epoch",
        "routing",
        "buf",
        "gen",
        "is_replay",
        "src",
        "waited",
        "released",
        "staging_released",
        "__weakref__",
    )

    def __init__(self, pool, epoch: int, routing: _Routing, buf: int, gen: int, is_replay: bool, src):
        self.pool, self.epoch, self.routing = pool, epoch, routing
        self.buf, self.gen, self.is_replay = buf, gen, is_replay
        # The copy engines read the rows until the wait: keep them out of the allocator until then.
        self.src: Optional[torch.Tensor] = src
        # Not the received rows: an autograd node keeps its transfer until its graph is freed, and a
        # replay's rows (an output gradient) must go once the experts' backward is done with them.
        self.waited = False
        self.released = False
        self.staging_released = False

    @property
    def num_tokens(self) -> int:
        return self.routing.tokens


class ZeroEPContext:
    @staticmethod
    def worst_case_rows(world: int, num_experts: int, num_topk: int, max_tokens: int) -> int:
        """Most rows one dispatch can deliver to a rank: every token of every rank to its experts there."""
        return world * max_tokens * min(num_topk, num_experts // world)

    @staticmethod
    def default_capacity(
        world: int, num_experts: int, num_topk: int, max_tokens: int, capacity_factor: float = 1.5
    ) -> int:
        """capacity_factor x the mean rows per rank (max_tokens * num_topk), at most the worst case."""
        worst = ZeroEPContext.worst_case_rows(world, num_experts, num_topk, max_tokens)
        return max(1, min(worst, math.ceil(capacity_factor * max_tokens * num_topk)))

    def __init__(
        self,
        native,
        group: dist.ProcessGroup,
        num_experts: int,
        num_topk: int,
        hidden: int,
        max_tokens: int,
        dtype: torch.dtype = torch.bfloat16,
        capacity: Optional[int] = None,
        num_queues: Optional[int] = None,
    ):
        """
        Args:
            native: the engine of this Cell's build (src/engine.py ``Native``), which src/bind.py hands over.
            group: the expert-parallel group (one process per GPU, one host).
            num_experts: global expert count; rank r owns experts [r * E / R, (r + 1) * E / R).
            max_tokens: upper bound of the tokens of one dispatch on any rank.
            dtype: bfloat16 only (combine sums bf16 rows).
            capacity: rows of a staging buffer, the most one dispatch may deliver to a rank (default:
                ``default_capacity``, at most the worst case).
            num_queues: gfx1250: SDMA queues of this rank (default 16, at most the lane's); rows of
                every expert are split across them. Queue i runs on SDMA engine i % 16. Fewer queues
                are slower (8: 13-37% on MI455X).
                gfx950: queues per peer (default 1), on the engine of the link to that peer; the rows
                to a peer are split across its queues. More than one is slower (they share the
                engine).

        Besides the routing and staging buffers, a pool holds every rank's combine receive buffer (2 * world * max_tokens rows
        plus fp32 prob gradients, uncached) and a partial buffer of the same size.

        Layers share a context by holding the same one. The contexts of a process share its SDMA
        queues: drive all of them from one stream. ROCr's own SDMA copies (e.g. non-blocking
        host-to-device copies) run on the same engines, and one waiting on its stream polls its engine,
        slowing the queue there for as long (5x the dispatch time in a DeepSeek-V3 proxy training run):
        set HSA_ENABLE_SDMA=0 so ROCr copies with kernels instead.
        """
        if os.environ.get("HSA_ENABLE_SDMA") != "0":  # envs: allow (ROCr's variable, as main warns)
            warnings.warn(
                "ZeroEP: HSA_ENABLE_SDMA is not 0, so ROCr's copies share the SDMA engines and can stall "
                "the dispatch; see ZeroEPContext",
                stacklevel=2,
            )
        module = native
        if module.arch() != _device_arch():
            raise ValueError(f"this ZeroEP is built for {module.arch()}, the device is {_device_arch()}")
        world, rank = group.size(), group.rank()
        if num_experts % world:
            raise ValueError(f"num_experts {num_experts} is not a multiple of the group size {world}")
        if dtype != torch.bfloat16:
            raise ValueError("ZeroEP supports bfloat16 only")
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
        self.device = torch.device("cuda", torch.cuda.current_device())
        if num_queues is None:
            num_queues = default_num_queues(module)
        self.num_queues = num_queues
        # gfx950: the staging rows and the partial buffer bypass the XCDs' L2s (the engines do).
        self._rows_uncached = module.rows_uncached()
        # gfx950 picks each link's SDMA engine from the KFD nodes of both ends.
        nodes = [None] * world
        dist.all_gather_object(nodes, module.kfd_node(), group=group)
        self._combine_bytes = 2 * world * max_tokens * (self.row_bytes + num_topk * 4)
        self._csymm = SymmetricMemory(
            group,
            self._combine_bytes,
            signal_pad_size=module.combine_ctrl_bytes(),
            uncached_signal_pad=True,
            uncached_buffer=True,
        )
        self._part_mem = None
        # gfx950's partial buffer is outside the torch allocator (memory() counts it, the torch
        # allocator's statistics do not).
        if self._rows_uncached:
            self._part_mem = get_hip_runtime_lib().hipMallocUncached(self._combine_bytes)
            self._part_ptr = SymmetricMemory._c_void_p_to_int(self._part_mem)
        else:
            self._part = torch.empty(self._combine_bytes, dtype=torch.uint8, device=self.device)
            self._part_ptr = self._part.data_ptr()
        self._impl = module.Engine(
            rank,
            world,
            num_experts,
            num_topk,
            max_tokens,
            num_queues,
            self.row_bytes,
            self.capacity,
            self._csymm.buffer_ptrs,
            self._csymm.signal_pad_ptrs,
            self._part_ptr,
            nodes,
            group.group_name,
        )
        self._routing_bytes = module.routing_buffer_bytes(world, num_experts, max_tokens, num_topk)
        self._signal_bytes = module.staging_signal_bytes()
        self._rchunks, self._rfree, self._rgen = [], [], []
        self._schunks, self._sfree, self._sgen = [], [], []
        self._epoch = 0  # last dispatch or replay
        self._seq = 0  # last combine
        self._posted = None  # (transfer, seq, with prob gradients) between combine_post and combine_final
        self._live = 0  # transfers not released
        group.barrier()

    # Buffers. Every rank takes and frees the same buffers in the same order (lowest free index first), so
    # they agree on the buffers of every transfer without talking; growth is collective at the same point.

    def _zeroed(self) -> None:
        # A new heap is zeroed on the null stream, possibly behind this rank's in-flight work, and a
        # peer writes into a fresh buffer without waiting: every rank finishes zeroing first.
        torch.cuda.synchronize()
        self.group.barrier()

    def _grow_routing(self) -> None:
        symm = SymmetricMemory(
            self.group, _ROUTING_CHUNK * self._routing_bytes, signal_pad_size=0, uncached_buffer=True
        )
        self._zeroed()
        first = len(self._rgen)
        self._impl.add_routing_buffers(_ROUTING_CHUNK, symm.buffer_ptrs)
        self._rchunks.append(symm)
        self._rgen += [0] * _ROUTING_CHUNK
        for s in range(first, first + _ROUTING_CHUNK):
            heapq.heappush(self._rfree, s)

    def _grow_staging(self) -> None:
        symm = SymmetricMemory(
            self.group,
            _STAGING_CHUNK * self.capacity * self.row_bytes,
            signal_pad_size=_STAGING_CHUNK * self._signal_bytes,
            uncached_signal_pad=True,
            uncached_buffer=self._rows_uncached,
        )
        self._zeroed()
        first = len(self._sgen)
        self._impl.add_staging_buffers(_STAGING_CHUNK, symm.buffer_ptrs, symm.signal_pad_ptrs)
        self._schunks.append(symm)
        self._sgen += [0] * _STAGING_CHUNK
        for s in range(first, first + _STAGING_CHUNK):
            heapq.heappush(self._sfree, s)

    def _take_routing(self) -> int:
        if not self._rfree:
            self._grow_routing()
        s = heapq.heappop(self._rfree)
        self._rgen[s] += 1
        return s

    def _take_staging(self) -> int:
        if not self._sfree:
            self._grow_staging()
        s = heapq.heappop(self._sfree)
        self._sgen[s] += 1
        return s

    def _untake(self, free: list, gens: list, s: int) -> None:
        gens[s] -= 1
        heapq.heappush(free, s)

    def _check(self, t: Optional[ZeroEPTransfer] = None) -> None:
        if self._impl is None:
            raise RuntimeError("ZeroEP context released")
        if t is not None:
            if t.pool is not self:
                raise RuntimeError("transfer of another context")
            if t.released:
                raise RuntimeError(f"transfer of epoch {t.epoch} already released")

    def dispatch(self, x: torch.Tensor, topk_idx: torch.Tensor, probs: torch.Tensor) -> ZeroEPTransfer:
        """Queue the dispatch of x [T, hidden] by topk_idx [T, num_topk] (int64; -1 = no expert).

        probs (fp32 [T, num_topk]) are the combine weights. The copy engines and the wait read ``x``
        until the transfer's ``wait``: the transfer holds it until then, and nothing may write it in
        between. Hold the returned transfer until its replays and combines are done, then give it back
        with ``release_transfers``.
        """
        self._check()
        if x.dtype != self.dtype:  # main moves the bytes of any dtype and returns them as bf16
            raise ValueError(f"x is {x.dtype}, the context moves {self.dtype} rows")
        if x.size(0) > self.max_tokens:
            raise ValueError(f"{x.size(0)} tokens > max_tokens {self.max_tokens}")
        r, p = self._take_routing(), self._take_staging()
        self._epoch += 1
        routing = _Routing(r, self._rgen[r], self._epoch, x.size(0))
        t = ZeroEPTransfer(self, self._epoch, routing, p, self._sgen[p], False, x)
        try:
            self._impl.dispatch(x, topk_idx, probs, t.epoch, r, routing.gen, p, t.gen)
        except Exception:
            self._epoch -= 1
            self._untake(self._rfree, self._rgen, r)
            self._untake(self._sfree, self._sgen, p)
            raise
        self._live += 1
        return t

    def replay(self, x: torch.Tensor, transfer: ZeroEPTransfer) -> ZeroEPTransfer:
        """Queue the rows of x [T, hidden] (T of the transfer's dispatch) to where that dispatch sent the
        same (token, k), in a new transfer. Any unreleased dispatch (or one of
        its replays, for the same routing) can be replayed. Nothing may write ``x`` before the new
        transfer's ``wait``."""
        self._check(transfer)
        routing = transfer.routing
        if x.dtype != self.dtype:  # main moves the bytes of any dtype and returns them as bf16
            raise ValueError(f"x is {x.dtype}, the context moves {self.dtype} rows")
        if x.size(0) != routing.tokens:
            raise ValueError(f"replay of epoch {routing.epoch} needs {routing.tokens} rows, got {x.size(0)}")
        p = self._take_staging()
        self._epoch += 1
        g = ZeroEPTransfer(self, self._epoch, routing, p, self._sgen[p], True, x)
        try:
            self._impl.replay(x, g.epoch, routing.epoch, routing.buf, routing.gen, p, g.gen)
        except Exception:
            self._epoch -= 1
            self._untake(self._sfree, self._sgen, p)
            raise
        routing.refs += 1
        self._live += 1
        return g

    def wait(self, transfer: ZeroEPTransfer) -> ZeroEPRecv:
        """Make the current stream wait for the transfer's rows and return them in a tensor of their own
        (a dispatch's blocks the host until its dispatch kernel has every rank's counts, without a stream
        sync). A replay's wait comes after the wait of its dispatch."""
        self._check(transfer)
        if transfer.waited:
            raise RuntimeError(f"epoch {transfer.epoch} already waited for")
        routing = transfer.routing
        if transfer.is_replay and not routing.waited:
            raise RuntimeError(f"wait for a replay of epoch {routing.epoch} before the wait of that dispatch")
        lens = torch.empty(self.num_local_experts, dtype=torch.int64, device=self.device)
        offs = torch.empty(self.num_local_experts + 1, dtype=torch.int64, device=self.device)
        # The dispatch kernel tells the host the rows once it has every rank's counts, long before the
        # rows, without a stream sync. A replay delivers the rows of its dispatch.
        if not transfer.is_replay:
            routing.rows = self._impl.received_rows(routing.epoch, routing.buf, routing.gen)
        out = torch.empty(routing.rows, self.hidden, dtype=self.dtype, device=self.device)
        self._impl.wait(
            transfer.epoch,
            routing.epoch,
            routing.buf,
            routing.gen,
            transfer.buf,
            transfer.gen,
            lens,
            offs,
            out,
            transfer.src,
        )
        routing.waited |= not transfer.is_replay
        transfer.src = None
        transfer.waited = True
        self._release_staging(transfer)
        return ZeroEPRecv(transfer.epoch, out, lens, offs)

    def permuted_probs(self, transfer: ZeroEPTransfer) -> torch.Tensor:
        """fp32 [group_offs[-1]]: the prob of the (token, k) received at each row of a waited
        dispatch."""
        self._check(transfer)
        if transfer.is_replay or not transfer.waited:
            raise RuntimeError(f"permuted_probs({transfer.epoch}): not a waited dispatch")
        r = transfer.routing
        out = torch.empty(self.capacity, dtype=torch.float32, device=self.device)
        self._impl.permuted_probs(r.epoch, r.buf, r.gen, out)
        return out[: r.rows]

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
        if self._posted is not None:
            raise RuntimeError(f"combine of epoch {self._posted[0].epoch} is not finished")
        if not transfer.waited:
            raise RuntimeError(f"combine of epoch {transfer.epoch} before its wait")
        r = transfer.routing
        self._impl.combine_post(y, r.epoch, r.buf, r.gen, self._seq + 1, weighted, grad_permuted_probs)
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
        out = torch.empty(r.tokens, self.hidden, dtype=self.dtype, device=self.device)
        grad_probs = (
            torch.empty(r.tokens, self.num_topk, dtype=torch.float32, device=self.device)
            if with_grad
            else None
        )
        self._impl.combine_final(r.epoch, r.buf, r.gen, seq, out, grad_probs)
        return (out, grad_probs) if with_grad else out

    def release_transfers(self, *transfers: Optional[ZeroEPTransfer]) -> None:
        """Give back the transfers (a dispatch's routing buffer goes with its last replay), on the stream of
        their last replay or combine. Every rank releases the same transfers in the same order. A
        transfer not waited for still holds its staging buffer, which goes back here."""
        self._check()
        transfers = list(dict.fromkeys(t for t in transfers if t is not None and not t.released))
        for t in transfers:
            if t.pool is not self:
                raise RuntimeError("transfer of another context")
            if self._posted is not None and self._posted[0] is t:
                raise RuntimeError(f"release of epoch {t.epoch} between combine_post and combine_final")
        rs, rg, ss, sg = [], [], [], []
        for t in transfers:
            # an autograd node keeps its handle, and so the transfer, until its graph is freed: the rows of
            # one never waited for must go with the release
            t.released, t.src = True, None
            if not t.staging_released:
                t.staging_released = True
                ss.append(t.buf)
                sg.append(t.gen)
            t.routing.refs -= 1
            if t.routing.refs == 0:
                rs.append(t.routing.buf)
                rg.append(t.routing.gen)
        if ss or rs:
            self._impl.release(rs, rg, ss, sg)
        self._live -= len(transfers)
        for s in rs:
            heapq.heappush(self._rfree, s)
        for s in ss:
            heapq.heappush(self._sfree, s)

    def _release_staging(self, transfer: ZeroEPTransfer) -> None:
        # Right after the wait, which copied the rows out; the routing stays until ``release_transfers``.
        transfer.staging_released = True
        self._impl.release([], [], [transfer.buf], [transfer.gen])
        heapq.heappush(self._sfree, transfer.buf)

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
        """Collective, with no transfer held: drop the staging buffers and use ``capacity`` rows (at most
        the worst case) for the next ones (allocated by the next dispatch)."""
        self._check()
        if not self.idle():
            raise RuntimeError(f"resize_capacity with {self._live} transfers held")
        capacity = min(max(1, int(capacity)), self.worst_rows)
        if capacity == self.capacity:
            return
        torch.cuda.synchronize()
        self.group.barrier()
        for symm in self._schunks:
            symm.destroy(barrier=True)
        self._impl.reset_staging_buffers(capacity)
        self._schunks, self._sfree, self._sgen = [], [], []
        self.capacity = capacity

    def memory(self) -> dict:
        """Bytes this rank holds: per staging and routing buffer, their counts, the combine buffers and the
        total."""
        staging = self.capacity * self.row_bytes + self._signal_bytes
        stats = {
            "capacity_rows": self.capacity,
            "staging_buffer_bytes": staging,
            "staging_buffers": len(self._sgen),
            "routing_buffer_bytes": self._routing_bytes,
            "routing_buffers": len(self._rgen),
            "combine_bytes": 2 * self._combine_bytes,
        }
        stats["total_bytes"] = (
            staging * len(self._sgen) + self._routing_bytes * len(self._rgen) + stats["combine_bytes"]
        )
        return stats

    def release(self) -> None:
        """Collective: free every buffer and the engine (outstanding transfers become invalid); the context
        refuses every call after it. A second release does nothing."""
        if self._impl is None:
            return
        torch.cuda.synchronize()
        self.group.barrier()
        self._impl.destroy()
        self._impl = None
        for symm in [*self._rchunks, *self._schunks, self._csymm]:
            symm.destroy(barrier=True)
        self._rchunks, self._schunks = [], []
        if self._part_mem is not None:
            get_hip_runtime_lib().hipFree(self._part_mem)
            self._part_mem = None

    def __del__(self):
        if getattr(self, "_impl", None) is not None:
            try:
                self._impl.destroy()
            except Exception:
                pass
            # gfx950's uncached partial buffer is not torch's: free it once the engine is gone.
            if getattr(self, "_part_mem", None) is not None:
                try:
                    get_hip_runtime_lib().hipFree(self._part_mem)
                except Exception:
                    pass
                self._part_mem = None


def dispatch(ctx: ZeroEPContext, x: torch.Tensor, topk_idx: torch.Tensor, probs: torch.Tensor):
    """The ``dispatch`` entry: ``ctx.dispatch`` then ``ctx.wait`` and ``ctx.permuted_probs``. Returns
    ``(recv_x, permuted_probs, group_lens, group_offs, transfer)``, as main's ``zero_ep_dispatch`` returns them
    (its handle is the transfer here). The host blocks until every rank's row counts are known; the rows are
    ready on the current stream. Give the transfer back with ``ctx.release_transfers`` after its combines."""
    if not isinstance(ctx, ZeroEPContext):
        raise ValueError(f"ctx is a ZeroEPContext of this Cell, not {type(ctx).__name__}")
    transfer = ctx.dispatch(x, topk_idx, probs)
    recv = ctx.wait(transfer)
    return recv.x, ctx.permuted_probs(transfer), recv.group_lens, recv.group_offs, transfer


def combine(
    ctx: ZeroEPContext,
    y: torch.Tensor,
    transfer: ZeroEPTransfer,
    weighted: bool = True,
    grad_permuted_probs: Optional[torch.Tensor] = None,
):
    """The ``combine`` entry: ``ctx.combine`` (both halves). Returns bf16 ``[tokens, hidden]``, or with
    ``grad_permuted_probs`` ``(out, grad_probs)``."""
    if not isinstance(ctx, ZeroEPContext):
        raise ValueError(f"ctx is a ZeroEPContext of this Cell, not {type(ctx).__name__}")
    return ctx.combine(y, transfer, weighted, grad_permuted_probs)
