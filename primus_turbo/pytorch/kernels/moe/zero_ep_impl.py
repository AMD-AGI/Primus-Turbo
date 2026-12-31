###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""ZeroEP: MoE expert-parallel dispatch over user-mode SDMA queues (gfx1250 / MI455X, gfx950 / MI355X).

Zero: no CU moves a row between ranks, the SDMA copy engines do. The CUs still route the tokens, write the
SDMA packets, wait for the arrivals and sum the combine partials (the name is unrelated to DeepSpeed's
ZeRO).

The GPU writes one SDMA copy per (token, other rank) row from the token buffer straight into a staging
buffer on the receiving rank (as DeepEP holds its buffer). The wait of a dispatch or replay puts its rows
into a tensor of the torch allocator of exactly the rows received, expert-contiguous, so what it
returns is already the grouped-GEMM operand (no permute): its CUs copy each row out of the staging buffer as it
lands into all of the token's entries there, and the rows a rank sends to itself straight from the
source. To size that tensor, a dispatch's wait blocks the host until its dispatch kernel has every rank's
row counts and writes this rank's total into host memory; no stream is synced, so the GPU keeps running the
work queued before. Rows are a multiple of 16 bytes, bf16.

The staging lives in a process-wide pool (``ZeroEPPool``), shared by every layer on the same
expert-parallel group: each dispatch or replay takes a staging buffer of ``capacity`` rows until its
wait, and each dispatch a routing buffer (its counts and combine metadata) until ``release``. So the
pool keeps two staging buffers however many dispatches are in flight; the routing buffers (small) grow by
four at a time, enough for several layers and micro-batches (pipeline parallelism). Every call is
asynchronous on the current stream::

    pool = ZeroEPPool.get(group, num_experts=256, num_topk=8, hidden=7168, max_tokens=4096)
    h = pool.dispatch(x, topk_idx, probs)   # takes the buffers, starts moving
    recv = pool.wait(h)                     # rows and group_lens/offs ready on the stream
    y = expert_mlp(recv.x, recv.group_lens, recv.group_offs)
    out = pool.combine(y, h)                # out[t] = sum_k probs[t, k] * y[row of (t, k)]
    pool.release(h)                         # after the backward's replays and combines

Combine: each rank first sums the outputs of its own experts per source token (CUs), the SDMA engines
move those partial rows back in large blocks, and the source adds the partials of the ranks the token
went to.

Backward reuses the routing of a dispatch h that is not released: ``replay(grad_out, h)`` sends the rows
of a [T, hidden] tensor to the rows where h's wait put the same (token, k), and
``combine(grad_y, g, weighted=False, grad_permuted_probs=gp)`` sums them back per token and also
returns gp of each (token, k) to its source. ``zero_ep_dispatch`` / ``zero_ep_combine`` wrap this in
autograd and release the buffers at the end of the dispatch's backward; ``zero_ep_dispatch_post`` /
``zero_ep_dispatch_wait`` and ``zero_ep_combine_post`` / ``zero_ep_combine_final`` split them so that
work issued in between (e.g. a shared expert) runs on the CUs while the copy engines move the rows.

SDMA queues. On gfx1250 a rank's ``num_queues`` queues (default 16) run on engines i % 16, leased from the
queue registry on its "ep" lane (else "main"; PRIMUS_TURBO_ZERO_SDMA_LANES), and each sends to every rank.
On gfx950 each rank sends to each other rank over ``num_queues`` queues (default 1) on the even SDMA
engine KFD recommends for that xGMI link: one engine fills a link (two or four on the same link do not add
bandwidth, and more queues on one engine slow it), a kernel's doorbell does not start the queues of odd
engines, and KFD gives each engine only a few user queues (8 on MI355X) for every process on the GPU. There the
staging rows and the combine partial buffer are uncached: the engines read and write memory, not the L2 of
each of the 8 XCDs.

Capacity. A staging buffer holds ``capacity`` rows, by default 1.5x the mean rows per rank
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

from primus_turbo.pytorch.core.pyhip_runtime_wrapper import get_hip_runtime_lib
from primus_turbo.pytorch.core.symm_mem import SymmetricMemory

__all__ = [
    "ZeroEPPlaced",
    "ZeroEPPool",
    "ZeroEPRecv",
    "ZeroEPTransfer",
    "zero_ep_arch",
    "zero_ep_available",
    "zero_ep_grow_capacity",
    "zero_ep_overflow_check",
]

# Buffers added per growth step (one symmetric allocation each). The waits free the staging buffers, so
# two cover the next dispatch while a peer still copies out of the previous one.
_ROUTING_CHUNK = 4
_STAGING_CHUNK = 2


def _module():
    """``primus_turbo.pytorch._C.zero_ep``, None in a build without Zero (see setup.py's zero_arch)."""
    try:
        from primus_turbo.pytorch import _C
    except ImportError:
        return None
    return getattr(_C, "zero_ep", None)


def _device_arch() -> Optional[str]:
    if not torch.cuda.is_available():
        return None
    return torch.cuda.get_device_properties(torch.cuda.current_device()).gcnArchName.split(":")[0]


def zero_ep_available() -> bool:
    """Whether this build carries ZeroEP for the architecture of the current device (a build has it for
    one: gfx1250 when it targets gfx1250, else gfx950)."""
    arch = zero_ep_arch()
    return arch is not None and arch == _device_arch()


def zero_ep_arch() -> Optional[str]:
    """The architecture this build's ZeroEP is for ("gfx1250" or "gfx950"), None if it has none."""
    module = _module()
    return None if module is None else module.Engine.arch()


def default_num_queues() -> int:
    """gfx1250: 16 queues per rank (one per engine), or the queues of its lane if fewer; gfx950: one queue
    per peer link."""
    if zero_ep_arch() == "gfx950":
        return 1
    return min(16, _module().Engine.lane_queues())


@dataclass
class ZeroEPRecv:
    epoch: int
    # [group_offs[-1], hidden]: rows group_offs[x] .. group_offs[x + 1] belong to local expert x.
    x: torch.Tensor
    group_lens: torch.Tensor  # int64 [num_local_experts], on the device
    group_offs: torch.Tensor  # int64 [num_local_experts + 1], on the device


@dataclass
class ZeroEPPlaced:
    """The rows of a placed dispatch or replay here, where they land: the grouped GEMM's A."""

    epoch: int
    gen: int  # the staging buffer's generation, which its chunk words reach
    # [rows, hidden] view of the staging buffer: rows group_offs[x] .. group_offs[x + 1] belong to local
    # expert x; valid once their chunk words hold gen (or after placed_join).
    x: torch.Tensor
    chunk_words: torch.Tensor  # int64 [max_ranks * max_chunks * max_queues] of the staging buffer
    group_lens: torch.Tensor
    group_offs: torch.Tensor
    tiles: torch.Tensor  # int32 [max_tiles, 4]: the grouped GEMM's m-blocks (expert, row0, rows, chunk)
    info: torch.Tensor  # int32 [2]: m-blocks, rows


class _Layout:
    """A placed dispatch's layout here (placed_layout), and its join's row -> (source, token, k) map."""

    __slots__ = ("lens", "offs", "tiles", "info", "inv")

    def __init__(self, lens, offs, tiles, info):
        self.lens, self.offs, self.tiles, self.info = lens, offs, tiles, info
        self.inv: Optional[torch.Tensor] = None


class _Routing:
    """A dispatch's routing buffer, shared with its replays; released with the last of them."""

    __slots__ = ("buf", "gen", "epoch", "tokens", "refs", "waited", "rows", "layout")

    def __init__(self, buf: int, gen: int, epoch: int, tokens: int):
        self.buf, self.gen, self.epoch, self.tokens = buf, gen, epoch, tokens
        self.refs = 1
        self.waited = False
        self.rows = 0  # rows the dispatch delivered to this rank, known after its wait
        self.layout: Optional[_Layout] = None  # a placed dispatch's


class ZeroEPTransfer:
    """One dispatch or replay through a ``ZeroEPPool``: its epoch, its staging buffer and the routing it
    follows (its own for a dispatch, the dispatch's for a replay)."""

    __slots__ = (
        "pool",
        "epoch",
        "routing",
        "buf",
        "gen",
        "is_replay",
        "chunks",
        "src",
        "waited",
        "released",
        "staging_released",
        "__weakref__",
    )

    def __init__(
        self, pool, epoch: int, routing: _Routing, buf: int, gen: int, is_replay: bool, src, chunks: int = 0
    ):
        self.pool, self.epoch, self.routing = pool, epoch, routing
        self.buf, self.gen, self.is_replay = buf, gen, is_replay
        self.chunks = chunks  # > 0: a placed transfer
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
        num_queues: Optional[int] = None,
    ) -> "ZeroEPPool":
        """The process's pool for this group and shape, created on first use (collective).

        Every layer of the same shape on the group gets the same pool. ``recv_rows`` sets the capacity
        (rows per staging buffer) directly, else ``capacity_factor`` (see ``default_capacity``); a request
        for more than the existing pool's capacity grows it while it is idle."""
        world = group.size()
        num_queues = default_num_queues() if num_queues is None else num_queues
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
        num_queues: Optional[int] = None,
    ):
        """
        Args:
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
            raise RuntimeError("primus_turbo was built without ZeroEP (a gfx1250 or gfx950 build)")
        if module.Engine.arch() != _device_arch():
            raise RuntimeError(f"ZeroEP is built for {module.Engine.arch()}, the device is {_device_arch()}")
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
            num_queues = default_num_queues()
        self.num_queues = num_queues
        # gfx950: the staging rows and the partial buffer bypass the XCDs' L2s (the engines do).
        self._rows_uncached = module.Engine.rows_uncached()
        # gfx950 picks each link's SDMA engine from the KFD nodes of both ends.
        nodes = [None] * world
        dist.all_gather_object(nodes, module.Engine.kfd_node(), group=group)
        self._combine_bytes = 2 * world * max_tokens * (self.row_bytes + num_topk * 4)
        self._csymm = SymmetricMemory(
            group,
            self._combine_bytes,
            signal_pad_size=module.Engine.combine_ctrl_bytes(),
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
        self._routing_bytes = module.Engine.routing_buffer_bytes(world, num_experts, max_tokens, num_topk)
        self._signal_bytes = module.Engine.staging_signal_bytes()
        self.max_chunks, self.max_queues = module.Engine.max_chunks(), module.Engine.max_queues()
        self._chunk_offset = module.Engine.staging_chunk_offset()
        self._slots = None  # placed combines' slot buffers, allocated by the first
        self._counters: Optional[torch.Tensor] = None
        self._rchunks, self._rfree, self._rgen = [], [], []
        self._schunks, self._sfree, self._sgen = [], [], []
        self._epoch = 0  # last dispatch or replay
        self._seq = 0  # last combine
        # (transfer, seq, with prob gradients, a placed combine's y) between combine_post and combine_final
        self._posted = None
        self._live = 0  # transfers not released
        _ALL.append(weakref.ref(self))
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
            raise RuntimeError("ZeroEPPool destroyed")
        if t is not None:
            if t.pool is not self:
                raise RuntimeError("transfer of another pool")
            if t.released:
                raise RuntimeError(f"transfer of epoch {t.epoch} already released")

    def _check_chunks(self, chunks: int) -> None:
        if chunks == 0:
            return
        if not 1 <= chunks <= self.max_chunks:
            raise ValueError(f"chunks {chunks}: 1 .. {self.max_chunks}")
        if zero_ep_arch() != "gfx1250":
            raise RuntimeError("placed transfers need gfx1250")
        if self.row_bytes % 256:
            # a row sharing a cache line with the next chunk's first row would pull it in before it landed
            raise ValueError(f"placed transfers need rows of a multiple of 256 bytes, got {self.row_bytes}")

    def dispatch(
        self, x: torch.Tensor, topk_idx: torch.Tensor, probs: torch.Tensor, chunks: int = 0
    ) -> ZeroEPTransfer:
        """Queue the dispatch of x [T, hidden] by topk_idx [T, num_topk] (int64; -1 = no expert).

        probs (fp32 [T, num_topk]) are the combine weights. The copy engines and the wait read ``x``
        until the transfer's ``wait``: the transfer holds it until then, and nothing may write it in
        between. Hold the returned transfer until its replays and combines are done, then ``release``
        it. ``chunks`` > 0 (gfx1250): a placed dispatch, see ``placed_recv``.
        """
        self._check()
        self._check_chunks(chunks)
        if x.size(0) > self.max_tokens:
            raise ValueError(f"{x.size(0)} tokens > max_tokens {self.max_tokens}")
        r, p = self._take_routing(), self._take_staging()
        self._epoch += 1
        routing = _Routing(r, self._rgen[r], self._epoch, x.size(0))
        t = ZeroEPTransfer(self, self._epoch, routing, p, self._sgen[p], False, x, chunks)
        try:
            self._impl.dispatch(x, topk_idx, probs, t.epoch, r, routing.gen, p, t.gen, chunks)
        except Exception:
            self._epoch -= 1
            self._untake(self._rfree, self._rgen, r)
            self._untake(self._sfree, self._sgen, p)
            raise
        self._live += 1
        return t

    def replay(
        self, x: torch.Tensor, transfer: ZeroEPTransfer, chunks: int = 0, cu_local: bool = True
    ) -> ZeroEPTransfer:
        """Queue the rows of x [T, hidden] (T of the transfer's dispatch) to where that dispatch sent the
        same (token, k), in a new transfer. Any unreleased dispatch (or one of
        its replays, for the same routing) can be replayed. Nothing may write ``x`` before the new
        transfer's ``wait``. ``chunks`` > 0: a placed replay (``placed_recv``); with ``cu_local`` its rows
        from this rank to itself go by a CU copy on the stream instead of the copy engines, which pays when a
        GEMM is gated on the replay's delivery and costs stream time when nothing waits on it soon."""
        self._check(transfer)
        self._check_chunks(chunks)
        routing = transfer.routing
        if x.size(0) != routing.tokens:
            raise ValueError(f"replay of epoch {routing.epoch} needs {routing.tokens} rows, got {x.size(0)}")
        p = self._take_staging()
        self._epoch += 1
        g = ZeroEPTransfer(self, self._epoch, routing, p, self._sgen[p], True, x, chunks)
        try:
            self._impl.replay(x, g.epoch, routing.epoch, routing.buf, routing.gen, p, g.gen, chunks, cu_local)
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
        if transfer.chunks:
            raise RuntimeError(f"epoch {transfer.epoch} is placed: placed_recv / placed_join, not wait")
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

    # Placed transfers (gfx1250): every (token, k)'s row lands straight at its row of the layout above in
    # the staging buffer, which is the grouped GEMM's A as it stands; each chunk of local experts is
    # signalled as it lands. A placed dispatch's routing serves placed combines (and replays).

    @property
    def max_tiles(self) -> int:
        """m-blocks of the placed layout's tile table: enough for any dispatch of capacity rows."""
        return -(-self.capacity // 256) + self.num_local_experts

    def placed_recv(self, transfer: ZeroEPTransfer) -> ZeroEPPlaced:
        """The rows of a placed transfer, where they land. For a dispatch, first its layout: group_lens /
        offs and the grouped GEMM's m-blocks (blocks the host until the dispatch kernel has every rank's
        counts, without a stream sync); a replay's are its dispatch's (placed_recv of the dispatch
        first). The staging buffer stays the transfer's until ``placed_join`` (or ``release``)."""
        self._check(transfer)
        if not transfer.chunks:
            raise RuntimeError(f"placed_recv({transfer.epoch}): not a placed transfer")
        if transfer.staging_released:
            raise RuntimeError(f"placed_recv({transfer.epoch}) after its staging buffer was released")
        r = transfer.routing
        if r.layout is None:
            if transfer.is_replay:
                raise RuntimeError(f"placed_recv of a replay of epoch {r.epoch} before that dispatch's")
            lens = torch.empty(self.num_local_experts, dtype=torch.int64, device=self.device)
            offs = torch.empty(self.num_local_experts + 1, dtype=torch.int64, device=self.device)
            tiles = torch.empty(self.max_tiles, 4, dtype=torch.int32, device=self.device)
            info = torch.empty(2, dtype=torch.int32, device=self.device)
            self._impl.placed_layout(r.epoch, r.buf, r.gen, transfer.chunks, lens, offs, tiles, info)
            r.rows = self._impl.received_rows(r.epoch, r.buf, r.gen)
            r.layout = _Layout(lens, offs, tiles, info)
        symm = self._schunks[transfer.buf // _STAGING_CHUNK]
        j = transfer.buf % _STAGING_CHUNK
        rows = symm.get_buffer(
            self.rank,
            (self.capacity, self.hidden),
            self.dtype,
            storage_offset=j * self.capacity * self.hidden,
        )[: r.rows]
        words = symm.get_signal_pad(
            self.rank,
            (self.world * self.max_chunks * self.max_queues,),
            torch.int64,
            storage_offset=(j * self._signal_bytes + self._chunk_offset) // 8,
        )
        lay = r.layout
        return ZeroEPPlaced(
            transfer.epoch, transfer.gen, rows, words, lay.lens, lay.offs, lay.tiles, lay.info
        )

    def placed_join(self, transfer: ZeroEPTransfer, release_staging: bool = True) -> Optional[torch.Tensor]:
        """Make the stream wait until every row of a placed transfer landed (after the work that reads
        them, e.g. the grouped GEMM); then the transfer no longer holds its source rows and, with
        ``release_staging``, gives back its staging buffer (nothing may read ``placed_recv(...).x``
        after). For a dispatch returns its permuted probs (fp32 [rows]) and keeps the row -> (source,
        token, k) map the placed combines need."""
        self._check(transfer)
        if transfer.waited:
            raise RuntimeError(f"epoch {transfer.epoch} already joined")
        r = transfer.routing
        if not transfer.chunks or r.layout is None:
            raise RuntimeError(f"placed_join({transfer.epoch}) before its placed_recv")
        pp = inv = None
        if not transfer.is_replay:
            pp = torch.empty(self.capacity, dtype=torch.float32, device=self.device)
            inv = r.layout.inv = torch.empty(self.capacity, dtype=torch.int32, device=self.device)
        self._impl.placed_join(transfer.epoch, r.epoch, r.buf, r.gen, transfer.buf, transfer.gen, pp, inv)
        r.waited |= not transfer.is_replay
        transfer.src = None
        transfer.waited = True
        if release_staging:
            self._release_staging(transfer)
        return None if pp is None else pp[: r.rows]

    def release_staging(self, transfer: ZeroEPTransfer) -> None:
        """Give back a joined transfer's staging buffer (``placed_join(..., release_staging=False)``), on
        the stream of its last reader."""
        self._check(transfer)
        if not transfer.waited or transfer.staging_released:
            raise RuntimeError(f"release_staging({transfer.epoch}): not joined, or already released")
        self._release_staging(transfer)

    def placed_layout(self, transfer: ZeroEPTransfer):
        """(group_lens, group_offs, tiles, info) of the placed dispatch whose routing ``transfer`` follows
        (after that dispatch's ``placed_recv``): what the grouped GEMMs of its combines and replays run
        over once its staging buffer is gone."""
        self._check(transfer)
        lay = transfer.routing.layout
        if lay is None:
            raise RuntimeError(f"placed_layout({transfer.epoch}) before its dispatch's placed_recv")
        return lay.lens, lay.offs, lay.tiles, lay.info

    def placed_counters(self) -> torch.Tensor:
        """The m-block counters a placed combine's GEMM bumps (int64 [max_tiles]; each placed combine
        zeroes its own m-blocks' before the GEMM)."""
        if self._counters is None or self._counters.numel() < self.max_tiles:
            self._counters = torch.zeros(self.max_tiles, dtype=torch.int64, device=self.device)
        return self._counters

    def _slot_buffers(self) -> None:
        if self._slots is None:
            # every rank's: written by the engines, read by the final (uncached, as the combine buffers)
            self._slots = SymmetricMemory(
                self.group,
                2 * self.max_tokens * self.num_topk * self.row_bytes,
                signal_pad_size=0,
                uncached_buffer=True,
            )
            self._impl.set_slot_buffers(self._slots.buffer_ptrs)

    def placed_combine_post(
        self,
        y: torch.Tensor,
        transfer: ZeroEPTransfer,
        counters: Optional[torch.Tensor] = None,
        target: int = 0,
        grad_permuted_probs: Optional[torch.Tensor] = None,
    ) -> None:
        """First half of a placed combine over the routing of ``transfer`` (its placed dispatch joined):
        queue the copies of y (bf16 [rows, hidden], a row per row of the layout) to every (token, k)'s
        slot at its source, each m-block once ``counters[j]`` reaches ``target`` (counters from
        ``placed_counters``, zeroed here: the GEMM that writes y and bumps them runs after this);
        without counters y is complete. Rows of this rank's own tokens are not copied: the pool keeps y
        and the final reads them from it. With grad_permuted_probs (fp32, one per row) the final also
        returns grad_probs. No other combine of this pool may start before ``placed_combine_final``."""
        self._check(transfer)
        if self._posted is not None:
            raise RuntimeError(f"combine of epoch {self._posted[0].epoch} is not finished")
        r = transfer.routing
        if r.layout is None or r.layout.inv is None:
            raise RuntimeError(f"placed combine of epoch {transfer.epoch} before its dispatch's placed_join")
        self._slot_buffers()
        lay = r.layout
        self._impl.placed_combine_post(
            y,
            r.epoch,
            r.buf,
            r.gen,
            self._seq + 1,
            lay.tiles,
            lay.info,
            counters,
            target,
            lay.inv,
            grad_permuted_probs,
        )
        self._seq += 1
        self._posted = (transfer, self._seq, grad_permuted_probs is not None, y)

    def placed_combine_final(self, transfer: ZeroEPTransfer, weighted: bool = False):
        """Second half of a placed combine: out[t] = sum over k of w[t][k] * (expert output of (t, k))
        (bf16 [T, hidden]; w the dispatch's probs if ``weighted``, else 1), summed in fp32 in order of k;
        (out, grad_probs) with grad_permuted_probs at the post."""
        if self._posted is None or self._posted[0] is not transfer:
            raise RuntimeError(f"placed_combine_final({transfer.epoch}) without its placed_combine_post")
        _, seq, with_grad, y = self._posted
        self._posted = None
        r = transfer.routing
        out = torch.empty(r.tokens, self.hidden, dtype=self.dtype, device=self.device)
        grad_probs = (
            torch.empty(r.tokens, self.num_topk, dtype=torch.float32, device=self.device)
            if with_grad
            else None
        )
        self._impl.placed_combine_final(y, r.epoch, r.buf, r.gen, seq, out, weighted, grad_probs)
        return (out, grad_probs) if with_grad else out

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
        self._posted = (transfer, self._seq, grad_permuted_probs is not None, None)

    def combine_final(self, transfer: ZeroEPTransfer):
        """Second half of ``combine``: waits for every rank's partials and returns what ``combine``
        returns."""
        if self._posted is None or self._posted[0] is not transfer:
            raise RuntimeError(f"combine_final({transfer.epoch}) without its combine_post")
        _, seq, with_grad, _ = self._posted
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

    def release(self, *transfers: Optional[ZeroEPTransfer]) -> None:
        """Give back the transfers (a dispatch's routing buffer goes with its last replay), on the stream of
        their last replay or combine. Every rank releases the same transfers in the same order. A
        transfer not waited for still holds its staging buffer, which goes back here."""
        self._check()
        transfers = list(dict.fromkeys(t for t in transfers if t is not None and not t.released))
        for t in transfers:
            if t.pool is not self:
                raise RuntimeError("transfer of another pool")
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
        # Right after the wait, which copied the rows out; the routing stays until ``release``.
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
            "slot_bytes": self._slots.buffer_size if self._slots is not None else 0,
        }
        stats["total_bytes"] = (
            staging * len(self._sgen)
            + self._routing_bytes * len(self._rgen)
            + stats["combine_bytes"]
            + stats["slot_bytes"]
        )
        return stats

    def destroy(self) -> None:
        """Collective: free every buffer (outstanding transfers become invalid)."""
        if self._impl is None:
            return
        torch.cuda.synchronize()
        self.group.barrier()
        self._impl.destroy()
        self._impl = None
        for symm in [*self._rchunks, *self._schunks, self._csymm, *([self._slots] if self._slots else [])]:
            symm.destroy(barrier=True)
        self._rchunks, self._schunks, self._slots = [], [], None
        if self._part_mem is not None:
            get_hip_runtime_lib().hipFree(self._part_mem)
            self._part_mem = None
        for key, pool in list(_SHARED.items()):
            if pool is self:
                del _SHARED[key]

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
