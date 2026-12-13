###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""Zero* collective GEMMs for gfx1250 (MI455X) and gfx950 (MI355X), in HIP: the collective on the SDMA
copy engines, posted by the GPU; the GEMM on the HipKittens-derived tile of ``zero/csrc/gemm``.

Zero: neither a compute unit nor the host moves the collective's data. A small kernel ahead of the
GEMM on the current stream writes the SDMA packets into user-mode queues and rings their doorbells
(``zero/csrc/collective``):

    ``zero_ag_gemm``  ``all_gather(a) @ b.T``: each of ``chunks`` pieces of ``a`` goes to every peer's
                      bank, followed by a FENCE raising the flag ``(src, piece)`` that the GEMM tiles
                      on those rows wait for.
    ``zero_gemm_rs``  ``reduce_scatter(a @ b.T)``: each row chunk of the staged peer partials goes to
                      its peer's bank, held in the engine by a POLL_REGMEM until the GEMM's tiles have
                      bumped the chunk's counter by its tile count; the own tiles wait for the peers'
                      partials and add them.
    ``zero_a2a_gemm`` ``all_to_all(a) @ b.T`` (Ulysses attention out -> o_proj): each peer's row block
                      of ``a`` goes to that peer's bank in pieces, each raising a flag; a GEMM tile walks
                      K from its own columns on and waits for a peer's piece before its columns.
    ``zero_gemm_a2a`` ``all_to_all(a @ b.T)`` (Ulysses qkv_proj -> attention in): the GEMM stages the
                      peer columns in this rank's bank; once its tiles have bumped a row chunk's
                      counter, an engine raises the chunk's flag on every peer (no data), and each
                      receiver's own engines, held by a POLL_REGMEM on that flag, copy the piece from
                      the sender's bank straight into the output.

A join kernel after the GEMM waits until this rank's copies have completed, so the caller may reuse
``a`` and the output is complete once the stream moves on. On every rank, issue all calls on one
group in the same stream order. Set ``HSA_ENABLE_SDMA=0``: ROCr's own SDMA copies share the engines.

The FlyDSL backend (``primus_turbo.flydsl.fused_collective_gemm.gfx1250.zero_collective_gemm``) runs
its GEMM over the same workspace and pusher, so both backends may be mixed on one group.
"""

import functools
from typing import Optional, Sequence

import torch
import torch.distributed as dist

__all__ = [
    "default_a2a_gemm_chunks",
    "default_gemm_a2a_chunks",
    "default_rs_chunks",
    "default_wgrad_split",
    "gemm_tiles",
    "get_zero_pusher",
    "get_zero_workspace",
    "zero_a2a_gemm",
    "zero_ag_gemm",
    "zero_ag_gemm_group",
    "zero_collective_available",
    "zero_gemm",
    "zero_gemm_a2a",
    "zero_gemm_rs",
    "zero_gemm_rs_group",
    "zero_gemm_wgrad",
]

EB = 2  # bf16

# Heap layout, identical on every rank: [NUM_FLAG_REGIONS x FLAGS_PER_REGION int64 flags][bank 0][bank 1].
# Call e uses bank e & 1 and raises flags to e; waiters spin until flag >= e. A rank's call e cannot
# finish before every peer has produced its call-e data, so when a rank starts call e + 2 every peer
# has finished call e and bank e & 1 is free again. The flag of piece (src, c) is at
# src * MAX_CHUNKS + c whatever the call's chunk count: a peer one call ahead with another count must
# not raise the flag of a different piece than the one it sends.
FLAGS_PER_REGION = 1 << 15
NUM_FLAG_REGIONS = 6
FLAG_REGION_BYTES = FLAGS_PER_REGION * 8
FLAG_BYTES = NUM_FLAG_REGIONS * FLAG_REGION_BYTES
BANK_ALIGN = 1 << 16
AG_FLAG_REGION = 0
RS_FLAG_REGION = 1
AG_HEAD_FLAG_REGION = 2
A2A_GEMM_FLAG_REGION = 3
GEMM_A2A_FLAG_REGION = 4

WORKSPACE_NAME = "gfx1250_zero"
# SDMA queues per pusher, None: the architecture's default (gfx1250: 8, any queue reaching any peer;
# gfx950: one per peer, on the engine KFD recommends for the link to it).
DEFAULT_NUM_QUEUES = None
GFX1250_NUM_QUEUES = 8
MAX_CHUNKS = 64
MAX_RS_MULTI = 4  # zero_collective.h kMaxRsMulti: RS GEMMs per grouped launch


def _module():
    try:
        import primus_turbo.zero._C.collective as module
    except ImportError:
        return None
    return module


def _require_module():
    module = _module()
    if module is None:
        raise RuntimeError(
            "the Zero* collective GEMMs need primus_turbo.zero._C (zero/build.sh, gfx1250 or gfx950)"
        )
    return module


def zero_collective_available() -> bool:
    """Whether primus_turbo.zero._C is built (gfx1250 and gfx950 builds, or zero/build.sh)."""
    return _module() is not None


@functools.lru_cache(maxsize=None)
def _arch() -> str:
    """The architecture primus_turbo.zero._C is built for: "gfx1250" or "gfx950"."""
    return _require_module().arch()


@functools.lru_cache(maxsize=None)
def _max_copy_bytes() -> int:
    """The most bytes one SDMA COPY_LINEAR moves (gfx1250: 64 MiB, gfx950: 4 MiB)."""
    return _require_module().max_copy_bytes()


def _align(value: int, alignment: int) -> int:
    return (value + alignment - 1) // alignment * alignment


class ZeroWorkspace:
    """A group's symmetric heap for the Zero* GEMMs: the flag regions and two banks, zeroed at creation.
    The epochs live in the group's ``ZeroPusher``."""

    def __init__(self, group: dist.ProcessGroup, bank_bytes: int):
        from primus_turbo.pytorch.core.symm_mem import SymmetricMemory

        self.group = group
        self.rank = group.rank()
        self.num_ranks = group.size()
        self.bank_bytes = _align(bank_bytes, BANK_ALIGN)
        self.num_bytes = FLAG_BYTES + 2 * self.bank_bytes
        self.symm_mem = SymmetricMemory(group, self.num_bytes, signal_pad_size=0)
        self.heaps = list(self.symm_mem.buffer_ptrs)
        self.peer_ptrs = torch.tensor(self.heaps, dtype=torch.int64, device="cuda")
        # Every rank's KFD node, so that gfx950 can put the queues to each peer on that link's engine.
        self.kfd_nodes = None
        if _arch() == "gfx950":
            node = torch.tensor([_require_module().kfd_node(torch.cuda.current_device())], device="cuda")
            nodes = torch.empty(self.num_ranks, dtype=node.dtype, device="cuda")
            dist.all_gather_into_tensor(nodes, node, group=group)
            self.kfd_nodes = nodes.tolist()
        torch.cuda.synchronize()
        dist.barrier(group=group, device_ids=[torch.cuda.current_device()])

    def bank_addr(self, rank: int, epoch: int) -> int:
        return self.heaps[rank] + FLAG_BYTES + (epoch & 1) * self.bank_bytes

    def flag_addr(self, rank: int, region: int) -> int:
        return self.heaps[rank] + region * FLAG_REGION_BYTES

    def bank(self, epoch: int, rows: int, cols: int) -> torch.Tensor:
        """This rank's bank ``epoch & 1`` as a bf16 ``[rows, cols]`` tensor (a staging buffer peers read)."""
        return self.symm_mem.get_buffer(
            self.rank,
            (rows, cols),
            torch.bfloat16,
            storage_offset=(FLAG_BYTES + (epoch & 1) * self.bank_bytes) // EB,
        )

    def flags(self, rank: int, region: int) -> torch.Tensor:
        """Host view of one flag region of ``rank``'s heap (tests and diagnostics)."""
        return self.symm_mem.get_buffer(
            rank, (FLAGS_PER_REGION,), torch.int64, storage_offset=region * FLAGS_PER_REGION
        )

    def banks(self) -> torch.Tensor:
        """This rank's two banks as raw bytes (tests poison them)."""
        return self.symm_mem.get_buffer(
            self.rank, (2 * self.bank_bytes,), torch.uint8, storage_offset=FLAG_BYTES
        )

    def destroy(self) -> None:
        if self.symm_mem is not None:
            # peers may still read this heap until every rank is past its last Zero* call
            torch.cuda.synchronize()
            dist.barrier(group=self.group, device_ids=[torch.cuda.current_device()])
            self.symm_mem.destroy()
        self.symm_mem = None


_WORKSPACES: dict = {}


def get_zero_workspace(group: dist.ProcessGroup, bank_bytes: int) -> ZeroWorkspace:
    """The group's workspace, regrown (collectively, outside graph capture) when a bank is too small."""
    ws: Optional[ZeroWorkspace] = _WORKSPACES.get(group.group_name)
    if ws is not None and ws.bank_bytes >= bank_bytes:
        return ws
    if torch.cuda.is_current_stream_capturing():
        raise RuntimeError(
            f"the Zero* GEMM workspace needs {bank_bytes} bytes per bank but has "
            f"{0 if ws is None else ws.bank_bytes}; run one eager step before CUDA graph capture"
        )
    old = ws
    # grow geometrically; allocate before freeing, since a heap that reuses just-freed memory cannot
    # be exported over IPC
    ws = ZeroWorkspace(group, max(bank_bytes, 0 if old is None else 2 * old.bank_bytes))
    if old is not None:
        old.destroy()
    _WORKSPACES[group.group_name] = ws
    return ws


class ZeroPusher:
    """A group's device-issued SDMA pushes over its Zero* workspace, with the call epochs (a new workspace
    restarts them at 1). Every peer piece of a call lands in the peer's bank ``epoch & 1`` and raises
    its flag to the epoch."""

    def __init__(self, ws: ZeroWorkspace, num_queues: int):
        self.ws = ws
        self.rank, self.num_ranks = ws.rank, ws.num_ranks
        self.heaps = ws.heaps
        self.peers = [(self.rank + i) % self.num_ranks for i in range(1, self.num_ranks)]
        self.epoch = 0
        self.num_queues = num_queues
        self.poster = self._poster(f"zero_collective/{ws.group.group_name}", 0)
        # The pulls of zero_gemm_a2a, on engines of their own: their polls wait for the peers and must
        # not hold the signals queued behind them. Created on first use.
        self._recv_poster = None
        self._recv_posted = False
        # gfx950: the copies of what the peers pushed into this rank's bank, out of it (zero_gemm_a2a),
        # on engines that are no peer's link engine. Created on first use.
        self._local_poster = None
        self._local_posted = False
        self._notify_deferred = False
        # chunks -> [counters, total]: the int64 [chunks] tile counters a GEMM of that many chunks
        # bumps and the engines poll, and the host's running total of every bump queued on each (the
        # POLL target, one for all chunks of a call). Each chunk count has its own set, so the
        # counters of a set grow in step whatever chunk counts the calls in between used.
        self._counters: dict = {}

    def _engines(self):
        """gfx950: (the even engine KFD recommends for the link to each peer, the number of even engines,
        the even engines that are no peer's link engine, engine 0 last)."""
        module = _require_module()
        nodes = self.ws.kfd_nodes
        even = module.num_engines(nodes[self.rank]) // 2  # engines 0, 2, .., 2 (even - 1)
        links = []
        for p in self.peers:
            engine = module.link_engine(nodes[self.rank], nodes[p])
            links.append(engine if engine >= 0 else 0)  # no link (same GPU): the PCIe engine 0
        free = [e for e in range(2, 2 * even, 2) if e not in links] + ([0] if 0 not in links else [])
        return links, even, free

    def _poster(self, owner: str, first_engine: int):
        """A poster of ``num_queues`` queues. gfx1250: queue i on engine (first_engine + i) % 16, any queue
        reaching any peer. gfx950: queue i (i < P, P peers) on the even engine KFD recommends for the link
        to peer i; a push's piece (j, c) goes to queue (c P + j) % num_queues, so with the default
        num_queues = P every piece travels on its own link's engine. More queues (any engine reaches any
        peer): queue i on the even engine r steps after peer i % P's, r = i // P, as KFD gives an engine
        only 8 user queues for all the processes on the GPU."""
        module = _require_module()
        if _arch() != "gfx950":
            return module.Poster(owner, self.num_queues, first_engine)
        if not self.peers:
            return None
        P = len(self.peers)
        links, even, _ = self._engines()
        engines = [2 * ((links[i % P] // 2 + i // P) % even) for i in range(self.num_queues)]
        return module.Poster(owner, engines)

    def bank_addr(self, rank: int, epoch: int) -> int:
        return self.ws.bank_addr(rank, epoch)

    def flag_addr(self, rank: int, region: int) -> int:
        return self.ws.flag_addr(rank, region)

    def begin(self) -> int:
        self.epoch += 1
        return self.epoch

    def counters(self, chunks: int, slot: int = 0) -> torch.Tensor:
        """The tile counters a GEMM of ``chunks`` row chunks bumps (one per chunk); ``slot``: a set of its
        own, for each of several GEMMs of one call."""
        assert 1 <= chunks <= MAX_CHUNKS
        key = (chunks, slot)
        entry = self._counters.get(key)
        if entry is None:
            entry = self._counters[key] = [torch.zeros(chunks, dtype=torch.int64, device="cuda"), 0]
        return entry[0]

    def _gate(self, chunks: int, counter_add: int, slot: int = 0):
        """(counters, target) of a push whose piece ``c`` waits until ``counters(chunks, slot)[c]`` has grown
        by ``counter_add``; (0, 0) for none."""
        if not counter_add:
            return 0, 0
        self.counters(chunks, slot)
        entry = self._counters[(chunks, slot)]
        # the engines compare the counter's low dword; restart the set before it wraps (the
        # previous call's copies, which poll the old set, are joined on this stream)
        if entry[1] + counter_add >= 1 << 32:
            entry[:] = [torch.zeros(chunks, dtype=torch.int64, device="cuda"), 0]
        entry[1] += counter_add
        return entry[0].data_ptr(), entry[1]

    def push(
        self,
        src: int,
        src_peer_stride: int,
        chunk_bytes: int,
        chunks: int,
        dst_off: int,
        region: int,
        counter_add: int = 0,
        srcs: Optional[Sequence[int]] = None,
        blocks: int = 0,
        order_rot: Optional[Sequence[int]] = None,
        dst_offs: Optional[Sequence[int]] = None,
        defer: bool = False,
        flag_chunk: int = 0,
        chain: bool = False,
        counter_slot: int = 0,
    ) -> None:
        """Post, on the current stream, ``chunks`` pieces of ``chunk_bytes`` to every peer: piece ``c`` for
        peer ``j`` (rank + 1 + j) from ``src + j * src_peer_stride + c * chunk_bytes`` (``srcs[j] + c *
        chunk_bytes`` if given) to the peer's bank at ``dst_off + c * chunk_bytes``, then the epoch into the
        peer's flag ``rank * MAX_CHUNKS + c`` of ``region``. ``counter_add`` > 0: piece ``c`` waits until
        ``counters(chunks)[c]`` has grown by that much, which the GEMM after this post must do for every
        chunk. ``blocks`` > 0: piece ``c`` is instead blocks ``[ceil(c * blocks / chunks), ceil((c + 1) *
        blocks / chunks))`` of ``chunk_bytes`` each. ``order_rot``: every piece of peer ``j`` on queue
        ``j`` in the order of the receiver's staggered tiles (``Push::per_link``). ``dst_offs``: peer ``j``'s
        pieces at ``dst_offs[j]`` of its bank instead of ``dst_off``. ``defer``: launched together with the
        next ``pull`` (one kernel for both posts). ``flag_chunk``: piece ``c``'s flag is
        ``rank * MAX_CHUNKS + flag_chunk + c`` (several pushes of one call in one region). ``chain``: one
        of a call's pushes after its first; its post does not wait for the call's earlier pushes (their
        pieces may poll counters that GEMMs later on the stream bump). ``counter_slot``: the counter set
        (``counters(chunks, counter_slot)``)."""
        assert 1 <= chunks <= MAX_CHUNKS
        if not self.peers:
            return
        if srcs is None:
            srcs = [src + j * src_peer_stride for j in range(len(self.peers))]
        counters, target = self._gate(chunks, counter_add, counter_slot)
        self.poster.post_pieces(
            chunks,
            chunk_bytes,
            list(srcs),
            [
                self.bank_addr(p, self.epoch) + (dst_offs[j] if dst_offs is not None else dst_off)
                for j, p in enumerate(self.peers)
            ],
            [self.flag_addr(p, region) + (self.rank * MAX_CHUNKS + flag_chunk) * 8 for p in self.peers],
            [counters] * len(self.peers),
            target,
            False,
            self.epoch,
            blocks,
            list(order_rot or []),
            defer=defer,
            chain=chain,
        )
        self._notify_deferred = defer

    def notify(self, chunks: int, region: int, counter_add: int = 0, defer: bool = False) -> None:
        """Post, on the current stream, a signal per piece ``c`` and peer: the epoch into the peer's flag
        ``rank * MAX_CHUNKS + c`` of ``region``, once ``counters(chunks)[c]`` has grown by
        ``counter_add`` (> 0; the GEMM after this post must do so for every chunk), else at once.
        ``defer``: launched together with the next ``pull`` (one kernel for both posts)."""
        assert 1 <= chunks <= MAX_CHUNKS
        if not self.peers:
            return
        counters, target = self._gate(chunks, counter_add)
        n = len(self.peers)
        self.poster.post_pieces(
            chunks,
            0,
            [0] * n,
            [0] * n,
            [self.flag_addr(p, region) + self.rank * MAX_CHUNKS * 8 for p in self.peers],
            [counters] * n,
            target,
            False,
            self.epoch,
            defer=defer,
        )
        self._notify_deferred = defer

    def pull(
        self,
        chunk_bytes: int,
        chunks: int,
        srcs: Sequence[int],
        dsts: Sequence[int],
        region: int,
        local: bool = False,
    ):
        """Post, on the current stream and engines of their own, ``chunks`` copies of ``chunk_bytes`` per
        peer ``j``: piece ``c`` from ``srcs[j] + c * chunk_bytes`` (the peer's heap) to ``dsts[j] + c *
        chunk_bytes``, held until this rank's flag ``peer * MAX_CHUNKS + c`` of ``region`` has reached
        this call's epoch. ``local`` (gfx950): the sources are this rank's bank, where the peers pushed
        the pieces; the copies run on engines that are no peer's link engine (those push), peer ``j``'s
        on queue ``j``."""
        assert 1 <= chunks <= MAX_CHUNKS
        if not self.peers:
            return
        if local and _arch() == "gfx950":
            if self._local_poster is None:
                links, _, free = self._engines()
                engines = [free[j] if j < len(free) else links[j] for j in range(len(self.peers))]
                self._local_poster = _require_module().Poster(
                    f"zero_collective_local/{self.ws.group.group_name}", engines
                )
            poster = self._local_poster
            self._local_posted = True
        else:
            if self._recv_poster is None:
                self._recv_poster = self._poster(
                    f"zero_collective_recv/{self.ws.group.group_name}", self.num_queues % 16
                )
            poster = self._recv_poster
            self._recv_posted = True
        poster.post_pieces(
            chunks,
            chunk_bytes,
            list(srcs),
            list(dsts),
            [0] * len(self.peers),
            [self.flag_addr(self.rank, region) + p * MAX_CHUNKS * 8 for p in self.peers],
            self.epoch,
            True,
            self.epoch,
            pair=self.poster if self._notify_deferred else None,
        )
        self._notify_deferred = False

    def join(self) -> None:
        """The current stream waits until every copy of the latest push (and receive) has completed."""
        if self.peers:
            self.poster.join()
        if self._recv_posted:
            self._recv_poster.join()
            self._recv_posted = False
        if self._local_posted:
            self._local_poster.join()
            self._local_posted = False

    def destroy(self) -> None:
        if self.poster is not None:
            self.poster.destroy()
        if self._recv_poster is not None:
            self._recv_poster.destroy()
        if self._local_poster is not None:
            self._local_poster.destroy()


_PUSHERS: dict = {}


def default_num_queues(num_ranks: int) -> int:
    """The SDMA queues of a pusher on this architecture: gfx1250 8, gfx950 one per peer."""
    return max(1, num_ranks - 1) if _arch() == "gfx950" else GFX1250_NUM_QUEUES


def get_zero_pusher(group, bank_bytes: int, num_queues: Optional[int] = DEFAULT_NUM_QUEUES) -> ZeroPusher:
    if num_queues is None:
        num_queues = default_num_queues(group.size())
    ws = get_zero_workspace(group, bank_bytes)
    old = _PUSHERS.get(group.group_name)
    if old is not None and old.ws is ws and old.num_queues == num_queues:
        return old
    pusher = ZeroPusher(ws, num_queues)
    # Same heap, new queue count: keep the epoch and counter totals. A reset would make the GEMM
    # see the previous call's flags (still >= the new epoch) and consume a stale bank.
    if old is not None and old.ws is ws:
        pusher.epoch = old.epoch
        pusher._counters = old._counters
        old.destroy()
    _PUSHERS[group.group_name] = pusher
    return pusher


# ---- the GEMMs ----


def gemm_tiles() -> list:
    """``(tile_m, tile_n, tile_k, warps_m, warps_n)`` of each compiled tile, the default first."""
    return [tuple(t) for t in _require_module().gemm_tiles()]


def _tile(tile: Optional[Sequence[int]], group_m: int) -> list:
    tile = tuple(tile) if tile is not None else gemm_tiles()[0]
    assert len(tile) == 5, f"tile is (tile_m, tile_n, tile_k, warps_m, warps_n), got {tile}"
    return [*tile, group_m]


@functools.lru_cache(maxsize=None)
def _device_cus(device: int) -> int:
    return torch.cuda.get_device_properties(device).multi_processor_count


def _num_cus() -> int:
    return _device_cus(torch.cuda.current_device())


def _check_operands(a: torch.Tensor, b: torch.Tensor):
    assert a.dtype == b.dtype == torch.bfloat16, f"bf16 operands expected, got {a.dtype} and {b.dtype}"
    assert a.dim() == b.dim() == 2 and a.shape[1] == b.shape[1], f"a {tuple(a.shape)}, b {tuple(b.shape)}"
    return a.contiguous(), b.contiguous()


def zero_gemm(
    a: torch.Tensor,
    b: torch.Tensor,
    *,
    out: Optional[torch.Tensor] = None,
    tile: Optional[Sequence[int]] = None,
    group_m: int = 16,
) -> torch.Tensor:
    """``a @ b.T`` on the Zero* GEMM tile alone (tests and the tile benchmark): ``a`` ``[M, K]``, ``b``
    ``[N, K]``, bf16; ``M`` a multiple of ``tile_m``, ``K`` of 8, ``N`` even."""
    a, b = _check_operands(a, b)
    if out is None:
        out = torch.empty(a.shape[0], b.shape[0], dtype=a.dtype, device=a.device)
    _require_module().gemm(a, b, out, _tile(tile, group_m))
    return out


def default_wgrad_split(M: int, N: int, K: int) -> int:
    """K slices of ``zero_gemm_wgrad`` for ``dw [M, N]`` over ``K`` rows: the waves of (tile, slice)
    workgroups times the K steps (64 rows) of a slice, plus the fp32 partials every slice writes and the last
    one reads back, ~0.12 K steps per tile and slice (fitted on MI355X, K 8192 and 32768); ties go to fewer
    slices."""
    tiles, steps, cus = (M // 256) * (N // 256), K // 64, _num_cus()
    best, best_cost = 1, None
    for s in range(1, min(steps, 16) + 1):
        cost = -(-tiles * s // cus) * -(-steps // s) + (0 if s == 1 else 0.12 * tiles * s)
        if best_cost is None or cost < best_cost:
            best, best_cost = s, cost
    return best


_WGRAD_WS: dict = {}


def _wgrad_workspace(split: int, tiles: int, device: torch.device):
    """(fp32 partials of split * tiles tiles, int64 counters of tiles tiles) of ``device``, grown on demand;
    the launches leave the counters zero. One stream at a time per device."""
    ws, counters = _WGRAD_WS.get(device, (None, None))
    if ws is None or ws.numel() < split * tiles * 65536:
        ws = torch.empty(split * tiles * 65536, dtype=torch.float32, device=device)
    if counters is None or counters.numel() < tiles:
        counters = torch.zeros(tiles, dtype=torch.int64, device=device)
    _WGRAD_WS[device] = (ws, counters)
    return ws, counters


def zero_gemm_wgrad(
    a,
    b: torch.Tensor,
    *,
    out: Optional[torch.Tensor] = None,
    split_k: Optional[int] = None,
    arrival: Optional[Sequence[int]] = None,
    seg_range: Optional[Sequence[int]] = None,
) -> torch.Tensor:
    """The weight gradient ``a.T @ b`` on the Zero* HIP GEMM (gfx950): ``a`` ``[K, M]``, ``b`` ``[K, N]``
    bf16 with unit column stride (K the tokens; slices of wider activations are fine), ``M`` and ``N``
    multiples of 256, ``K`` of 64. ``a`` may also be a list of segments of the same shape and strides
    (columns side by side, each a multiple of 256 wide), e.g. an exchanged operand that lives in several
    buffers. ``split_k`` K slices (None: ``default_wgrad_split``), summed in a fixed order
    (deterministic). Segments only: ``seg_range=(first, count)`` computes the rows of segments ``first``,
    ``first + 1``, ... (mod their number), ``count`` of them, in that order (None: all, from 0);
    ``arrival=(flags, epoch, chunks, chunk_unit, own_seg)``: the segments other than ``own_seg`` are still
    arriving in ``chunks`` pieces of whole ``chunk_unit``-row blocks of K, piece ``c`` of segment ``s``
    complete once flag ``s * MAX_CHUNKS + c`` (8-byte words from ``flags``) reaches ``epoch``; their tiles
    wait for each piece before loading it."""
    segs = list(a) if isinstance(a, (list, tuple)) else None
    if segs is not None:
        a = segs[0]
        assert all(t.shape == a.shape and t.stride() == a.stride() for t in segs), "unequal segments"
    assert a.dim() == 2 and b.dim() == 2 and a.shape[0] == b.shape[0], f"a {a.shape}, b {b.shape}"
    K, M, N = a.shape[0], a.shape[1] * (len(segs) if segs else 1), b.shape[1]
    if out is None:
        out = torch.empty(M, N, dtype=a.dtype, device=a.device)
    assert (arrival is None and seg_range is None) or segs is not None, "arrival / seg_range need segments"
    rows = M if seg_range is None else a.shape[1] * seg_range[1]
    split = default_wgrad_split(rows, N, K) if split_k is None else split_k
    ws = counters = None
    if split > 1:
        ws, counters = _wgrad_workspace(split, (M // 256) * (N // 256), a.device)
    _require_module().gemm_wgrad(
        a,
        b,
        out,
        split,
        ws,
        counters,
        [t.data_ptr() for t in segs] if segs else [],
        list(arrival or []),
        list(seg_range or []),
    )
    return out


def default_rs_chunks(M: int, K: int, tile_m: int = 256) -> int:
    """Copies per peer of ``zero_gemm_rs``: one per 2048 rows (at least 2) when ``K`` (per rank) is at
    least 2048, else 2 (``gemm_rs_sdma``'s rule), lowered until ``M`` splits into whole ``tile_m``
    blocks per chunk."""
    chunks = max(2, M // 2048) if K >= 2048 else 2
    chunks = min(chunks, MAX_CHUNKS)
    while chunks > 1 and M % (chunks * tile_m):
        chunks -= 1
    return chunks


def _fit_chunks(chunks: int, M: int, tile_m: int) -> int:
    chunks = min(chunks, MAX_CHUNKS)
    while chunks > 1 and M % (chunks * tile_m):
        chunks -= 1
    return chunks


def _a2a_gemm_stagger_chunks(M: int, N: int, K: int, tile: Sequence[int], num_ranks: int) -> int:
    """``(num_ranks - 1) * waves`` when the staggered schedule pays, else 0. A wave's tiles start
    together, so each wave gets its own round of ``num_ranks - 1`` need-ordered pieces per link; beyond
    two waves the start-up wait it removes is amortised and the serial pieces only cost. A wave's tiles
    then read up to ``num_ranks - 1`` peers' ``[N, K]`` weight segments at once, which stops paying
    above 32 MiB per segment.

    gfx950 (``_a2a_gemm_stagger_chunks_gfx950``): the smallest multiple of ``num_ranks - 1`` from
    ``(num_ranks - 1) * waves`` on whose pieces fit one COPY_LINEAR."""
    if _arch() == "gfx950":
        return _a2a_gemm_stagger_chunks_gfx950(M, N, K, tile, num_ranks)
    if num_ranks <= 2 or N * K * EB > 32 << 20:
        return 0
    blocks = M // tile[0]
    tiles = blocks * -(-N // tile[1])
    waves = -(-tiles // _num_cus())
    chunks = (num_ranks - 1) * waves
    if (
        waves > 2
        or chunks > min(blocks, MAX_CHUNKS)
        or -(-blocks // chunks) * tile[0] * K * EB > _max_copy_bytes()
    ):
        return 0
    return chunks


def _a2a_gemm_stagger_chunks_gfx950(M: int, N: int, K: int, tile: Sequence[int], num_ranks: int) -> int:
    """gfx950's staggered chunks: a COPY_LINEAR moves at most 4 MiB there, so ``(num_ranks - 1) * waves``
    uneven pieces often do not fit one (the rule above then gave up and the op took 8 pieces in a
    single order: the last pieces of every peer land together at the end, and the last chunk's tiles
    still have ``(R - 1) / R`` of their K to do). Take the smallest multiple of ``num_ranks - 1`` from
    there whose pieces fit, at any number of waves and segment size. On the Ulysses fwd o_proj shapes (4
    ranks) that was the best of 6 .. 24 staggered and 8 plain for all seven: op -2 .. -15%."""
    if num_ranks <= 2:
        return 0
    blocks = M // tile[0]
    waves = -(-blocks * -(-N // tile[1]) // _num_cus())
    chunks = (num_ranks - 1) * waves
    while chunks <= min(blocks, MAX_CHUNKS):
        if blocks % chunks == 0 or -(-blocks // chunks) * tile[0] * K * EB <= _max_copy_bytes():
            return chunks
        chunks += num_ranks - 1
    return 0


def default_a2a_gemm_chunks(M: int, N: int, K: int, tile: Sequence[int], num_ranks: int) -> int:
    """Pieces per peer of ``zero_a2a_gemm`` (``K`` per rank): ``num_ranks - 1`` per wave of tiles,
    staggered, when that pays (``_a2a_gemm_stagger_chunks``), else 8 (lowered until ``M`` splits into
    whole ``tile_m`` blocks per chunk) so the first wave starts on an early piece."""
    return _a2a_gemm_stagger_chunks(M, N, K, tile, num_ranks) or _fit_chunks(8, M, tile[0])


# zero_gemm_a2a's chunk-0 split pays when the exchange (an [M, N] block per link, ~48 GB/s with the
# local copy, as measured on gfx950) is at least 1.5 x the op's compute (2 M R N K flops, plus a wgrad
# in the op, at ~1.4 PFLOP/s): on the Ulysses fwd QKV shapes (4 ranks) that picked the four that
# gained (-1.6 .. -4.5%) and none of the three that lost (+0.5 .. +3.9%); with the bwd o_proj wgrad in
# the op none.
_GEMM_A2A_LINK_BYTES_PER_S = 48e9
_GEMM_A2A_GEMM_FLOPS_PER_S = 1.4e15


def _gemm_a2a_split_pays(M: int, N: int, K: int, R: int, wgrad=None) -> bool:
    """The exchange at least 1.5 x the op's compute: the GEMM, and the wgrad that follows it in the op
    (``dw = wa.T @ wb``), whose time the GEMM's extra half tile would delay."""
    exchange = M * N * EB / _GEMM_A2A_LINK_BYTES_PER_S
    flops = 2 * M * R * N * K
    if wgrad is not None:
        wa, wb = wgrad[0], wgrad[1]
        flops += 2 * wa.shape[0] * wa.shape[1] * wb.shape[1]
    return exchange >= 1.5 * flops / _GEMM_A2A_GEMM_FLOPS_PER_S


_SPLIT0_WS: dict = {}


def _split0_workspace(tiles: int, device: torch.device):
    """(fp32 partials of two halves of ``tiles`` tiles, int64 counters of ``tiles``) for zero_gemm_a2a's
    chunk-0 split, grown on demand; the launches leave the counters zero. One stream at a time."""
    ws, counters = _SPLIT0_WS.get(device, (None, None))
    if ws is None or ws.numel() < 2 * tiles * 65536:
        ws = torch.empty(2 * tiles * 65536, dtype=torch.float32, device=device)
    if counters is None or counters.numel() < tiles:
        counters = torch.zeros(tiles, dtype=torch.int64, device=device)
    _SPLIT0_WS[device] = (ws, counters)
    return ws, counters


def default_gemm_a2a_chunks(M: int, tile_m: int = 256) -> int:
    """Copies per peer of ``zero_gemm_a2a``: 4 (gfx950: 8), lowered until ``M`` splits into whole ``tile_m``
    blocks per chunk. gfx950 pushes and then copies each chunk out of the receiver's bank, so the op ends
    one chunk's local copy after the last piece lands: 8 chunks halve that tail for ~5 us more per piece
    (fwd QKV, 4 ranks: op geomean 905 -> 842 us against 4 chunks)."""
    return _fit_chunks(8 if _arch() == "gfx950" else 4, M, tile_m)


def zero_ag_gemm(
    a: torch.Tensor,
    b: torch.Tensor,
    group: dist.ProcessGroup,
    *,
    out: Optional[torch.Tensor] = None,
    chunks: int = 2,
    num_queues: Optional[int] = DEFAULT_NUM_QUEUES,
    tile: Optional[Sequence[int]] = None,
    group_m: int = 16,
    seg_swizzle: int = -1,
    parts: str = "all",
) -> torch.Tensor:
    """``all_gather(a) @ b.T`` over ``group``: ``a`` ``[M, K]`` per rank, ``b`` ``[N, K]``, the result
    ``[R * M, N]`` in rank-major row order. ``chunks`` pieces per peer (``M`` a multiple of
    ``chunks * tile_m``) over ``num_queues`` SDMA queues. ``seg_swizzle`` (-1: when ``N <= 8192``) keeps
    each GROUP_M super-tile inside one arrival segment.

    ``parts`` splits the op for benchmarks: ``"gemm"`` runs the GEMM alone with no tile waiting (peer
    rows are whatever the bank holds), ``"comm"`` only the pushes; either leaves ``out`` wrong."""
    assert parts in ("all", "gemm", "comm")
    a, b = _check_operands(a, b)
    (M, K), N = a.shape, b.shape[0]
    R, rank = group.size(), group.rank()
    tile = _tile(tile, group_m)
    assert M % (chunks * tile[0]) == 0, f"M={M} must be a multiple of chunks * tile_m = {chunks * tile[0]}"
    assert 1 <= chunks <= MAX_CHUNKS and R * MAX_CHUNKS <= FLAGS_PER_REGION
    if out is None:
        out = torch.empty(R * M, N, dtype=a.dtype, device=a.device)

    pusher = get_zero_pusher(group, R * M * K * EB, num_queues)
    epoch = pusher.begin() if parts != "gemm" else pusher.epoch
    if parts != "gemm":
        pusher.push(a.data_ptr(), 0, M // chunks * K * EB, chunks, rank * M * K * EB, AG_FLAG_REGION)
    if parts != "comm":
        _require_module().ag_gemm(
            a,
            b,
            out,
            pusher.bank_addr(rank, epoch),
            pusher.flag_addr(rank, AG_FLAG_REGION),
            epoch if parts == "all" else 0,
            R,
            rank,
            chunks,
            bool(N <= 8192 if seg_swizzle < 0 else seg_swizzle),
            tile,
        )
    if parts != "gemm":
        pusher.join()
    return out


def zero_ag_gemm_group(
    ops: Sequence[Sequence[Optional[torch.Tensor]]],
    group: dist.ProcessGroup,
    *,
    chunks: int = 2,
    num_queues: Optional[int] = DEFAULT_NUM_QUEUES,
    tile: Optional[Sequence[int]] = None,
    group_m: int = 16,
    seg_swizzle: int = -1,
    parts: str = "all",
    by_size: bool = True,
) -> list:
    """Several ``zero_ag_gemm`` over ``group`` as one op: ``ops`` a list of ``(a, b)`` or ``(a, b, out)``,
    each ``out = all_gather(a) @ b.T`` (e.g. the MLA q and kv up-projections of the gathered latents);
    returns the outputs in the order of ``ops``. Every op's pushes go out first, one after the other on
    each link (a push's post does not wait for the previous push's copies), then the GEMMs in the same
    order, so the later ops' rows arrive while the earlier GEMMs run. ``by_size`` takes the ops with the
    fewest bytes to gather first (MLA, 4 x MI355X: kv then q 826 us, q then kv 943, two zero_ag_gemm 963),
    else in the order given. One epoch: each op's rows at its own offset of the bank, its flags after the
    earlier ops' chunks (``len(ops) * chunks <= MAX_CHUNKS``). ``parts`` as ``zero_ag_gemm``."""
    assert parts in ("all", "gemm", "comm")
    R, rank = group.size(), group.rank()
    tile = _tile(tile, group_m)
    assert 1 <= chunks and len(ops) * chunks <= MAX_CHUNKS, f"{len(ops)} ops of {chunks} chunks"
    order = list(range(len(ops)))
    if by_size:
        order.sort(key=lambda i: ops[i][0].shape[0] * ops[i][0].shape[1])
    entries, bank_bytes = [], 0
    for op in (ops[i] for i in order):
        a, b = _check_operands(op[0], op[1])
        (M, K), N = a.shape, b.shape[0]
        assert (
            M % (chunks * tile[0]) == 0
        ), f"M={M} must be a multiple of chunks * tile_m = {chunks * tile[0]}"
        out = (
            op[2]
            if len(op) > 2 and op[2] is not None
            else torch.empty(R * M, N, dtype=a.dtype, device=a.device)
        )
        entries.append((a, b, out, M, N, K, bank_bytes, len(entries) * chunks))
        bank_bytes += _align(R * M * K * EB, 256)
    pusher = get_zero_pusher(group, bank_bytes, num_queues)
    epoch = pusher.begin() if parts != "gemm" else pusher.epoch
    if parts != "gemm":
        for i, (a, b, out, M, N, K, off, base) in enumerate(entries):
            pusher.push(
                a.data_ptr(),
                0,
                M // chunks * K * EB,
                chunks,
                off + rank * M * K * EB,
                AG_FLAG_REGION,
                flag_chunk=base,
                chain=i > 0,
            )
    if parts != "comm":
        for a, b, out, M, N, K, off, base in entries:
            _require_module().ag_gemm(
                a,
                b,
                out,
                pusher.bank_addr(rank, epoch) + off,
                pusher.flag_addr(rank, AG_FLAG_REGION) + base * 8,
                epoch if parts == "all" else 0,
                R,
                rank,
                chunks,
                bool(N <= 8192 if seg_swizzle < 0 else seg_swizzle),
                tile,
            )
    if parts != "gemm":
        pusher.join()
    outs = [None] * len(ops)
    for i, e in zip(order, entries):
        outs[i] = e[2]
    return outs


def zero_gemm_rs(
    a: torch.Tensor,
    b: torch.Tensor,
    group: dist.ProcessGroup,
    *,
    out: Optional[torch.Tensor] = None,
    chunks: Optional[int] = None,
    num_queues: Optional[int] = DEFAULT_NUM_QUEUES,
    tile: Optional[Sequence[int]] = None,
    group_m: int = 16,
    parts: str = "all",
    wgrad: Optional[Sequence[torch.Tensor]] = None,
) -> torch.Tensor:
    """``reduce_scatter(a @ b.T)`` over ``group``: ``a`` ``[R * M, K]``, ``b`` ``[N, K]``, the result this
    rank's ``[M, N]`` rows of the sum. ``chunks`` copies per peer (``M`` a multiple of
    ``chunks * tile_m``; None picks ``default_rs_chunks``), each started by its engine as soon as the
    GEMM has finished that row chunk of every peer.

    ``parts`` splits the op for benchmarks: ``"gemm"`` runs the GEMM alone with no waiting or counting
    (the received partials are whatever the bank holds), ``"comm"`` only the copies, not gated on the
    GEMM; either leaves ``out`` wrong.

    ``wgrad=(wa, wb, dw)`` (gfx950) also computes the weight gradient ``dw = wa.T @ wb``
    (``zero_gemm_wgrad``) in the op, between the tiles of the peers' rows, whose partials go out, and the
    own tiles, which wait for the peers' partials: it runs while the copies are in flight."""
    assert parts in ("all", "gemm", "comm")
    a, b = _check_operands(a, b)
    (rows, K), N = a.shape, b.shape[0]
    R, rank = group.size(), group.rank()
    assert rows % R == 0, f"a has {rows} rows, not a multiple of {R} ranks"
    M = rows // R
    tile = _tile(tile, group_m)
    tile_m, tile_n = tile[0], tile[1]
    if chunks is None:
        chunks = default_rs_chunks(M, K, tile_m)
    assert M % (chunks * tile_m) == 0, f"M={M} must be a multiple of chunks * tile_m = {chunks * tile_m}"
    assert 1 <= chunks <= MAX_CHUNKS and R * MAX_CHUNKS <= FLAGS_PER_REGION
    if out is None:
        out = torch.empty(M, N, dtype=a.dtype, device=a.device)

    pusher = get_zero_pusher(group, R * M * N * EB, num_queues)
    epoch = pusher.begin() if parts != "gemm" else pusher.epoch
    stage = torch.empty((R - 1) * M, N, dtype=a.dtype, device=a.device) if R > 1 else None
    chunk_rows = M // chunks
    if parts != "gemm" and stage is not None:
        tiles_per_chunk = (R - 1) * (chunk_rows // tile_m) * ((N + tile_n - 1) // tile_n)
        pusher.push(
            stage.data_ptr(),
            M * N * EB,
            chunk_rows * N * EB,
            chunks,
            rank * M * N * EB,
            RS_FLAG_REGION,
            counter_add=tiles_per_chunk if parts == "all" else 0,
        )
    if parts != "comm":
        args = (
            a,
            b,
            out,
            stage,
            pusher.bank_addr(rank, epoch),
            pusher.flag_addr(rank, RS_FLAG_REGION),
            pusher.counters(chunks).data_ptr() if parts == "all" else 0,
            epoch if parts == "all" else 0,
            R,
            rank,
            chunks,
            tile,
        )
        if wgrad is None:
            _require_module().gemm_rs(*args)
        else:
            peer_tiles = (R - 1) * (M // tile_m) * ((N + tile_n - 1) // tile_n)
            if peer_tiles:
                _require_module().gemm_rs(*args, first_tile=0, num_tiles=peer_tiles)
            zero_gemm_wgrad(wgrad[0], wgrad[1], out=wgrad[2])
            _require_module().gemm_rs(*args, first_tile=peer_tiles, num_tiles=0)
    if parts != "gemm":
        pusher.join()
    return out


def zero_gemm_rs_group(
    ops: Sequence[Sequence[Optional[torch.Tensor]]],
    group: dist.ProcessGroup,
    *,
    chunks: Optional[int] = None,
    num_queues: Optional[int] = DEFAULT_NUM_QUEUES,
    tile: Optional[Sequence[int]] = None,
    group_m: int = 16,
    parts: str = "all",
    wgrads: Optional[Sequence[Optional[Sequence[torch.Tensor]]]] = None,
    by_size: bool = True,
) -> list:
    """Several ``zero_gemm_rs`` over ``group`` as one op: ``ops`` a list of ``(a, b)`` or ``(a, b, out)``,
    each ``out = reduce_scatter(a @ b.T)`` (e.g. the MLA q and kv latent gradients); returns the outputs in
    the order of ``ops``. Every op's pushes are posted first (chained: none waits for the previous one's
    copies), then the tiles of the peers' rows of every op, then the weight gradients (``wgrads``: per op
    ``(wa, wb, dw)``, ``dw = wa.T @ wb``, or None), then the own tiles of every op, which wait for the
    peers' partials: every op's copies run behind every op's peer tiles. ``by_size`` takes the ops with
    the smallest outputs first. One epoch; each op its own bank offset, flags (after the earlier ops'
    chunks) and counter set. ``chunks`` per op (None: ``default_rs_chunks``)."""
    assert parts in ("all", "gemm", "comm")
    R, rank = group.size(), group.rank()
    tile = _tile(tile, group_m)
    tile_m, tile_n = tile[0], tile[1]
    wgrads = list(wgrads) if wgrads is not None else [None] * len(ops)
    assert len(wgrads) == len(ops)
    order = list(range(len(ops)))
    if by_size:
        order.sort(key=lambda i: ops[i][0].shape[0] * ops[i][1].shape[0])
    entries, bank_bytes, base = [], 0, 0
    for i in order:
        a, b = _check_operands(ops[i][0], ops[i][1])
        (rows, K), N = a.shape, b.shape[0]
        assert rows % R == 0, f"a has {rows} rows, not a multiple of {R} ranks"
        M = rows // R
        ch = default_rs_chunks(M, K, tile_m) if chunks is None else chunks
        assert M % (ch * tile_m) == 0, f"M={M} must be a multiple of chunks * tile_m = {ch * tile_m}"
        out = ops[i][2] if len(ops[i]) > 2 and ops[i][2] is not None else None
        if out is None:
            out = torch.empty(M, N, dtype=a.dtype, device=a.device)
        stage = torch.empty((R - 1) * M, N, dtype=a.dtype, device=a.device) if R > 1 else None
        entries.append(dict(a=a, b=b, out=out, stage=stage, M=M, N=N, K=K, ch=ch, off=bank_bytes, base=base))
        bank_bytes += _align(R * M * N * EB, 256)
        base += ch
    assert base <= MAX_CHUNKS and R * MAX_CHUNKS <= FLAGS_PER_REGION, f"{base} chunks in all"
    pusher = get_zero_pusher(group, bank_bytes, num_queues)
    epoch = pusher.begin() if parts != "gemm" else pusher.epoch
    if parts != "gemm" and R > 1:
        for slot, e in enumerate(entries):
            chunk_rows = e["M"] // e["ch"]
            pusher.push(
                e["stage"].data_ptr(),
                e["M"] * e["N"] * EB,
                chunk_rows * e["N"] * EB,
                e["ch"],
                e["off"] + rank * e["M"] * e["N"] * EB,
                RS_FLAG_REGION,
                counter_add=(R - 1) * (chunk_rows // tile_m) * -(-e["N"] // tile_n) if parts == "all" else 0,
                flag_chunk=e["base"],
                chain=slot > 0,
                counter_slot=slot,
            )
    if parts != "comm":
        mod = _require_module()
        for slot, e in enumerate(entries):
            e["args"] = (
                e["a"],
                e["b"],
                e["out"],
                e["stage"],
                pusher.bank_addr(rank, epoch) + e["off"],
                pusher.flag_addr(rank, RS_FLAG_REGION) + e["base"] * 8,
                pusher.counters(e["ch"], slot).data_ptr() if parts == "all" else 0,
                epoch if parts == "all" else 0,
                R,
                rank,
                e["ch"],
                tile,
            )
            e["peer_tiles"] = (R - 1) * (e["M"] // tile_m) * -(-e["N"] // tile_n)

        def launch(es, ranges):
            # the ops' tile ranges as one launch (gfx950: their tiles fill whole waves together)
            for k in range(0, len(es), MAX_RS_MULTI):
                part = list(zip(es[k : k + MAX_RS_MULTI], ranges[k : k + MAX_RS_MULTI]))
                cols = list(zip(*[e["args"][:10] for e, _ in part]))
                mod.gemm_rs_multi(
                    *[list(c) for c in cols[:7]],
                    epoch if parts == "all" else 0,
                    R,
                    rank,
                    [e["ch"] for e, _ in part],
                    tile,
                    [r[0] for _, r in part],
                    [r[1] for _, r in part],
                )

        peers = [e for e in entries if e["peer_tiles"]]
        if peers:
            launch(peers, [(0, e["peer_tiles"]) for e in peers])
        for i in order:
            if wgrads[i] is not None:
                zero_gemm_wgrad(wgrads[i][0], wgrads[i][1], out=wgrads[i][2])
        launch(entries, [(e["peer_tiles"], 0) for e in entries])
    if parts != "gemm" and R > 1:
        pusher.join()
    outs = [None] * len(ops)
    for i, e in zip(order, entries):
        outs[i] = e["out"]
    return outs


def zero_a2a_gemm(
    a: torch.Tensor,
    b: torch.Tensor,
    group: dist.ProcessGroup,
    *,
    out: Optional[torch.Tensor] = None,
    chunks: Optional[int] = None,
    num_queues: Optional[int] = DEFAULT_NUM_QUEUES,
    tile: Optional[Sequence[int]] = None,
    group_m: int = 16,
    stagger: Optional[bool] = None,
    parts: str = "all",
    wgrad: Optional[Sequence[torch.Tensor]] = None,
) -> torch.Tensor:
    """``all_to_all(a) @ b.T`` over ``group`` (Ulysses: attention output over the full sequence for this
    rank's heads -> o_proj on this rank's sequence): ``a`` ``[R * M, K]`` per rank, row block ``d`` bound
    for rank ``d``; ``b`` ``[N, R * K]`` with rank ``src``'s columns at ``src * K``. The result ``[M, N]``
    is ``A @ b.T`` where ``A``'s columns ``[src * K, (src + 1) * K)`` are rank ``src``'s rows
    ``[rank * M, (rank + 1) * M)``. ``chunks`` pieces per peer (``chunks <= M / tile_m``, uneven when
    it does not divide it; ``K`` a multiple of ``tile_k``; None picks ``default_a2a_gemm_chunks``).
    ``stagger`` (None: as ``default_a2a_gemm_chunks`` decides) has chunk ``c``'s tiles visit the peers from
    ``rank + 1 + c % (R - 1)`` on and each link send its pieces one after the other in that order of
    need, so a tile's peer segments arrive one K step apart rather than all at the end (``chunks`` a
    multiple of ``R - 1``).

    ``parts`` splits the op for benchmarks: ``"gemm"`` runs the GEMM alone with no waiting (the peers'
    columns are whatever the bank holds), ``"comm"`` only the pushes, ``"nowait"`` both with no waiting
    (what the overlap costs without the dependencies); all but ``"all"`` leave ``out`` wrong.

    ``wgrad=(x, dw)`` (gfx950) also computes the weight gradient ``dw = A.T @ x`` (``x`` ``[M, Nx]``, ``dw``
    ``[R * K, Nx]``; ``K``, ``Nx`` multiples of 256) in the op, over the segments of ``A`` (this rank's rows
    of ``a``, the peers' in the bank), in the same launch as the GEMM (``a2a_gemm_wgrad``: no drained
    launch between the parts). The GEMM is the better consumer of the arriving pieces (a tile needs its
    row chunk only, a wgrad tile every chunk), so when the GEMM and the wgrad outlast the exchange the own
    segment's wgrad tiles (no waiting) go first, filling the GEMM's wait for the first pieces, then the
    GEMM's, then the peers' wgrad tiles. When the exchange is the longer (``_a2a_wgrad_first``), the whole
    wgrad goes first and the GEMM after it. The peers' wgrad tiles load each piece once it is in."""
    assert parts in ("all", "gemm", "comm", "nowait")
    assert a.dtype == b.dtype == torch.bfloat16 and a.dim() == b.dim() == 2
    a, b = a.contiguous(), b.contiguous()
    R, rank = group.size(), group.rank()
    (rows, K), N = a.shape, b.shape[0]
    assert rows % R == 0 and b.shape[1] == R * K, f"a {tuple(a.shape)}, b {tuple(b.shape)}, {R} ranks"
    M = rows // R
    tile = _tile(tile, group_m)
    if chunks is None:
        chunks = default_a2a_gemm_chunks(M, N, K, tile, R)
    if stagger is None:
        stagger = _a2a_gemm_stagger_chunks(M, N, K, tile, R) > 0 and chunks % (R - 1) == 0
    stagger = stagger and R > 1  # the order of the peers' segments; one rank has none
    blocks = M // tile[0]
    even = blocks % chunks == 0
    assert 1 <= chunks <= min(blocks, MAX_CHUNKS) and R * MAX_CHUNKS <= FLAGS_PER_REGION, f"chunks={chunks}"
    assert (
        even or -(-blocks // chunks) * tile[0] * K * EB <= _max_copy_bytes()
    ), "uneven pieces above one COPY_LINEAR"
    assert not stagger or chunks % (R - 1) == 0, f"stagger needs chunks a multiple of {R - 1}"
    if out is None:
        out = torch.empty(M, N, dtype=a.dtype, device=a.device)

    pusher = get_zero_pusher(group, R * M * K * EB, num_queues)
    epoch = pusher.begin() if parts != "gemm" else pusher.epoch
    if parts != "gemm":
        block = M * K * EB
        pusher.push(
            0,
            0,
            block // chunks if even else tile[0] * K * EB,
            chunks,
            rank * block,
            A2A_GEMM_FLAG_REGION,
            srcs=[a.data_ptr() + p * block for p in pusher.peers],
            blocks=0 if even else blocks,
            # the receiver p sees this rank at offset (rank - p) % R, needed first by its chunks c
            # with c % (R - 1) == that offset - 1
            order_rot=[(rank - p) % R - 1 for p in pusher.peers] if stagger else None,
        )
    if parts != "comm":
        flags = pusher.flag_addr(rank, A2A_GEMM_FLAG_REGION)
        gemm_args = (
            a,
            b,
            out,
            pusher.bank_addr(rank, epoch),
            flags,
            epoch if parts == "all" else 0,
            R,
            rank,
            chunks,
            bool(stagger),
            tile,
        )
        if wgrad is None:
            _require_module().a2a_gemm(*gemm_args)
        else:
            x, dw = wgrad
            assert dw.shape[0] == R * K and x.shape[0] == M, f"wgrad x {tuple(x.shape)}, dw {tuple(dw.shape)}"
            bank = pusher.ws.bank(epoch, R * M, K)  # rank src's rows of this rank at row src * M
            segs = [(a if s == rank else bank)[s * M : (s + 1) * M] for s in range(R)]
            # one launch: wgrad items [0, w_first) (own segment first), the GEMM, the other wgrad items;
            # the peers' wgrad tiles load each piece (whole tile[0]-row blocks of M) once it is in
            seg_tiles = (K // 256) * (x.shape[1] // 256)
            w_first = R * seg_tiles if R > 1 and _a2a_wgrad_first(M, N, K, x.shape[1], R) else seg_tiles
            arrival = [flags, epoch, chunks, tile[0], rank] if parts == "all" and R > 1 else []
            _require_module().a2a_gemm_wgrad(
                *gemm_args, segs[0], x, dw, [t.data_ptr() for t in segs], arrival, [rank, R], w_first
            )
    if parts != "gemm":
        pusher.join()
    return out


# zero_a2a_gemm's wgrad order: an estimate of the exchange (a peer's [M, K] block over its link,
# pushes at ~58 GB/s on gfx950) against the GEMM and the wgrad (2 M R K (N + Nx) flops at ~1.2
# PFLOP/s, what the HIP GEMM and wgrad reach on these shapes). On the Ulysses bwd QKV shapes the
# ratio is ~2600 / hidden: exchange-bound below hidden ~2600 (qwen3-30b-a3b, 2048).
_A2A_LINK_BYTES_PER_S = 58e9
_A2A_GEMM_FLOPS_PER_S = 1.2e15


def _a2a_wgrad_first(M: int, N: int, K: int, Nx: int, R: int) -> bool:
    exchange = M * K * EB / _A2A_LINK_BYTES_PER_S
    compute = 2 * M * R * K * (N + Nx) / _A2A_GEMM_FLOPS_PER_S
    return exchange > compute


def zero_gemm_a2a(
    a: torch.Tensor,
    b: torch.Tensor,
    group: dist.ProcessGroup,
    *,
    out: Optional[torch.Tensor] = None,
    chunks: Optional[int] = None,
    num_queues: Optional[int] = DEFAULT_NUM_QUEUES,
    tile: Optional[Sequence[int]] = None,
    group_m: int = 16,
    parts: str = "all",
    wgrad: Optional[Sequence[torch.Tensor]] = None,
    split_first: Optional[bool] = None,
) -> torch.Tensor:
    """``all_to_all(a @ b.T)`` over ``group`` (Ulysses: qkv_proj on this rank's sequence -> the full
    sequence for this rank's heads): ``a`` ``[M, K]`` per rank, ``b`` ``[R * N, K]`` whose row block ``d``
    makes the columns bound for rank ``d``. The result ``[R * M, N]`` holds rank ``src``'s
    ``(a @ b.T)[:, rank * N:(rank + 1) * N]`` at row ``src * M``. ``chunks`` copies per peer (``M`` a
    multiple of ``chunks * tile_m``; None picks ``default_gemm_a2a_chunks``), each moved as soon as the
    sender's GEMM has finished that row chunk of every peer's columns: pulled by the receiver (gfx1250),
    or pushed into the receiver's bank and copied out of it there (gfx950).

    ``parts`` splits the op for benchmarks: ``"gemm"`` runs the GEMM alone with no counting and no
    receiving, ``"comm"`` only the copies, not gated on the GEMM, ``"nowait"`` both, the copies not gated
    (what the overlap costs without the dependencies); all but ``"all"`` leave ``out`` wrong.

    ``wgrad=(wa, wb, dw)`` (gfx950) also computes the weight gradient ``dw = wa.T @ wb``
    (``zero_gemm_wgrad``) in the op, after the GEMM, while the copies of its last chunks are in flight.

    ``split_first`` (gfx950, pushing): the peer tiles of chunk 0 run as two K halves each at the front of
    the launch, so the first pieces can go after half a tile's time (a wave's tiles all finish together,
    one tile time in). The halves cost the GEMM about half a tile time (their compute units then run whole
    tiles one half-tile later), so None splits only when the exchange is well the longer
    (``_gemm_a2a_split_pays``), the halves fit one wave of compute units and ``K % 256 == 0``."""
    assert parts in ("all", "gemm", "comm", "nowait")
    a, b = _check_operands(a, b)
    R, rank = group.size(), group.rank()
    M, NR = a.shape[0], b.shape[0]
    assert NR % R == 0, f"b has {NR} rows, not a multiple of {R} ranks"
    N = NR // R
    tile = _tile(tile, group_m)
    tile_m, tile_n = tile[0], tile[1]
    if chunks is None:
        chunks = default_gemm_a2a_chunks(M, tile_m)
    assert M % (chunks * tile_m) == 0, f"M={M} must be a multiple of chunks * tile_m = {chunks * tile_m}"
    assert 1 <= chunks <= MAX_CHUNKS and R * MAX_CHUNKS <= FLAGS_PER_REGION
    if out is None:
        out = torch.empty(R * M, N, dtype=a.dtype, device=a.device)

    pusher = get_zero_pusher(group, (R - 1) * M * N * EB, num_queues)
    epoch = pusher.begin() if parts != "gemm" else pusher.epoch
    # gfx1250: the receivers pull (an engine reads a peer at link speed there). gfx950: an engine reads a
    # peer slowly and the reads slow the GEMMs beside them, so the senders push and the receivers copy
    # out of their own banks (two copies, the second local).
    push = _arch() == "gfx950"
    if R == 1:
        stage = None
    elif push:
        # peer d's columns, pushed into slot (rank - d - 1) % R of d's bank
        stage = torch.empty((R - 1) * M, N, dtype=a.dtype, device=a.device)
    else:
        # peer d's columns at slot (d - rank - 1) % R of the bank; peers read it until they finish this call
        stage = pusher.ws.bank(epoch, (R - 1) * M, N)
    block, chunk_bytes = M * N * EB, M // chunks * N * EB
    if parts != "gemm" and stage is not None:
        tiles_per_chunk = (R - 1) * (M // chunks // tile_m) * ((N + tile_n - 1) // tile_n)
        gate = tiles_per_chunk if parts == "all" else 0
        if push:
            pusher.push(
                0,
                0,
                chunk_bytes,
                chunks,
                0,
                GEMM_A2A_FLAG_REGION,
                counter_add=gate,
                srcs=[stage.data_ptr() + j * block for j in range(R - 1)],
                dst_offs=[(rank - p - 1) % R * block for p in pusher.peers],
                defer=True,
            )
            pusher.pull(
                chunk_bytes,
                chunks,
                [pusher.bank_addr(rank, epoch) + j * block for j in range(R - 1)],
                [out.data_ptr() + p * block for p in pusher.peers],
                GEMM_A2A_FLAG_REGION,
                local=True,
            )
        else:
            pusher.notify(chunks, GEMM_A2A_FLAG_REGION, gate, defer=True)
            pusher.pull(
                chunk_bytes,
                chunks,
                [pusher.bank_addr(p, epoch) + (rank - p - 1) % R * block for p in pusher.peers],
                [out.data_ptr() + p * block for p in pusher.peers],
                GEMM_A2A_FLAG_REGION,
            )
    if parts != "comm":
        split = None
        if push and stage is not None and split_first is not False:
            split_tiles = (R - 1) * (M // chunks // tile_m) * -(-N // tile_n)
            if split_first or (
                2 * split_tiles <= _num_cus()
                and a.shape[1] % 256 == 0
                and _gemm_a2a_split_pays(M, N, a.shape[1], R, wgrad)
            ):
                split = _split0_workspace(split_tiles, a.device)
        _require_module().gemm_a2a(
            a,
            b,
            out,
            stage,
            pusher.counters(chunks).data_ptr() if parts == "all" else 0,
            R,
            rank,
            chunks,
            tile,
            *(split or (None, None)),
        )
        if wgrad is not None:
            zero_gemm_wgrad(wgrad[0], wgrad[1], out=wgrad[2])
    if parts != "gemm":
        pusher.join()
    return out
