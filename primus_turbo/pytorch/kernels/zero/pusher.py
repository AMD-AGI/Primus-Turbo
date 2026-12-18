###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""A group's device-issued SDMA pushes over its Zero* workspace (``ZeroPusher``), with the call epochs."""

from typing import Optional, Sequence

import torch

from primus_turbo.pytorch.kernels.zero.runtime import arch as _arch
from primus_turbo.pytorch.kernels.zero.runtime import require as _require_module
from primus_turbo.pytorch.kernels.zero.workspace import (
    BANKED,
    COLLECTIVES_FLAG_REGION,
    EPOCH_FLAG,
    MAX_CHUNKS,
    ZeroWorkspace,
    get_zero_workspace,
)

# SDMA queues per pusher, None: the architecture's default (gfx1250: 8, any queue reaching any peer;
# gfx950: one per peer, on the engine KFD recommends for the link to it).
DEFAULT_NUM_QUEUES = None
GFX1250_NUM_QUEUES = 8
# gfx1250: the receive and gated queues start at this engine, the sends at 0, so that a launch's
# sends and receives spread over the 16 engines
GFX1250_RECV_ENGINE = 8


def _capturing() -> bool:
    return torch.cuda.is_current_stream_capturing()


def _no_capture(what: str) -> None:
    if _capturing():
        raise RuntimeError(
            f"the Zero* ops create {what} on first use; run one eager step before CUDA graph capture"
        )


class ZeroPusher:
    """A group's device-issued SDMA pushes over its Zero* workspace, with the call epochs (a new workspace
    restarts them at 1). Every peer piece of a call lands in the peer's bank ``epoch & 1`` and raises
    its flag to the epoch.

    gfx1250 can also keep the epoch on the device (``ZeroWorkspace.epoch_addr``), so that the calls can be
    captured into a CUDA graph and replayed: from the first captured call on (``device``), the post, reduce
    and GEMM kernels of a call read it, its join moves it on, and they find the call's bank from it
    (``call_bank``); the host's epoch of the call is their floor (``DeviceEpoch``), which carries the epochs
    of the calls before, and does not move under capture. A poster numbers its posts on the device from its
    first captured post on. Before, the kernels take the host's epoch and post numbers as values and the
    joins store nothing (no device load or store on a call's way). The tile counters restart from zero
    every call (``join``). Once a call has been captured, replays move the device epoch without the host,
    and reading ``epoch`` (kernels that take it as a value: the FlyDSL backend, tests) syncs the stream.
    gfx950 keeps it on the host."""

    def __init__(self, ws: ZeroWorkspace, num_queues: int):
        self.ws = ws
        self.rank, self.num_ranks = ws.rank, ws.num_ranks
        self.heaps = ws.heaps
        self.peers = [(self.rank + i) % self.num_ranks for i in range(1, self.num_ranks)]
        self.device_epoch = _arch() != "gfx950"
        self._epoch = 0
        # the current call's epoch on the host (``device``: the floor of the device's)
        self._floor = 0
        # gfx1250, a call was captured: graph replays may have moved the device epoch past the host's
        self._replayable = False
        self.num_queues = num_queues
        self._destroyed = False
        self.poster = self._poster(f"zero_collective/{ws.group.group_name}", 0)
        # The pulls of zero_gemm_a2a, on engines of their own: their polls wait for the peers and must
        # not hold the signals queued behind them. Created on first use.
        self._recv_poster = None
        self._recv_posted = False
        # gfx1250: the pushes that wait for GEMM tiles (zero_gemm_rs), on queues of their own: their polls
        # hold the queue until the tiles land. Created on first use.
        self._gated_poster = None
        self._gated_posted = False
        # gfx950: the copies of what the peers pushed into this rank's bank, out of it (zero_gemm_a2a),
        # on engines that are no peer's link engine. Created on first use.
        self._local_poster = None
        self._local_posted = False
        # gfx950: the posters of the Xfer posts (xfers), each item kind on engines of its own; see
        # _xfer_engines. Created on first use.
        self._xfer_send = self._xfer_recv = self._xfer_poll = None
        self._xfer_posted: list = []
        self._xfer_layout = None
        self._send_posted = False
        self._notify_deferred = False
        # (chunks, slot) -> [counters, total]: the int64 [chunks] tile counters a GEMM of that many chunks
        # bumps and the engines poll, and (gfx950) the host's running total of every bump queued on each
        # (the POLL target, one for all chunks of a call). Each chunk count has its own set, so the
        # counters of a set grow in step whatever chunk counts the calls in between used. gfx1250: the
        # call's join zeroes the sets the call used (_call_counters), so a target is one call's bumps.
        self._counters: dict = {}
        self._call_counters: dict = {}
        # (describe, args, bank_variant) -> a plan's posts resolved on this pusher (plan.launch)
        self.plans: dict = {}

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
        reaching any peer, a lease of the SDMA queue registry on its "collective" lane (else "main"): posts
        on the lane run in post order across streams, and the queues of one launch (a send and a receive
        post launched together) must fit it. gfx950: queue i (i < P, P peers) on the even engine KFD
        recommends for the link to peer i; a push's piece (j, c) goes to queue (c P + j) % num_queues, so
        with the default num_queues = P every piece travels on its own link's engine. More queues (any
        engine reaches any peer): queue i on the even engine r steps after peer i % P's, r = i // P, as KFD
        gives an engine only 8 user queues for all the processes on the GPU."""
        _no_capture("their SDMA queues")
        module = _require_module()
        if _arch() != "gfx950":
            return module.Poster(owner, self.num_queues, first_engine)
        if not self.peers:
            return None
        P = len(self.peers)
        links, even, _ = self._engines()
        engines = [2 * ((links[i % P] // 2 + i // P) % even) for i in range(self.num_queues)]
        return module.Poster(owner, engines)

    def _xfer_engines(self):
        """gfx950: the engines of the Xfer posts' queues, (send, receive, polls), with P peers.

        An engine serves its queues in turn, and a link carries no more than one engine moves (about
        61 GB/s on MI355X), so what shares an engine with a peer's copy slows that copy down: a second
        copy halves it, and a queue that only polls a flag of a peer still takes a quarter of it. The
        engines that are no peer's link engine (``free``, at least one) take what is not a copy to a peer:

        - send, P + 2 queues: queue j the copies to peer j, on its link engine; queue P this rank's own
          copies (the own block, a block into the own bank), on a free engine; queue P + 1 the signals
          that copy nothing (READY) and a second own copy, on the first link engine.
        - receive, P queues: with P more free engines, on those: the receive side's polls and its copies
          out of the banks stay off the link engines. With fewer (8 ranks have one free engine), on the
          link engines, and
        - polls, one queue on a free engine: the receive xfers of a post that copies nothing (the one-hop
          path's waits for the peers' pieces), one after the other; None when ``receive`` is on free
          engines."""
        if self._xfer_layout is None:
            P = len(self.peers)
            links, _, free = self._engines()
            own = free[0] if free else links[0]
            spare = free[1 : 1 + P]
            if len(spare) == P:
                recv, poll = spare, None
            else:
                recv, poll = list(links), (free[1] if len(free) > 1 else own)
            self._xfer_layout = (list(links) + [own, links[0]], recv, poll)
        return self._xfer_layout

    @property
    def xfer_poll_queues(self) -> int:
        """The queues of an Xfer post's receive side that copies nothing (``plan.check``): gfx950 with too
        few free engines 1 (see ``_xfer_engines``), else 0 (the receive poster's)."""
        if _arch() != "gfx950" or not self.peers:
            return 0
        return 0 if self._xfer_engines()[2] is None else 1

    def _xfers_gfx950(self, chunks: int, send, recv) -> None:
        P = len(self.peers)
        e, kw = self.call_epoch(), self.epoch_args()
        module, name = _require_module(), self.ws.group.group_name
        send_engines, recv_engines, poll_engine = self._xfer_engines()
        sp = rp = None
        if send:
            if len(send) != P + 2:
                raise ValueError(
                    f"gfx950: an Xfer post's send list has one xfer per peer, the own copy and the signal "
                    f"({P + 2}; absent ones zero bytes), got {len(send)}"
                )
            if self._xfer_send is None:
                _no_capture("their SDMA queues")
                self._xfer_send = module.Poster(f"zero_collective_xfer/{name}", send_engines)
            sp = self._xfer_send
        if recv:
            if poll_engine is not None and all(x[5] for x in recv):
                if self._xfer_poll is None:
                    _no_capture("their SDMA queues")
                    self._xfer_poll = module.Poster(f"zero_collective_xfer_poll/{name}", [poll_engine])
                rp = self._xfer_poll
            else:
                if len(recv) != P:
                    raise ValueError(
                        f"gfx950: an Xfer post's receive list has one xfer per peer ({P}), got {len(recv)}"
                    )
                if self._xfer_recv is None:
                    _no_capture("their SDMA queues")
                    self._xfer_recv = module.Poster(f"zero_collective_xfer_recv/{name}", recv_engines)
                rp = self._xfer_recv
        if sp is not None and rp is not None:
            sp.post_xfers(chunks, list(send), e, True, e, defer=True, **kw)
            rp.post_xfers(chunks, list(recv), e, True, e, pair=sp, **kw)
        elif sp is not None:
            sp.post_xfers(chunks, list(send), e, True, e, **kw)
        elif rp is not None:
            rp.post_xfers(chunks, list(recv), e, True, e, **kw)
        for poster in (sp, rp):
            if poster is not None and poster not in self._xfer_posted:
                self._xfer_posted.append(poster)

    def bank_addr(self, rank: int, epoch: int) -> int:
        return self.ws.bank_addr(rank, epoch)

    def flag_addr(self, rank: int, region: int) -> int:
        return self.ws.flag_addr(rank, region)

    @property
    def device(self) -> bool:
        """Whether the kernels read the calls' epoch on the device (gfx1250, from the first captured call on)."""
        return self._replayable

    def call_bank(self, rank: int) -> int:
        """``rank``'s bank of the current call as the posts, reduces and GEMMs take it: bank 0 marked ``BANKED``
        (``device``: the kernels pick the bank by the device epoch), else the host epoch's."""
        return self.ws.bank_addr(rank, 0) | BANKED if self.device else self.ws.bank_addr(rank, self._epoch)

    def bank_variant(self) -> int:
        """Which banks ``call_bank`` gives for the current call: 2 when ``device``, else the epoch's parity."""
        return 2 if self.device else self._epoch & 1

    def call_epoch(self) -> int:
        """The current call's epoch as the posts and reduces take it (flag value, poll reference): 0
        (``device``: the kernels read it), else the host's."""
        return 0 if self.device else self._epoch

    def epoch_args(self) -> dict:
        """The device epoch arguments of the posts and reduces (none unless ``device``)."""
        if not self.device:
            return {}
        return {
            "epoch_word": self.ws.epoch_addr(),
            "bank_bytes": self.ws.bank_bytes,
            "epoch_floor": self._floor,
        }

    def gemm_args(self, wait: bool) -> tuple:
        """(bank, epoch, kwargs) of a collective GEMM of the current call on this rank's bank: ``device`` and
        waiting, bank 0 and the device epoch arguments (the kernel picks the call's bank); else the host
        epoch's bank and the epoch to wait for (0 unless ``wait``: the benchmark ``parts`` that skip it)."""
        if wait and self.device:
            return self.ws.bank_addr(self.rank, 0), 0, self.epoch_args()
        return self.ws.bank_addr(self.rank, self._epoch), self._epoch if wait else 0, {}

    def _sync_epoch(self) -> None:
        if self._replayable and not _capturing():
            self._epoch = int(self.ws.flags(self.rank, COLLECTIVES_FLAG_REGION)[EPOCH_FLAG].item())

    @property
    def epoch(self) -> int:
        """The latest call's epoch on the host (see the class)."""
        self._sync_epoch()
        return self._epoch

    @epoch.setter
    def epoch(self, value: int) -> None:
        self._epoch = value

    def start(self) -> None:
        """Start a call whose kernels take the epoch from ``call_epoch``, ``call_bank`` and ``epoch_args``.
        Every call ends with ``join``."""
        if self.device_epoch and _capturing():
            # the replays move the device's epoch; the host's stays at the latest eager call's
            self._replayable = True
            self._floor = self._epoch + 1
            return
        self._epoch += 1
        self._floor = self._epoch

    def begin(self) -> int:
        """Start a call and return its epoch, for kernels that take it as a value; after a capture this
        syncs the stream (see the class)."""
        self._sync_epoch()
        self.start()
        return self._floor

    def counters(self, chunks: int, slot: int = 0) -> torch.Tensor:
        """The tile counters a GEMM of ``chunks`` row chunks bumps (one per chunk); ``slot``: a set of its
        own, for each of several GEMMs of one call."""
        assert 1 <= chunks <= MAX_CHUNKS
        key = (chunks, slot)
        entry = self._counters.get(key)
        if entry is None:
            _no_capture("their tile counters")
            entry = self._counters[key] = [torch.zeros(chunks, dtype=torch.int64, device="cuda"), 0]
        if self.device_epoch:
            self._call_counters[key] = entry[0]
        return entry[0]

    def _gate(self, chunks: int, counter_add: int, slot: int = 0):
        """(counters, target) of a push whose piece ``c`` waits until ``counters(chunks, slot)[c]`` has grown
        by ``counter_add``; (0, 0) for none."""
        if not counter_add:
            return 0, 0
        counters = self.counters(chunks, slot)
        if self.device_epoch:
            return counters.data_ptr(), counter_add
        entry = self._counters[(chunks, slot)]
        # the engines compare the counter's low dword; restart the set before it wraps (the
        # previous call's copies, which poll the old set, are joined on this stream)
        if entry[1] + counter_add >= 1 << 32:
            entry[:] = [torch.zeros(chunks, dtype=torch.int64, device="cuda"), 0]
        entry[1] += counter_add
        return entry[0].data_ptr(), entry[1]

    @staticmethod
    def _counter_ge() -> bool:
        """Whether a gated piece waits for its counter to reach the target (gfx1250) or to equal it (gfx950).
        The counters only grow and a set restarts before its low dword wraps, so at-least is exact, and a
        counter bumped past the target (a stray or repeated GEMM) releases the piece instead of holding its
        queue forever."""
        return _arch() != "gfx950"

    def _gated_or_send(self, gated: bool, defer: bool):
        """The poster of a push or notify. gfx1250: one that waits for GEMM tiles goes to the gated poster,
        unless it is deferred into one launch with a pull: that launch's send and receive queues already
        fill the lane."""
        if not gated or defer or _arch() == "gfx950":
            return self.poster
        if self._gated_poster is None:
            self._gated_poster = self._poster(
                f"zero_collective_gated/{self.ws.group.group_name}", GFX1250_RECV_ENGINE
            )
        self._gated_posted = True
        return self._gated_poster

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
        signal: bool = True,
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
        (``counters(chunks, counter_slot)``). ``signal=False`` (a call's pushes before its last, on the
        same poster): no completion signal for ``join`` (gfx950 signals anyway)."""
        assert 1 <= chunks <= MAX_CHUNKS
        if not self.peers:
            return
        if srcs is None:
            srcs = [src + j * src_peer_stride for j in range(len(self.peers))]
        counters, target = self._gate(chunks, counter_add, counter_slot)
        self._gated_or_send(counters != 0, defer).post_pieces(
            chunks,
            chunk_bytes,
            list(srcs),
            [
                self.call_bank(p) + (dst_offs[j] if dst_offs is not None else dst_off)
                for j, p in enumerate(self.peers)
            ],
            [self.flag_addr(p, region) + (self.rank * MAX_CHUNKS + flag_chunk) * 8 for p in self.peers],
            [counters] * len(self.peers),
            target,
            self._counter_ge(),
            self.call_epoch(),
            blocks,
            list(order_rot or []),
            defer=defer,
            chain=chain,
            signal=signal,
            **self.epoch_args(),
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
        self._gated_or_send(counters != 0, defer).post_pieces(
            chunks,
            0,
            [0] * n,
            [0] * n,
            [self.flag_addr(p, region) + self.rank * MAX_CHUNKS * 8 for p in self.peers],
            [counters] * n,
            target,
            self._counter_ge(),
            self.call_epoch(),
            defer=defer,
            **self.epoch_args(),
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
        peer ``j``: piece ``c`` from ``srcs[j] + c * chunk_bytes`` (the peer's heap, e.g. ``call_bank``) to ``dsts[j] + c *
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
            poster = self._recv_poster_get()
            self._recv_posted = True
        poster.post_pieces(
            chunks,
            chunk_bytes,
            list(srcs),
            list(dsts),
            [0] * len(self.peers),
            [self.flag_addr(self.rank, region) + p * MAX_CHUNKS * 8 for p in self.peers],
            self.call_epoch(),
            True,
            self.call_epoch(),
            pair=self.poster if self._notify_deferred else None,
            **self.epoch_args(),
        )
        self._notify_deferred = False

    def _recv_poster_get(self):
        """The receive poster (gfx1250: engines ``8 .. 7 + num_queues``; gfx950: see ``_poster``), created
        on first use: its polls wait for the peers and must not hold the sends queued behind them."""
        if self._recv_poster is None:
            self._recv_poster = self._poster(
                f"zero_collective_recv/{self.ws.group.group_name}", GFX1250_RECV_ENGINE
            )
        return self._recv_poster

    def xfers(
        self,
        chunks: int,
        send: Sequence[Sequence[int]],
        recv: Sequence[Sequence[int]],
        spread: bool = False,
    ) -> None:
        """Post, on the current stream and in one launch, the ``send`` xfers on this pusher's engines and the
        ``recv`` xfers on the receive engines (``Poster.post_xfers``: ``[src, dst, bytes, poll,
        poll_stride, nocopy, fence...]``, ``chunks`` pieces each; bank addresses from ``call_bank``). Polls
        wait until the polled flag has reached this call's epoch; fences raise flags to it.

        gfx950: on posters of their own, with a fixed place for each kind of xfer (``_xfer_engines``):
        ``send`` is P + 2 xfers, xfer j to peer j, xfer P the own copy, xfer P + 1 the signal; ``recv`` P,
        xfer j from peer j (any number when none of them copies). An absent one is zero bytes. ``spread``
        posts as the other architectures do instead, on the pusher's own posters, item ``c X + x`` of the
        X xfers on queue ``(c X + x) % num_queues``: the pieces of a few xfers that stay on this rank
        then run on all the link engines, which beats one free engine when the links are idle meanwhile."""
        assert 1 <= chunks <= MAX_CHUNKS
        if _arch() == "gfx950" and not spread:
            if self.peers:
                self._xfers_gfx950(chunks, send, recv)
            return
        e, kw = self.call_epoch(), self.epoch_args()
        if recv:
            rp = self._recv_poster_get()
            if send:
                self.poster.post_xfers(chunks, list(send), e, True, e, defer=True, **kw)
                rp.post_xfers(chunks, list(recv), e, True, e, pair=self.poster, **kw)
                self._send_posted = True
            else:
                rp.post_xfers(chunks, list(recv), e, True, e, **kw)
            self._recv_posted = True
        elif send:
            self.poster.post_xfers(chunks, list(send), e, True, e, **kw)
            self._send_posted = True

    def join(self) -> None:
        """The current stream waits until every copy of the latest push (and receive) has completed: the end
        of a call (gfx1250: one kernel, which also zeroes the call's tile counters and, when ``device``,
        moves the device epoch on)."""
        if self.device_epoch:
            posters = [self.poster] if self.peers or self._send_posted else []
            if self._recv_posted:
                posters.append(self._recv_poster)
            if self._gated_posted:
                posters.append(self._gated_poster)
            counters = list(self._call_counters.values())
            _require_module().join_call(
                posters,
                self.ws.epoch_addr() if self.device else 0,
                self._floor if self.device else 0,
                [c.data_ptr() for c in counters],
                [c.numel() for c in counters],
            )
            self._send_posted = self._recv_posted = self._gated_posted = False
            self._call_counters.clear()
            return
        if self.peers or self._send_posted:
            self.poster.join()
            self._send_posted = False
        if self._recv_posted:
            self._recv_poster.join()
            self._recv_posted = False
        if self._gated_posted:
            self._gated_poster.join()
            self._gated_posted = False
        if self._local_posted:
            self._local_poster.join()
            self._local_posted = False
        for poster in self._xfer_posted:
            poster.join()
        self._xfer_posted.clear()

    def destroy(self) -> None:
        if self.poster is not None:
            self.poster.destroy()
        if self._recv_poster is not None:
            self._recv_poster.destroy()
        if self._gated_poster is not None:
            self._gated_poster.destroy()
        if self._local_poster is not None:
            self._local_poster.destroy()
        for poster in (self._xfer_send, self._xfer_recv, self._xfer_poll):
            if poster is not None:
                poster.destroy()
        self._destroyed = True


_PUSHERS: dict = {}


def default_num_queues(num_ranks: int) -> int:
    """The SDMA queues of a pusher on this architecture: gfx1250 8, or half the queues of its lane if
    fewer (a launch posts the sends and the receives); gfx950 one per peer."""
    if _arch() == "gfx950":
        return max(1, num_ranks - 1)
    return max(1, min(GFX1250_NUM_QUEUES, _require_module().lane_queues("zero_collective/") // 2))


def get_zero_pusher(group, bank_bytes: int, num_queues: Optional[int] = DEFAULT_NUM_QUEUES) -> ZeroPusher:
    if num_queues is None:
        num_queues = default_num_queues(group.size())
    ws = get_zero_workspace(group, bank_bytes)
    old = _PUSHERS.get(group.group_name)
    if old is not None and not old._destroyed and old.ws is ws and old.num_queues == num_queues:
        return old
    _no_capture("their SDMA queues")
    # gfx1250: the old queues go back first (a refused new pusher leaves the old one destroyed, its epoch
    # and counters still carried over by the next).
    if old is not None and _arch() != "gfx950":
        old.destroy()
    pusher = ZeroPusher(ws, num_queues)
    # Same heap, new queue count: keep the epoch and counter totals. A reset would make the GEMM
    # see the previous call's flags (still >= the new epoch) and consume a stale bank.
    if old is not None and old.ws is ws:
        pusher._epoch, pusher._replayable = old._epoch, old._replayable
        pusher._counters = old._counters
        old.destroy()
    _PUSHERS[group.group_name] = pusher
    return pusher
