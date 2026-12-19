###############################################################################
# SPDX-License-Identifier: Apache-2.0
#
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 FlyDSL Project Contributors
#
# Adapted from FlyDSL (https://github.com/ROCm/FlyDSL)
# Modified by the Primus-Turbo team.
#
# This file is distributed under the Apache License 2.0 (see LICENSE-APACHE),
# not the MIT license that covers the rest of Primus-Turbo (see LICENSE).
###############################################################################

"""Kernel-driven SDMA for the DeepEP V2 kernels: a wave writes copy and fence packets into a KFD SDMA
queue's ring, moves the queue's write pointer and rings its doorbell, with no host involvement.

The queues are the process's V2 pool of the device (``primus_turbo.pytorch.deep_ep.v2_sdma``), an array
of ``sdma::DeviceQueue`` (``csrc/kernels/zero/common/sdma/sdma_queue.cuh``) that also holds each queue's
write cursor ``w`` (monotonic bytes). One producer at a time: one wave of a kernel drives a queue, and
the kernels that post on the pool run one after another (on one stream, or on streams the host orders
behind each other), so the cursor needs no reservation. The wave
reads it when it starts and writes it back when it is done. Every kernel that posts also waits, before it
ends, for the fence that closes its packets, so when a wave starts on a queue the engine has read every
packet before the cursor. A kernel stopped by the watchdog trap leaves the cursor behind the packets it
posted; the trap ends the process, so no later kernel starts from it.

A packet is written a dword at a time at ``(w / 4 + k) mod ring dwords``: it may straddle the end of the
ring, so nothing pads it. Before it writes, a producer waits for the engine to have read far enough for
the ring to hold the packets (``wait_room``); the engine only reads up to the write pointer, so every
packet written before has to be submitted by then, and a wait spans at most one batch of packets. A
queue runs its packets in order, so a FENCE queued after copies writes its value once their data has
landed; a receiver polls that value.

Packets up to a ring's worth past where the wave started always fit (see the cursor above), so
``wait_room`` reads the read pointer only beyond that: a producer reads neither the host-memory read
pointer nor the realtime counter while its call stays within one ring.

The packet layout belongs to the engine: ``TRAITS.sdma_packets`` names one of ``ENCODINGS``. The engine
reads memory, not the L2: what it copies has to be stored with system scope, and the packets are
(``_st_sys``).
"""

from typing import Callable, NamedTuple

import flydsl.expr as fx
from flydsl.compiler.ast_rewriter import ASTRewriter
from flydsl.expr import arith, rocdl

from primus_turbo.flydsl.deep_ep.arch import TRAITS
from primus_turbo.flydsl.deep_ep.common import (
    _addr,
    _ld_sys,
    _st_sys,
    _uniform_i64,
    read_clock,
    timed_out,
    wait_mem_all,
    watchdog_report,
)
from primus_turbo.flydsl.utils.prims import _i64, cast

# int64 words of a sdma::DeviceQueue: ring, ring_bytes, wptr, doorbell, rptr, w, r (r: ZeroEP's cached
# rptr, unused here)
QUEUE_WORDS = 7
_RING, _RING_BYTES, _WPTR, _DOORBELL, _RPTR, _CURSOR, _ = range(QUEUE_WORDS)
# bytes one copy packet carries at most (ZeroEP's kMaxCopyBytes)
MAX_COPY_BYTES = 4 << 20
# s_sleep argument between polls: 64 clocks each
POLL_SLEEP = 2
# ring bytes a producer leaves unwritten: a write pointer that caught up with the read pointer would
# read as an empty ring to the engine
ROOM_MARGIN = 32


class Encoding(NamedTuple):
    """An engine's packets: ``copy(src, dst, num_bytes)`` (i64, i64, i32 at most MAX_COPY_BYTES) and
    ``fence(addr, value)`` (i64, i32) return their dwords."""

    copy_dwords: int
    fence_dwords: int
    copy: Callable
    fence: Callable


def lo32(value):
    return cast(value, fx.T.i32)


def hi32(value):
    return cast(value >> fx.Int64(32), fx.T.i32)


# SDMA 7.x (gfx12.5), as ZeroEP writes them (csrc/kernels/zero/common/sdma/gfx1250/packets.cuh):
# COPY_LINEAR with npd set, so that its third dword carries the scopes (system for the destination in
# bits 19:18 and the source in 27:26), and a 4-dword FENCE
_SDMA7_OP_COPY = 1
_SDMA7_OP_FENCE = 5
_SDMA7_NPD = 1 << 28
_SDMA7_SCOPE_SYS = 3
_SDMA7_COPY_SCOPES = (_SDMA7_SCOPE_SYS << 18) | (_SDMA7_SCOPE_SYS << 26)


def _sdma7_copy(src, dst, num_bytes):
    return [
        _SDMA7_OP_COPY | _SDMA7_NPD,
        num_bytes - fx.Int32(1),
        _SDMA7_COPY_SCOPES,
        lo32(src),
        hi32(src),
        lo32(dst),
        hi32(dst),
    ]


def _sdma7_fence(addr, value):
    return [_SDMA7_OP_FENCE, lo32(addr), hi32(addr), value]


# SDMA 4.x (gfx9): COPY_LINEAR without scope fields and a 4-dword FENCE, as the KFD SDMA queues of MI355X
# run them
_SDMA4_OP_COPY = 1
_SDMA4_OP_FENCE = 5


def _sdma4_copy(src, dst, num_bytes):
    return [_SDMA4_OP_COPY, num_bytes - fx.Int32(1), 0, lo32(src), hi32(src), lo32(dst), hi32(dst)]


def _sdma4_fence(addr, value):
    return [_SDMA4_OP_FENCE, lo32(addr), hi32(addr), value]


ENCODINGS = {
    "sdma4": Encoding(7, 4, _sdma4_copy, _sdma4_fence),
    "sdma7": Encoding(7, 4, _sdma7_copy, _sdma7_fence),
}


def encoding() -> Encoding:
    """The packet encoding of the target (``TRAITS.sdma_packets``)."""
    enc = ENCODINGS.get(TRAITS.sdma_packets)
    if enc is None:
        raise NotImplementedError(f"the DeepEP V2 SDMA path has no packet encoding for {TRAITS.name}")
    return enc


def copy_bytes() -> int:
    return 4 * encoding().copy_dwords


def fence_bytes() -> int:
    return 4 * encoding().fence_dwords


class Queue:
    """Queue ``index`` (warp-uniform) of the DeviceQueue array at ``queues``, its fields loaded by the
    wave that drives it."""

    def __init__(self, queues, index):
        self.entry = _uniform_i64(_addr(queues, 0, index, QUEUE_WORDS * 8))
        self.ring = self._field(_RING)
        self.ring_bytes = self._field(_RING_BYTES)
        # ring dwords - 1: ring_bytes is a power of two
        self.mask = lo32(self.ring_bytes >> fx.Int64(2)) - fx.Int32(1)
        self.wptr = self._field(_WPTR)
        self.doorbell = self._field(_DOORBELL)
        self.rptr = self._field(_RPTR)
        # the engine has read every packet before it (see the module docstring)
        self.start = self._field(_CURSOR)

    def _field(self, word):
        return _uniform_i64(_ld_sys(self.entry, word, dtype=fx.T.i64))

    def cursor(self):
        """Where the next packet goes (monotonic bytes), when the wave starts on the queue."""
        return self.start

    def set_cursor(self, end):
        _st_sys(self.entry, _CURSOR, end)


def _put_words(q, at, words):
    first = lo32(at >> fx.Int64(2))
    for k, word in enumerate(words):
        _st_sys(q.ring, (first + fx.Int32(k)) & q.mask, fx.Int32(word) if isinstance(word, int) else word)
    return at + fx.Int64(4 * len(words))


def put_copy(q, at, src, dst, num_bytes):
    """A copy packet at byte ``at`` of the queue; returns where the next packet goes."""
    return _put_words(q, at, encoding().copy(src, dst, num_bytes))


def put_fence(q, at, addr, value):
    """A fence packet writing ``value`` to ``addr`` once the packets before it are done."""
    return _put_words(q, at, encoding().fence(addr, value))


def copy_packets(num_bytes):
    """Copy packets ``put_copies`` writes for ``num_bytes`` (i32)."""
    return (num_bytes + fx.Int32(MAX_COPY_BYTES - 1)) // fx.Int32(MAX_COPY_BYTES)


@ASTRewriter.transform
def put_copies(q, at, src, dst, num_bytes):
    """``num_bytes`` (i32) from ``src`` to ``dst`` as ``copy_packets(num_bytes)`` copy packets."""
    end = at
    done = fx.Int32(0)
    while done < num_bytes:
        piece = arith.select(
            num_bytes - done < fx.Int32(MAX_COPY_BYTES), num_bytes - done, fx.Int32(MAX_COPY_BYTES)
        )
        end = put_copy(q, end, src + _i64(done), dst + _i64(done), piece)
        done = done + fx.Int32(MAX_COPY_BYTES)
    return end


@ASTRewriter.transform
def wait_room(q, end, tag):
    """One lane: spin until the engine has read far enough for the ring to hold every packet up to byte
    ``end`` with ROOM_MARGIN to spare. Every packet the queue has before them must have been submitted.
    Up to a ring's worth past ``q.start`` there is room without looking. ``tag`` names the producer in
    the watchdog's report."""
    if end - q.start > q.ring_bytes - fx.Int64(ROOM_MARGIN):
        _poll_room(q, end, tag)


@ASTRewriter.transform
def _poll_room(q, end, tag):
    """``wait_room`` past a ring's worth: poll the engine's read pointer."""
    spin_start = read_clock()
    read = _ld_sys(q.rptr, 0, dtype=fx.T.i64)
    while end - read > q.ring_bytes - fx.Int64(ROOM_MARGIN):
        rocdl.s_sleep(POLL_SLEEP)
        if timed_out(spin_start):
            watchdog_report("[DeepEP FlyDSL V2 SDMA] ring full: tag={} end={} rptr={}\n", tag, end, read)
            spin_start = read_clock()
        read = _ld_sys(q.rptr, 0, dtype=fx.T.i64)


def submit(q, end):
    """One lane, after the wave wrote its packets: hand every packet up to byte ``end`` to the engine --
    the packet stores first, then the write pointer, then the doorbell."""
    wait_mem_all()
    _st_sys(q.wptr, 0, end)
    wait_mem_all()
    _st_sys(q.doorbell, 0, end)
    wait_mem_all()


def finish(q, at, addr, value, tag):
    """One lane, the end of a push from byte ``at``: a fence writing ``value`` to ``addr`` once every packet
    before it is done, submitted, and the cursor kept for the next push."""
    wait_room(q, at + fx.Int64(fence_bytes()), tag)
    end = put_fence(q, at, addr, value)
    submit(q, end)
    q.set_cursor(end)


@ASTRewriter.transform
def wait_value(addr, idx, expected, tag_a, tag_b):
    """Spin, with ``s_sleep``, until the i32 at ``addr[idx]`` reads ``expected``."""
    spin_start = read_clock()
    value = _ld_sys(addr, idx)
    while value != expected:
        rocdl.s_sleep(POLL_SLEEP)
        if timed_out(spin_start):
            watchdog_report(
                "[DeepEP FlyDSL V2 SDMA] wait timeout: a={} b={} value={} expected={}\n",
                tag_a,
                tag_b,
                value,
                expected,
            )
            spin_start = read_clock()
        value = _ld_sys(addr, idx)
