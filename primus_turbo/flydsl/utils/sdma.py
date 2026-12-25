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

"""Kernel-driven SDMA on gfx942 / gfx950: a lane writes copy / fence packets into a KFD SDMA queue's ring and
rings its doorbell, with no host involvement. The queues come from ``SdmaQueues`` in the C++ extension
(``primus_turbo.pytorch.core.sdma``): one per peer, on the engine KFD recommends for that XGMI link, shared by
every user in the process.

Producers: any number of waves, in any kernels, may write into one queue, as in rocSHMEM's anvil
(``projects/rocshmem/src/sdma/anvil_device.hpp``). Two cursors per queue, in uncached device memory: a producer
reserves bytes with a compare-and-swap on the reserve cursor, writes its packets there, and publishes them once
the committed cursor reaches the start of its reservation -- the queue's write pointer, its doorbell, then the
committed cursor -- so the engine sees reservations in order.

Packets are packed tightly: COPY_LINEAR is 7 dwords (28 B) and FENCE 4 dwords (16 B). A zero dword is a
one-dword NOP that costs the engine about 2 us, so packets are not padded. A reservation never straddles the
ring's end: one that would takes the rest of the lap as well, which a single NOP with a dword count skips.
Packets are the gfx9 (SDMA 4.x) layout; gfx12.5 wants npd / scope fields and is not handled here.

A queue runs its packets in order, so a FENCE queued after a copy lands after the copy's data: the receiver of
a copy waits for the fence's value, with ``s_sleep`` between polls. The engine reads memory, not the L2: data a
kernel writes for it to copy must be stored with system scope (cache modifier 19, sc0|sc1|nt) and retired
(``s_waitcnt``) before the packets that copy it are committed.
"""

import flydsl.expr as fx
from flydsl._mlir.dialects import vector
from flydsl.compiler.ast_rewriter import ASTRewriter
from flydsl.expr import arith, rocdl

from primus_turbo.flydsl.utils.buffer_ops import (
    buffer_load,
    buffer_store,
    create_buffer_resource_from_addr,
)
from primus_turbo.flydsl.utils.prims import (
    _readfirstlane_i32,
    atomic_cas,
    cast,
    ld,
    read_clock,
    spin_timed_out,
    st,
)

SDMA_RING_BYTES = 256 * 1024
# Leave this many bytes unused so a full ring does not look empty (rptr == wptr).
SDMA_RING_MARGIN = 32
SDMA_COPY_BYTES = 28
SDMA_FENCE_BYTES = 16
# int64 words per peer of SharedSdmaQueues.table(): ring, rptr / wptr / doorbell addresses, reserve and
# committed cursor addresses
SDMA_QUEUE_WORDS = 6
# the count field of COPY_LINEAR is 30 bits (bytes - 1); kept a multiple of 32 bytes (ROCr)
SDMA_MAX_COPY_BYTES = 0x3FFFFFE0
# s_sleep argument between polls: 64 clocks each
SDMA_POLL_SLEEP = 2

_OP_COPY = 1
_OP_FENCE = 5
# NOP with the count of dwords it skips after its header in bits 16..29
_NOP_COUNT_SHIFT = 16


def _lo(value):
    return fx.arith.ArithValue(fx.arith.trunci(fx.T.i32, fx.as_ir_value(value)), signed=False)


def _hi(value):
    v = fx.arith.ArithValue(fx.as_ir_value(value), signed=False)
    return fx.arith.ArithValue(fx.arith.trunci(fx.T.i32, fx.as_ir_value(v >> fx.Int64(32))), signed=False)


def _i64(value):
    return fx.arith.ArithValue(fx.arith.extui(fx.T.i64, fx.as_ir_value(value)), signed=True)


def _ld_sys(addr, idx=0, dtype=None):
    return ld(addr, fx.Int32(idx) if isinstance(idx, int) else idx, scope="sys", dtype=dtype)


def _st_sys(addr, idx, value):
    st(addr, fx.Int32(idx) if isinstance(idx, int) else idx, value, scope="sys")


def _wait_mem_all():
    rocdl.s_waitcnt(0)


def load_queue(table_res, dest):
    """The queue to rank ``dest`` from a ``SharedSdmaQueues.table()`` buffer resource: ``(ring, rptr, wptr,
    doorbell, reserve cursor, committed cursor)`` addresses, i64."""
    base = dest * fx.Int32(SDMA_QUEUE_WORDS)
    return tuple(
        buffer_load(table_res, base + fx.Int32(k), vec_width=1, dtype=fx.T.i64)
        for k in range(SDMA_QUEUE_WORDS)
    )


def readfirstlane_i64(value):
    """A wave-uniform i64 (e.g. a reservation one lane made) in every lane."""
    lo = _i64(_readfirstlane_i32(_lo(value)))
    hi = _i64(_readfirstlane_i32(_hi(value)))
    return (hi << fx.Int64(32)) | lo


def copy_packet(src, dst, num_bytes):
    """COPY_LINEAR of ``num_bytes`` (i32, at most SDMA_MAX_COPY_BYTES) from ``src`` to ``dst`` (i64).

    Seven dwords; do not pad with a trailing zero (that would be a 1-dword NOP).
    """
    return [
        fx.Int32(_OP_COPY),
        num_bytes - fx.Int32(1),
        fx.Int32(0),
        _lo(src),
        _hi(src),
        _lo(dst),
        _hi(dst),
    ]


def fence_packet(addr, value):
    """FENCE: the engine writes the dword ``value`` to ``addr`` (i64) once the packets before it are done.

    Four dwords; do not pad with trailing zeros.
    """
    return [
        fx.Int32(_OP_FENCE),
        _lo(addr),
        _hi(addr),
        value,
    ]


def _as_i32(value):
    return fx.as_ir_value(fx.Int32(value) if isinstance(value, int) else value)


def write_words(ring, at, words, num_words: int):
    """Store ``num_words`` dwords of ``words`` at monotonic byte offset ``at`` (dword-aligned, contiguous in the
    ring). Uses a vec4 store for each full group of four, then scalar stores for the rest. The ring is uncached
    memory, so plain stores reach the engine."""
    res = create_buffer_resource_from_addr(ring, num_records_bytes=SDMA_RING_BYTES)
    word = cast(at & fx.Int64(SDMA_RING_BYTES - 1), fx.T.i32) // fx.Int32(4)
    full = num_words // 4
    for half in range(full):
        vec = vector.from_elements(
            fx.T.vec(4, fx.T.i32), [_as_i32(w) for w in words[4 * half : 4 * half + 4]]
        )
        buffer_store(vec, res, word + fx.Int32(4 * half))
    for k in range(full * 4, num_words):
        buffer_store(_as_i32(words[k]), res, word + fx.Int32(k))


@ASTRewriter.transform
def reserve(ring, reserve_addr, rptr_addr, num_bytes):
    """One lane: ``num_bytes`` (i64) of the ring for this producer, taken with a compare-and-swap on the reserve
    cursor at ``reserve_addr`` (i64, monotonic bytes) once the engine has read far enough to make room (at most
    SDMA_RING_BYTES - SDMA_RING_MARGIN outstanding: a full ring reads as empty). A reservation that would
    straddle the ring's end takes the rest of the lap too, filled with one counted NOP. Returns ``(base, at)``:
    where the reservation starts, and where its packets go."""
    room = fx.Int64(SDMA_RING_BYTES - SDMA_RING_MARGIN)
    spin_start = read_clock()
    read = _ld_sys(rptr_addr, 0, dtype=fx.T.i64)
    cur = _ld_sys(reserve_addr, 0, dtype=fx.T.i64)
    base = cur
    pad = fx.Int64(0)
    taken = fx.Int32(0)
    while taken == fx.Int32(0):
        pos = cur & fx.Int64(SDMA_RING_BYTES - 1)
        tail = fx.Int64(SDMA_RING_BYTES) - pos
        pad = arith.select(num_bytes > tail, tail, fx.Int64(0))
        new = cur + pad + num_bytes
        if new - read > room:
            rocdl.s_sleep(SDMA_POLL_SLEEP)
            if spin_timed_out(spin_start):
                fx.printf("[SDMA] ring full: end={} rptr={}\n", new, read)
                spin_start = read_clock()
            read = _ld_sys(rptr_addr, 0, dtype=fx.T.i64)
        else:
            old, swapped = atomic_cas(reserve_addr, fx.Int32(0), cur, new)
            if swapped:
                base = cur
                taken = fx.Int32(1)
            else:
                if spin_timed_out(spin_start):
                    fx.printf("[SDMA] reserve retries: cur={} seen={} want={}\n", cur, old, new)
                    spin_start = read_clock()
            cur = old
    if pad != fx.Int64(0):
        dwords = cast(pad, fx.T.i32) // fx.Int32(4)
        write_words(ring, base, [(dwords - fx.Int32(1)) << fx.Int32(_NOP_COUNT_SHIFT)], 1)
    return base, base + pad


@ASTRewriter.transform
def commit(wptr_addr, doorbell_addr, committed_addr, base, end, reserve_addr, tag):
    """One lane: publish the packets of the reservation ``base..end`` once every earlier reservation is published
    (the committed cursor at ``committed_addr`` reaches ``base``): the packet stores first, then the queue's
    write pointer, the doorbell and the committed cursor. The packet stores of the whole wave retire first, so
    every lane of the wave may have written packets of the reservation. ``tag`` names the producer in the
    watchdog's report."""
    _wait_mem_all()
    spin_start = read_clock()
    seen = _ld_sys(committed_addr, 0, dtype=fx.T.i64)
    while seen != base:
        rocdl.s_sleep(SDMA_POLL_SLEEP)
        if spin_timed_out(spin_start):
            fx.printf(
                "[SDMA] commit waits: tag={} committed={} base={} end={} reserved={}\n",
                tag,
                seen,
                base,
                end,
                _ld_sys(reserve_addr, 0, dtype=fx.T.i64),
            )
            spin_start = read_clock()
        seen = _ld_sys(committed_addr, 0, dtype=fx.T.i64)
    _st_sys(wptr_addr, 0, end)
    _wait_mem_all()
    _st_sys(doorbell_addr, 0, end)
    _wait_mem_all()
    _st_sys(committed_addr, 0, end)
    _wait_mem_all()


@ASTRewriter.transform
def wait_value(addr, idx, expected, tag_a, tag_b):
    """Spin, with ``s_sleep``, until the i32 at ``addr[idx]`` reads ``expected``."""
    spin_start = read_clock()
    value = _ld_sys(addr, idx)
    while value != expected:
        rocdl.s_sleep(SDMA_POLL_SLEEP)
        if spin_timed_out(spin_start):
            fx.printf("[SDMA] wait timeout: a={} b={} value={} expected={}\n", tag_a, tag_b, value, expected)
            spin_start = read_clock()
        value = _ld_sys(addr, idx)
