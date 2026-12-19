###############################################################################
# SPDX-License-Identifier: Apache-2.0
#
# Copyright (c) 2025, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2025 FlyDSL Project Contributors
#
# Adapted from FlyDSL (https://github.com/ROCm/FlyDSL)
# Modified by the Primus-Turbo team.
#
# This file is distributed under the Apache License 2.0 (see LICENSE-APACHE),
# not the MIT license that covers the rest of Primus-Turbo (see LICENSE).
###############################################################################

"""DeepEP intranode dispatch / combine, V2 (FlyDSL): direct writes into fixed slots.

V1 streams every (channel, rank) pair through a ring buffer, one chunk per head / tail handshake,
and the receiver copies the ring into ``recv_x``. V2 drops the rings: every token has a fixed slot
on each rank it goes to, so a sender writes it there directly and never waits for a receiver.

Dispatch. A token's slot on rank ``d`` is our rank's offset in ``d``'s receive order (the rank
prefix matrix of the notify) plus its index in our stream of tokens to ``d`` -- the same order the
V1 receiver produces, so ``recv_x`` and every per-token output match V1 exactly. Each block owns
one channel (a contiguous token range); it scans the range a tile at a time for the per-destination
indices (also returned as ``send_head``), then each warp loads a token's row once and stores it to
every rank the token goes to -- our own rank's straight into the outputs, the others' into their
heap, where a row's slot ends in the token's metadata (source index, top-k indices and weights,
scales). The metadata goes with the row's last store, so no store of its own trails the row, in one
form for every peer: each receiver keeps the top-k entries of its own experts. When its rows are
visible, the block tells each rank how many rows its channel sent there;
then it copies, from our heap into the outputs, the rows the same channel of every other rank sent
us, as soon as that rank's count is in.

Combine. The rows ``x`` of the dispatch's receive order go back to their source rank, each with
its top-k weights, into a compact region laid out as [destination rank][index in the source's
stream to it], so the slot of (rank ``r``, token ``t``) on the source is
``base_r + send_head[t, r]``; our own rows stay in ``x``. Once a row has landed its pusher raises
the slot's flag to this combine's epoch. Each rank sums the rows of its own tokens (bias first,
then ranks in ascending order, as the HIP and V1 kernels add them) as soon as their flags are up:
warps claim tokens in order from a queue, some from the start of the kernel and the pushers once
they are done, so the reduce overlaps the push and no rank waits for all the others.

On gfx1250 the rows move through LDS with the Tensor Data Mover (one load, a store per
destination); elsewhere a warp copies them through VGPRs.

Ordering is the V1 cheap fence: the heap is uncached, payload stores carry SCOPE_SYS
(``SYS_STORE``), and a warp waits for its own stores before it publishes a count or raises a flag;
the readers load with ``SYS_LOAD``.

SDMA (``Buffer(v2_sdma=V2SdmaConfig(...))``, for the combine and optionally the dispatch; gfx1250, and
gfx950 where V2 itself is opt-in). The rows that go to other ranks move with the SDMA engines instead
(``sdma.py``), one queue per peer, which warp ``p`` of block 0 drives for the ``p``-th peer; our own rows
and, in the dispatch, every row's metadata still go through the CUs. The dispatch copies each row to its
slot and, every ``sdma_chunk_rows`` rows and after the last, queues a fence that raises our landed count
on the destination (DISPATCH_LANDED_OFFSET); a receiver copies a row once the landed count covers it and,
with TDM, the channel's count (its metadata) does, without TDM its flag is up (ROW_FLAGS). The combine
copies a block of ``sdma_chunk_rows`` consecutive rows and their weights at a time, then a fence raises
the block's first flag, which the reducers wait for. A last fence per queue marks the call sent
(SDMA_SENT_OFFSET) and the kernel waits for it before it ends, after which its inputs may be reused.

Heap layout (byte offsets, the same on every rank): ``[0, META_BYTES)`` the notify's scratch, then
the received channel offsets, the dispatch row counts and the combine's row flags, then from
``DATA_OFFSET`` the dispatch region in the first half of the rest and the combine region in the
second half.
"""

import functools

import flydsl.compiler as flyc
import flydsl.expr as fx
from flydsl._mlir import ir
from flydsl._mlir.dialects import llvm, vector
from flydsl.compiler.ast_rewriter import ASTRewriter
from flydsl.expr import arith, range_constexpr, rocdl
from flydsl.expr.rocdl import tdm_ops

import primus_turbo.common.envs as envs
from primus_turbo.flydsl.deep_ep import sdma
from primus_turbo.flydsl.deep_ep.arch import TRAITS
from primus_turbo.flydsl.deep_ep.common import (
    IS_GFX1250,
    SYS_LOAD,
    SYS_STORE,
    WARP_SIZE,
    _addr,
    _channel_task_range,
    _copy_row,
    _ld_sys,
    _load_lane_ptr,
    _load_ptr,
    _load_u8,
    _st_sys,
    _uniform_i64,
    barrier_block,
    ld_lds,
    lds_base,
    load_i32,
    load_index,
    read_clock,
    st_lds,
    tensor_addr,
    timed_out,
    timed_out_at,
    wait_mem_all,
    watchdog_report,
)
from primus_turbo.flydsl.deep_ep.notify_kernel import NOTIFY_THREADS
from primus_turbo.flydsl.utils.buffer_ops import (
    buffer_load,
    buffer_store,
    create_buffer_resource,
    create_buffer_resource_from_addr,
)
from primus_turbo.flydsl.utils.prims import (
    _i64,
    _readfirstlane_i32,
    _readlane_i32,
    atomic_add,
)

NUM_THREADS = 1024
NUM_WARPS = NUM_THREADS // WARP_SIZE
# SDMA: warp p of one block drives the queue to the p-th peer
SDMA_MAX_RANKS = NUM_WARPS + 1

META_BYTES = 64 * 1024
# int32 [num_ranks][num_channels]: where each source's channel starts in its receive block
RECV_CHANNEL_OFFSET_OFFSET = META_BYTES + 4096
MAX_CHANNELS = 1024
# int32 [num_ranks][num_channels]: how far each source's channel has sent its rows here
TAILS_OFFSET = 128 * 1024
# int32 per combine slot: the epoch of the combine whose row has landed there
COMBINE_FLAGS_OFFSET = 256 * 1024
COMBINE_FLAGS_BYTES = 4 << 20
# combine push-done marks: int32 [source rank][push warp of the source for this rank], in the end of the
# combine flags: the epoch of the combine in which that warp's rows have all landed
COMBINE_DONE_BYTES = 8 * 32768 * 4
COMBINE_DONE_OFFSET = COMBINE_FLAGS_OFFSET + COMBINE_FLAGS_BYTES - COMBINE_DONE_BYTES
# SDMA (V2SdmaConfig.dispatch_chunk_rows), int32 [num_ranks]: how many of each source's dispatch rows have
# landed here, ``epoch << TAIL_EPOCH_SHIFT | rows`` from the start of its stream to us, written by a fence
# of the source's queue after the rows' copies
DISPATCH_LANDED_OFFSET = 192 * 1024
# SDMA, int32 [2 * num_ranks]: the sent marks of our own queues, the combine's then the dispatch's: the
# epoch of the last call whose packets the engine has all run, so that the call's inputs may be reused
SDMA_SENT_OFFSET = DISPATCH_LANDED_OFFSET + 256
# int32 per received dispatch row, without TDM only (ROW_FLAGS): the epoch of the dispatch whose row and
# metadata slot have landed there, 0 once the row is copied out; a word that only ever holds these, since the
# slots move with every call's row stride and their bytes may hold anything
DISPATCH_FLAGS_OFFSET = COMBINE_FLAGS_OFFSET + COMBINE_FLAGS_BYTES
DISPATCH_FLAGS_BYTES = 0 if IS_GFX1250 else 4 << 20
DATA_OFFSET = DISPATCH_FLAGS_OFFSET + DISPATCH_FLAGS_BYTES
assert RECV_CHANNEL_OFFSET_OFFSET + 8 * MAX_CHANNELS * 4 <= TAILS_OFFSET
assert TAILS_OFFSET + 8 * MAX_CHANNELS * 4 <= DISPATCH_LANDED_OFFSET
assert DISPATCH_LANDED_OFFSET + 8 * 4 <= SDMA_SENT_OFFSET
assert SDMA_SENT_OFFSET + 2 * 8 * 4 <= COMBINE_FLAGS_OFFSET

# a warp loads at most this much of a row before storing it, which bounds the VGPRs of a copy: into a
# peer's heap (ArchTraits.v2_copy_piece_bytes), and from our own heap into the outputs, where a warp only
# waits for local stores and a larger piece keeps more of its loads in flight
FANOUT_PIECE_BYTES = TRAITS.v2_copy_piece_bytes
RECV_COPY_PIECE_BYTES = 8 * 1024
# rows move global -> LDS -> global through the Tensor Data Mover: a warp copy of the row
# through VGPRs caps how much each CU keeps in flight, and with it the bandwidth per CU
USE_TDM = IS_GFX1250
# A TDM op in flight when the queue is evicted (a context save and restore; the KFD evicts every queue of
# a process e.g. when NUMA balancing unmaps host pages registered with the GPU, every few seconds) can be
# lost: the wave resumes past it with nothing outstanding, s_wait_tensorcnt does not wait for it, a load
# leaves the LDS buffer as it was and a store never lands. PRIMUS_TURBO_DEEPEP_V2_TDM_GUARD=redo / all makes
# the dispatch and the combine's push move a row again when its TDM ops took more than TDM_REDO_TICKS of the
# realtime counter (read_clock, 100 MHz); the default "off" assumes that the process's GPU queues are not
# evicted. An
# eviction takes milliseconds, a row tens of microseconds. Not the shader cycle counter: it belongs to the
# unit a wave runs on, mostly stands still while the queues are evicted and the wave comes back to the
# same unit, and jumps when it comes back to another, so about 4 in 10 evictions looked shorter than the
# threshold. Sources do not change during a call and nobody reads a row before its flag or the channel's
# count is published, so moving it twice is harmless; the combine checks each row before its flag goes up.
TDM_REDO_TICKS = 50_000
# a row moves at most this many times more, the last pass kept however long it took: with no cap, a row
# whose move alone took longer than TDM_REDO_TICKS would be moved for ever, and nothing in the loop traps
TDM_REDO_MAX = 8
# LDS a block can allocate on gfx1250
MAX_LDS_BYTES = 320 * 1024
# combine: tokens a warp claims from the reduce queue at a time. A claim waits for the rows of all its
# tokens, which come from different source ranks whose pushes do not end together, so one late row holds
# up the whole claim: one token a claim. REDUCE_GRAB_TOKENS x num_ranks lanes must fit a wave
REDUCE_GRAB_TOKENS = 1


def _tdm_row(lds_addr, global_addr, num_bytes):
    """TDM descriptor moving one ``num_bytes`` row between LDS ``lds_addr`` (i32) and global
    ``global_addr`` (i64), as a 1 x n tile of 8-byte elements; both must be wave-uniform."""
    elems = num_bytes // 8
    assert num_bytes % 8 == 0 and elems < (1 << 16)
    i32 = fx.T.i32
    addr = fx.arith.ArithValue(fx.as_ir_value(global_addr), signed=False)
    lo = fx.arith.trunci(i32, fx.as_ir_value(addr))
    hi = fx.arith.ArithValue(fx.arith.trunci(i32, fx.as_ir_value(addr >> fx.Int64(32))), signed=False)
    hi = hi | fx.Int32(-(1 << 31))  # descriptor type 2 in [31:30]
    group0 = vector.from_elements(
        fx.T.vec(4, i32),
        [fx.as_ir_value(v) for v in (fx.Int32(1), lds_addr, lo, hi)],
    )
    words = (
        3 << 16,  # 8-byte elements
        (elems & 0xFFFF) << 16,  # tensor dim0 [15:0]
        (elems >> 16) | (1 << 16),  # tensor dim0 [31:16], tensor dim1 = 1
        elems << 16,  # tile dim0
        1,  # tile dim1
        elems,  # dim0 stride
        0,
        0,
    )
    group1 = vector.from_elements(fx.T.vec(8, i32), [fx.as_ir_value(fx.Int32(w)) for w in words])
    return tdm_ops.TDMDescriptor2D(dgroup0=group0, dgroup1=group1)


def _tdm_desc_wait(desc, asm_string):
    """``asm_string`` with ``desc`` as its operands: the descriptor's SGPRs hold it at that point."""
    llvm.inline_asm(
        res=None,
        operands_=[fx.as_ir_value(desc.dgroup0), fx.as_ir_value(desc.dgroup1)],
        asm_string=asm_string,
        constraints="s,s,~{memory}",
        has_side_effects=True,
    )


def _tdm_op(op, lds_addr, global_addr, num_bytes, **kwargs):
    """TDM ``op`` (load or store) of one ``num_bytes`` row between LDS ``lds_addr`` and ``global_addr``
    (``_tdm_row``), then an ``s_wait_xcnt 0`` until the op has read its descriptor. The compiler emits none
    after a TDM op, and the dispatch rewrote a descriptor's SGPRs within a few instructions of the op that
    reads them, which faulted about once in 6000 cached dispatches at EP4 on an address twice a row's (none
    in about 96000 with the wait, at no measured cost)."""
    desc = _tdm_row(lds_addr, global_addr, num_bytes)
    op(desc, **kwargs)
    _tdm_desc_wait(desc, "s_wait_xcnt 0x0")


def _tdm_load(lds_addr, global_addr, num_bytes, **kwargs):
    _tdm_op(tdm_ops.tensor_load_2d, lds_addr, global_addr, num_bytes, **kwargs)


def _tdm_store(lds_addr, global_addr, num_bytes, **kwargs):
    _tdm_op(tdm_ops.tensor_store_2d, lds_addr, global_addr, num_bytes, **kwargs)


def _tdm_moved(start, redo_ticks: int):
    """After a tensor_wait(0): 1 if the TDM ops issued since ``read_clock()`` read ``start`` took at most
    ``redo_ticks`` (TDM_REDO_TICKS), so cannot have been lost to an eviction, else 0. The range test holds
    whether the compares come out signed or not."""
    delta = read_clock() - start
    in_time = (delta >= fx.Int64(0)) & (delta <= fx.Int64(redo_ticks))
    return arith.select(in_time, fx.Int32(1), fx.Int32(0))


def _tdm_pass_done(start, passes, redo_ticks: int, redo_max: int, redo: bool):
    """After the tensor_wait(0) that ends pass ``passes`` (1 for the first) of a row's TDM ops, issued after
    ``read_clock()`` read ``start``: 1 if that pass was in time (``_tdm_moved``) or the row has already been
    moved ``redo_max`` times more (TDM_REDO_MAX), else 0. With the timed redo disabled, every first pass is
    accepted."""
    if fx.const_expr(not redo):
        return fx.Int32(1)
    return arith.select(passes > fx.Int32(redo_max), fx.Int32(1), _tdm_moved(start, redo_ticks))


@ASTRewriter.transform
def _tdm_load_checked(lds_addr, global_addr, num_bytes: int, sys_load: bool, check: bool):
    """``_tdm_load`` of ``num_bytes`` from ``global_addr`` into LDS ``lds_addr`` and a tensor_wait(0), issued
    again until LDS holds what ``global_addr`` does at 32 words from the first to the last (a lane each, read
    beside the load; ``sys_load``: system scope, for a heap the peers write). An eviction can drop a queued
    TDM load, all of it or a part, after s_wait_tensorcnt, and the warp would store its buffer's previous
    contents; the redo (TDM_REDO_TICKS) moves the row again after an eviction, this check does not depend
    on how long the wave was away. A TDM load that follows outstanding stores is lost far more often. With
    ``check`` false, issue the load once. A check that keeps failing goes to the watchdog: taking the load
    anyway would let the stale row through."""
    if fx.const_expr(not check):
        if fx.const_expr(sys_load):
            _tdm_load(lds_addr, global_addr, num_bytes, cache_policy=SYS_LOAD)
        else:
            _tdm_load(lds_addr, global_addr, num_bytes)
        tdm_ops.tensor_wait(0)
        return
    lane_id = fx.thread_idx.x % fx.Int32(WARP_SIZE)
    check_word = (lane_id * fx.Int32(num_bytes // 4 - 1)) // fx.Int32(WARP_SIZE - 1)
    landed = fx.Int32(0)
    spin_start = read_clock()
    while landed == fx.Int32(0):
        if fx.const_expr(sys_load):
            _tdm_load(lds_addr, global_addr, num_bytes, cache_policy=SYS_LOAD)
            expected = _ld_sys(global_addr, check_word)
        else:
            _tdm_load(lds_addr, global_addr, num_bytes)
            expected = load_i32(
                create_buffer_resource_from_addr(global_addr, num_records_bytes=num_bytes), check_word
            )
        tdm_ops.tensor_wait(0)
        stale = _popc(_ballot(ld_lds(lds_addr, check_word) != expected)) > fx.Int32(0)
        landed = arith.select(stale, fx.Int32(0), fx.Int32(1))
        if landed == fx.Int32(0):
            if timed_out(spin_start):
                watchdog_report(
                    "[DeepEP FlyDSL V2] TDM load check timeout: bytes={} word={} expected={}\n",
                    fx.Int32(num_bytes),
                    check_word,
                    expected,
                )
                spin_start = read_clock()


def _align(value, alignment):
    return (value + alignment - 1) // alignment * alignment


def _regions(first_offset, capacity, regions):
    layout = {}
    offset = first_offset
    for name, slot_bytes in regions:
        layout[name] = offset
        offset = _align(offset + capacity * slot_bytes, 16)
    return layout, offset


def _half_bytes(num_nvl_bytes):
    return (num_nvl_bytes - DATA_OFFSET) // 2 // 4096 * 4096


def dispatch_v2_meta_bytes(num_topk, topk_idx_bytes, num_scales):
    """A received row's metadata in the heap: its source index, top-k indices and weights and scales, in a
    slot of whole 128-byte lines right behind the row."""
    return _align(4 + num_topk * (topk_idx_bytes + 4) + num_scales * 4, 128)


def _meta_steps(meta_bytes):
    """Warp-wide passes over a metadata slot, a word a lane: one on wave32, where a slot is whole 128-byte
    lines; on wave64 a pass covers 256 bytes, so the last one may run past the slot."""
    return -(-meta_bytes // (4 * WARP_SIZE))


def _meta_words(num_topk, topk_idx_bytes):
    """First i32 words of the top-k indices, the top-k weights and the scales in a metadata slot (word 0 is
    the source index)."""
    weights = 1 + num_topk * (topk_idx_bytes // 4)
    return 1, weights, weights + num_topk


@functools.lru_cache(maxsize=None)
def dispatch_v2_layout(num_nvl_bytes, hidden_bytes, num_topk, topk_idx_bytes, num_scales):
    """``({"x", "meta": offset, "stride": bytes}, capacity in tokens)`` of the dispatch receive region: a slot
    a row, ``stride`` apart, each the row and then its metadata (``dispatch_v2_meta_bytes``); ``meta`` is row
    0's metadata."""
    half = _half_bytes(num_nvl_bytes)
    stride = hidden_bytes + dispatch_v2_meta_bytes(num_topk, topk_idx_bytes, num_scales)
    regions = (("x", stride),)
    capacity = max(0, (half - 16 * len(regions)) // stride)
    if DISPATCH_FLAGS_BYTES:
        capacity = min(capacity, DISPATCH_FLAGS_BYTES // 4)
    layout, end = _regions(DATA_OFFSET, capacity, regions)
    assert end <= DATA_OFFSET + half
    layout.update(meta=layout["x"] + hidden_bytes, stride=stride)
    return layout, capacity


def combine_v2_slot_bytes(hidden_bytes, num_topk):
    """A combine slot: the row, then its top-k weights, so one TDM store moves both; slots start on
    128-byte boundaries, as TDM stores want."""
    return _align(hidden_bytes + num_topk * 4, 128)


@functools.lru_cache(maxsize=None)
def combine_v2_layout(num_nvl_bytes, hidden_bytes, num_topk, sdma=False):
    """``({region: offset}, capacity in rows)`` of the combine receive region. Under ``sdma`` the rows and
    their top-k weights are two packed regions, so that one copy moves a block of rows and another their
    weights."""
    half = _half_bytes(num_nvl_bytes)
    if sdma:
        regions = (("x", hidden_bytes), ("topk_weights", num_topk * 4))
    else:
        regions = (("x", combine_v2_slot_bytes(hidden_bytes, num_topk)),)
    capacity = max(0, (half - 16 * len(regions)) // sum(b for _, b in regions))
    layout, end = _regions(DATA_OFFSET + half, capacity, regions)
    assert end <= DATA_OFFSET + 2 * half
    # the combine's TDM push stores whole slots, so they have to start on 128-byte blocks (_make_combine_v2)
    assert sdma or layout["x"] % 128 == 0
    return layout, capacity


# ── Wave helpers ─────────────────────────────────────────────────────────────


def _ballot(pred):
    """Lanes where ``pred`` holds, as a WARP_SIZE-bit mask."""
    mask_type = ir.IntegerType.get_signless(WARP_SIZE)
    return fx.arith.ArithValue(rocdl.ballot(mask_type, fx.as_ir_value(pred)), signed=False)


def _popc(mask):
    count = fx.arith.ArithValue(llvm.intr_ctpop(fx.as_ir_value(mask)), signed=False)
    if WARP_SIZE == 64:
        count = fx.arith.ArithValue(fx.arith.trunci(fx.T.i32, fx.as_ir_value(count)), signed=True)
    return fx.arith.ArithValue(fx.as_ir_value(count), signed=True)


def _lanes_below(mask):
    """Set bits of ``mask`` in the lanes below this one."""
    i32 = fx.Int32.ir_type
    if WARP_SIZE == 32:
        return fx.arith.ArithValue(
            rocdl.mbcnt_lo(i32, fx.as_ir_value(mask), fx.Int32(0).ir_value()), signed=True
        )
    m = fx.arith.ArithValue(fx.as_ir_value(mask), signed=False)
    lo = fx.arith.trunci(fx.T.i32, fx.as_ir_value(m))
    hi = fx.arith.trunci(fx.T.i32, fx.as_ir_value(m >> fx.Int64(32)))
    count = rocdl.mbcnt_lo(i32, lo, fx.Int32(0).ir_value())
    return fx.arith.ArithValue(rocdl.mbcnt_hi(i32, hi, count), signed=True)


def _signed(value):
    return fx.arith.ArithValue(fx.as_ir_value(value), signed=True)


def _uniform_load_i32(res, idx):
    return _readfirstlane_i32(load_i32(res, idx))


def _rank_prefix(rank_prefix_res, num_ranks: int, s: int, r):
    """``rank_prefix[s][r]``, the tokens of ranks ``0..s`` that rank ``r`` receives; 0 for ``s < 0``."""
    if s < 0:
        return fx.Int32(0)
    return _uniform_load_i32(rank_prefix_res, fx.Int32(s * num_ranks) + r)


def _fanout_row(dst_resources, src_res, num_bytes):
    """Warp copy of one row from ``src_res`` to every resource of ``dst_resources``, each load
    issued once. A resource with no records drops its stores, which is how a caller skips a rank."""
    lane_word = (fx.thread_idx.x % fx.Int32(WARP_SIZE)) * fx.Int32(4)
    num_words = num_bytes // 4
    step_words = WARP_SIZE * 4
    piece_words = FANOUT_PIECE_BYTES // 4
    for piece in range_constexpr(0, num_words, piece_words):
        piece_end = min(piece + piece_words, num_words)
        offsets = []
        for word in range_constexpr(piece, piece_end, step_words):
            offset = fx.Int32(word) + lane_word
            if word + step_words > piece_end:
                # lanes past the row read 0 and store nothing
                offset = arith.select(offset < fx.Int32(piece_end), offset, fx.Int32(num_words))
            offsets.append(offset)
        values = [buffer_load(src_res, o, vec_width=4, dtype=fx.T.i32) for o in offsets]
        for dst in dst_resources:
            for o, v in zip(offsets, values):
                buffer_store(v, dst, o, cache_modifier=SYS_STORE)


# ── dispatch ─────────────────────────────────────────────────────────────────

# what a (source rank, channel) stream publishes to its destination: ``epoch << 20 | done << 19 |
# rows sent so far``; the epoch tells this dispatch's values from a previous one's
TAIL_EPOCH_SHIFT = 20
TAIL_DONE_BIT = 1 << 19
TAIL_ROWS_MASK = TAIL_DONE_BIT - 1
MAX_EPOCH = (1 << 11) - 1
# Without TDM, a channel of one tile copies its received rows out of the heap as each row lands: the
# dispatch raises a peer row's flag (DISPATCH_FLAGS_OFFSET) to the call's epoch once the row and its
# metadata slot have landed, and every warp of the block, done sending, claims rows from per-source
# counters in LDS (_drain_received). A receiver clears each flag it consumes, so every flag is 0 when a
# dispatch starts. The channel start offsets carry the epoch above FLAG_VALUE_MASK, so that a block knows
# each source's rows before any tail. A channel of more tiles waits for the tails instead.
ROW_FLAGS = not USE_TDM
FLAG_VALUE_MASK = (1 << TAIL_EPOCH_SHIFT) - 1


@ASTRewriter.transform
def _copy_received_x(
    local,
    layout,
    outputs,
    row,
    hidden_bytes: int,
    row_lds,
    row_buffer_bytes: int,
    redo_ticks: int,
    redo_max: int,
    redo: bool,
    load_check: bool,
):
    """``_tdm_copy_received_x``, repeated until a pass of it was in time or it reached the cap (see
    TDM_REDO_TICKS, TDM_REDO_MAX)."""
    moved = fx.Int32(0)
    passes = fx.Int32(0)
    while moved == fx.Int32(0):
        start = read_clock()
        _tdm_copy_received_x(local, layout, outputs, row, hidden_bytes, row_lds, row_buffer_bytes, load_check)
        tdm_ops.tensor_wait(0)
        passes = passes + fx.Int32(1)
        moved = _tdm_pass_done(start, passes, redo_ticks, redo_max, redo)


@ASTRewriter.transform
def _tdm_copy_received_x(
    local, layout, outputs, row, hidden_bytes: int, row_lds, row_buffer_bytes: int, load_check: bool
):
    """Received row ``row``'s data from the heap into the output through the warp's LDS row buffer."""
    for p in range_constexpr(0, hidden_bytes, row_buffer_bytes):
        piece = min(row_buffer_bytes, hidden_bytes - p)
        tdm_ops.tensor_wait(0)
        _tdm_load_checked(
            row_lds,
            _uniform_i64(_addr(local, layout["x"] + p, row, layout["stride"])),
            piece,
            True,
            load_check,
        )
        _tdm_store(row_lds, _uniform_i64(_addr(outputs["x"], p, row, hidden_bytes)), piece)


@ASTRewriter.transform
def _send_x_row(
    row_lds,
    x_base,
    t,
    hidden_bytes: int,
    row_buffer_bytes: int,
    dst_x,
    rows,
    routed,
    is_peer,
    is_own,
    meta_values,
    meta_bytes: int,
    slot_bytes: int,
    redo_ticks: int,
    redo_max: int,
    redo: bool,
    load_check: bool,
    peer_rows: bool = True,
):
    """``_tdm_send_row`` (``_tdm_send_own_row`` without ``peer_rows``: the SDMA engines carry the rows to
    the peers), repeated until a pass of it was in time or it reached the cap (see TDM_REDO_TICKS,
    TDM_REDO_MAX)."""
    send = _tdm_send_row if peer_rows else _tdm_send_own_row
    moved = fx.Int32(0)
    passes = fx.Int32(0)
    while moved == fx.Int32(0):
        start = read_clock()
        send(
            row_lds,
            x_base,
            t,
            hidden_bytes,
            row_buffer_bytes,
            dst_x,
            rows,
            routed,
            is_peer,
            is_own,
            meta_values,
            meta_bytes,
            slot_bytes,
            load_check,
        )
        tdm_ops.tensor_wait(0)
        passes = passes + fx.Int32(1)
        moved = _tdm_pass_done(start, passes, redo_ticks, redo_max, redo)


@ASTRewriter.transform
def _tdm_send_row(
    row_lds,
    x_base,
    t,
    hidden_bytes: int,
    row_buffer_bytes: int,
    dst_x,
    rows,
    routed,
    is_peer,
    is_own,
    meta_values,
    meta_bytes: int,
    slot_bytes: int,
    load_check: bool,
):
    """Token ``t``'s row of x, loaded once a piece at a time into the warp's LDS row buffer and stored from
    there to row ``rows[d]`` of every destination ``d`` it is ``routed`` to. A peer (``is_peer[d]``) gets it
    into its heap slot (``slot_bytes`` apart) with the token's metadata slot behind it (``meta_values``: a
    word a lane, a value per WARP_SIZE words), which goes with the row's last piece when the buffer has room
    for both; our own rank (``is_own[d]``) gets the row alone into the output."""
    lane_id = fx.thread_idx.x % fx.Int32(WARP_SIZE)
    num_pieces = (hidden_bytes + row_buffer_bytes - 1) // row_buffer_bytes
    attach = hidden_bytes - (num_pieces - 1) * row_buffer_bytes + meta_bytes <= row_buffer_bytes
    for i in range_constexpr(num_pieces):
        p = i * row_buffer_bytes
        piece = min(row_buffer_bytes, hidden_bytes - p)
        with_meta = attach and i == num_pieces - 1
        # the previous stores are done with the buffer
        tdm_ops.tensor_wait(0)
        _tdm_load_checked(row_lds, _uniform_i64(_addr(x_base, p, t, hidden_bytes)), piece, False, load_check)
        if fx.const_expr(with_meta):
            # only once the load is in: LDS stores issued just before a TDM load were followed by a lost load
            # under evictions
            for u in range_constexpr(len(meta_values)):
                st_lds(row_lds, fx.Int32(piece // 4 + u * WARP_SIZE) + lane_id, meta_values[u])
            _wait_lds()
        for d in range_constexpr(len(rows)):
            if routed[d] & is_peer[d]:
                _tdm_store(
                    row_lds,
                    _uniform_i64(_addr(dst_x[d], p, rows[d], slot_bytes)),
                    piece + (meta_bytes if with_meta else 0),
                    cache_policy=SYS_STORE,
                )
            if routed[d] & is_own[d]:
                _tdm_store(
                    row_lds,
                    _uniform_i64(_addr(dst_x[d], p, rows[d], hidden_bytes)),
                    piece,
                    cache_policy=SYS_STORE,
                )
    if fx.const_expr(not attach):
        tdm_ops.tensor_wait(0)
        for u in range_constexpr(len(meta_values)):
            st_lds(row_lds, fx.Int32(u * WARP_SIZE) + lane_id, meta_values[u])
        _wait_lds()
        for d in range_constexpr(len(rows)):
            if routed[d] & is_peer[d]:
                _tdm_store(
                    row_lds,
                    _uniform_i64(_addr(dst_x[d], hidden_bytes, rows[d], slot_bytes)),
                    meta_bytes,
                    cache_policy=SYS_STORE,
                )


@ASTRewriter.transform
def _tdm_send_own_row(
    row_lds,
    x_base,
    t,
    hidden_bytes: int,
    row_buffer_bytes: int,
    dst_x,
    rows,
    routed,
    is_peer,
    is_own,
    meta_values,
    meta_bytes: int,
    slot_bytes: int,
    load_check: bool,
):
    """``_tdm_send_row`` where the SDMA engines carry the rows to the peers: token ``t``'s row is loaded, a
    piece at a time, only when it goes to our own rank, and stored into the output; every peer the token is
    ``routed`` to gets its metadata slot alone, behind the row's place in the heap slot, from the lanes'
    registers with system-scope stores, a word a lane, as the warp copy does."""
    lane_id = fx.thread_idx.x % fx.Int32(WARP_SIZE)
    to_own = routed[0] & is_own[0]
    for d in range_constexpr(1, len(rows)):
        to_own = to_own | (routed[d] & is_own[d])
    if to_own:
        for p in range_constexpr(0, hidden_bytes, row_buffer_bytes):
            piece = min(row_buffer_bytes, hidden_bytes - p)
            # the previous stores are done with the buffer
            tdm_ops.tensor_wait(0)
            _tdm_load_checked(
                row_lds, _uniform_i64(_addr(x_base, p, t, hidden_bytes)), piece, False, load_check
            )
            for d in range_constexpr(len(rows)):
                if routed[d] & is_own[d]:
                    _tdm_store(
                        row_lds,
                        _uniform_i64(_addr(dst_x[d], p, rows[d], hidden_bytes)),
                        piece,
                        cache_policy=SYS_STORE,
                    )
    for d in range_constexpr(len(rows)):
        if routed[d] & is_peer[d]:
            meta = _addr(dst_x[d], hidden_bytes, rows[d], slot_bytes)
            for u in range_constexpr(len(meta_values)):
                # every lane stores: whole lines
                _st_sys(meta, lane_id + fx.Int32(u * WARP_SIZE), meta_values[u])


@ASTRewriter.transform
def _poll_tails(
    lds,
    lds_recv: int,
    num_ranks: int,
    num_channels: int,
    channel,
    local,
    rank,
    epoch,
    rank_prefix_res,
    recv_channel_offset_res,
    sdma: bool = False,
):
    """Thread ``s`` reads how far source ``s``'s stream of this channel has got; the first time, also
    where that stream starts in our receive order. Under ``sdma`` the count only covers the rows that have
    landed too (DISPATCH_LANDED_OFFSET), and the stream is done once they all have."""
    thread_id = fx.thread_idx.x
    if (thread_id < fx.Int32(num_ranks)) & (thread_id != rank):
        idx = thread_id * fx.Int32(num_channels) + channel
        value = _ld_sys(local + fx.Int64(TAILS_OFFSET), idx)
        if (value >> fx.Int32(TAIL_EPOCH_SHIFT)) == epoch:
            if ld_lds(lds, fx.Int32(lds_recv + 3 * num_ranks) + thread_id) < fx.Int32(0):
                offset = _ld_sys(local + fx.Int64(RECV_CHANNEL_OFFSET_OFFSET), idx)
                if fx.const_expr(ROW_FLAGS):
                    offset = offset & fx.Int32(FLAG_VALUE_MASK)
                prev = load_i32(
                    rank_prefix_res,
                    arith.select(thread_id > fx.Int32(0), thread_id - fx.Int32(1), fx.Int32(0))
                    * fx.Int32(num_ranks)
                    + rank,
                )
                prev = arith.select(thread_id > fx.Int32(0), prev, fx.Int32(0))
                st_lds(lds, fx.Int32(lds_recv + 3 * num_ranks) + thread_id, prev + offset)
                buffer_store(offset, recv_channel_offset_res, idx)
            if fx.const_expr(sdma):
                rows = value & fx.Int32(TAIL_ROWS_MASK)
                sent = (value & fx.Int32(TAIL_DONE_BIT)) != fx.Int32(0)
                landed = _ld_sys(local + fx.Int64(DISPATCH_LANDED_OFFSET), thread_id)
                landed = arith.select(
                    (landed >> fx.Int32(TAIL_EPOCH_SHIFT)) == epoch,
                    landed & fx.Int32(TAIL_ROWS_MASK),
                    fx.Int32(0),
                )
                # the landed count runs from the start of the source's stream to us, the channel's rows from
                # its offset in that stream (the first row, less the source's first row in our receive order)
                prev = load_i32(
                    rank_prefix_res,
                    arith.select(thread_id > fx.Int32(0), thread_id - fx.Int32(1), fx.Int32(0))
                    * fx.Int32(num_ranks)
                    + rank,
                )
                prev = arith.select(thread_id > fx.Int32(0), prev, fx.Int32(0))
                have = landed - (ld_lds(lds, fx.Int32(lds_recv + 3 * num_ranks) + thread_id) - prev)
                have = arith.select(have > fx.Int32(0), have, fx.Int32(0))
                st_lds(lds, fx.Int32(lds_recv + num_ranks) + thread_id, arith.select(have < rows, have, rows))
                st_lds(
                    lds,
                    fx.Int32(lds_recv + 2 * num_ranks) + thread_id,
                    arith.select(sent & (have >= rows), fx.Int32(1), fx.Int32(0)),
                )
            else:
                st_lds(lds, fx.Int32(lds_recv + num_ranks) + thread_id, value & fx.Int32(TAIL_ROWS_MASK))
                st_lds(
                    lds,
                    fx.Int32(lds_recv + 2 * num_ranks) + thread_id,
                    arith.select((value & fx.Int32(TAIL_DONE_BIT)) != fx.Int32(0), fx.Int32(1), fx.Int32(0)),
                )


@ASTRewriter.transform
def _meta_to_outputs(
    meta,
    row,
    outputs,
    num_topk: int,
    num_scales: int,
    idx_bytes: int,
    expert_begin,
    num_experts_per_rank: int,
):
    """Received row ``row``'s metadata slot ``meta``, a word a lane, into the outputs: of the global expert
    indices only ours stay, the others read -1 and weigh 0."""
    lane_id = fx.thread_idx.x % fx.Int32(WARP_SIZE)
    idx_words = idx_bytes // 4
    meta_bytes = dispatch_v2_meta_bytes(num_topk, idx_bytes, num_scales)
    idx_w, weight_w, scale_w = _meta_words(num_topk, idx_bytes)
    for u in range_constexpr(_meta_steps(meta_bytes)):
        w = lane_id + fx.Int32(u * WARP_SIZE)
        if w < fx.Int32(scale_w + num_scales):
            value = _ld_sys(meta, w)
            if w == fx.Int32(0):
                _st_sys(outputs["src_idx"], row, value)
            if fx.const_expr(num_topk > 0 and u * WARP_SIZE < scale_w):
                in_idx = (w >= fx.Int32(idx_w)) & (w < fx.Int32(weight_w))
                in_weight = (w >= fx.Int32(weight_w)) & (w < fx.Int32(scale_w))
                if in_idx | in_weight:
                    k = arith.select(
                        in_idx, (w - fx.Int32(idx_w)) // fx.Int32(idx_words), w - fx.Int32(weight_w)
                    )
                    expert = _ld_sys(meta, fx.Int32(idx_w) + k * fx.Int32(idx_words))
                    is_local = (expert >= expert_begin) & (
                        expert < expert_begin + fx.Int32(num_experts_per_rank)
                    )
                    local_expert = arith.select(is_local, expert - expert_begin, fx.Int32(-1))
                    if in_idx:
                        word = local_expert
                        if fx.const_expr(idx_words == 2):
                            # an int64 index: its high word is the sign of the low one
                            high = (w - fx.Int32(idx_w)) % fx.Int32(2) == fx.Int32(1)
                            word = arith.select(
                                high,
                                arith.select(local_expert < fx.Int32(0), fx.Int32(-1), fx.Int32(0)),
                                word,
                            )
                        _st_sys(
                            outputs["topk_idx"],
                            row * fx.Int32(weight_w - idx_w) + w - fx.Int32(idx_w),
                            word,
                        )
                    if in_weight:
                        _st_sys(
                            outputs["topk_weights"],
                            row * fx.Int32(num_topk) + k,
                            arith.select(is_local, value, fx.Int32(0)),
                        )
            if fx.const_expr(num_scales > 0 and (u + 1) * WARP_SIZE > scale_w):
                if w >= fx.Int32(scale_w):
                    _st_sys(outputs["x_scales"], row * fx.Int32(num_scales) + w - fx.Int32(scale_w), value)


@ASTRewriter.transform
def _copy_received(
    lds,
    lds_recv: int,
    num_ranks: int,
    local,
    layout,
    outputs,
    hidden_bytes: int,
    num_topk: int,
    num_scales: int,
    idx_dtype,
    row_lds,
    row_buffer_bytes: int,
    redo_ticks: int,
    redo_max: int,
    redo: bool,
    load_check: bool,
    rank,
    num_experts_per_rank: int,
):
    """The block copies the rows that have arrived and it has not copied yet, with their metadata,
    from the heap into the outputs."""
    thread_id = fx.thread_idx.x
    warp_id = thread_id // fx.Int32(WARP_SIZE)
    idx_bytes = idx_dtype.width // 8
    expert_begin = rank * fx.Int32(num_experts_per_rank)
    cums = []
    pendings = []
    starts = []
    copieds = []
    total = fx.Int32(0)
    for s in range_constexpr(num_ranks):
        copied = ld_lds(lds, fx.Int32(lds_recv + s))
        pending = ld_lds(lds, fx.Int32(lds_recv + num_ranks + s)) - copied
        cums.append(total)
        pendings.append(pending)
        starts.append(ld_lds(lds, fx.Int32(lds_recv + 3 * num_ranks + s)) + copied)
        copieds.append(copied)
        total = total + pending
    j = warp_id
    while j < total:
        row = starts[0] + j
        for s in range_constexpr(1, num_ranks):
            row = arith.select(j >= cums[s], starts[s] + j - cums[s], row)
        if fx.const_expr(row_lds is not None):
            _copy_received_x(
                local,
                layout,
                outputs,
                row,
                hidden_bytes,
                row_lds,
                row_buffer_bytes,
                redo_ticks,
                redo_max,
                redo,
                load_check,
            )
        else:
            _copy_row(
                _addr(outputs["x"], 0, row, hidden_bytes),
                _addr(local, layout["x"], row, layout["stride"]),
                hidden_bytes,
                RECV_COPY_PIECE_BYTES,
                load_cache_modifier=SYS_LOAD,
            )
        _meta_to_outputs(
            _addr(local, layout["meta"], row, layout["stride"]),
            row,
            outputs,
            num_topk,
            num_scales,
            idx_bytes,
            expert_begin,
            num_experts_per_rank,
        )
        if fx.const_expr(ROW_FLAGS):
            if fx.thread_idx.x % fx.Int32(WARP_SIZE) == fx.Int32(0):
                _st_sys(local + fx.Int64(DISPATCH_FLAGS_OFFSET), row, fx.Int32(0))
        j = j + fx.Int32(NUM_WARPS)
    fx.gpu.barrier()
    if thread_id < fx.Int32(num_ranks):
        arrived = pendings[0] + copieds[0]
        for s in range_constexpr(1, num_ranks):
            arrived = arith.select(thread_id == fx.Int32(s), pendings[s] + copieds[s], arrived)
        st_lds(lds, fx.Int32(lds_recv) + thread_id, arrived)
    fx.gpu.barrier()


def v2_sdma_table_words(num_ranks):
    """int64 words of BUFFER_PTRS under SDMA: the heap of each rank, then the address of the process's
    queue pool (``sdma::DeviceQueue[]``, queue ``p`` to the ``p``-th peer)."""
    return num_ranks + 1


@ASTRewriter.transform
def _sdma_dispatch_push(
    queues,
    index,
    num_ranks: int,
    dest,
    rank,
    epoch,
    num_tokens,
    in_rank_res,
    x_base,
    peer,
    first_row,
    x_offset: int,
    row_stride: int,
    hidden_bytes: int,
    chunk_rows: int,
    sent,
):
    """The whole warp, through queue ``index`` of ``queues``: the row of x of every token routed to ``dest``,
    in token order, into rows ``first_row..`` of ``peer``'s dispatch region, the rows the dispatch's slots
    give them. WARP_SIZE tokens at a time, each routed lane writes its row's copy packet; every
    ``chunk_rows`` rows, and after the last, lane 0 adds a fence that raises our landed count on ``peer``
    (a fence makes the engine wait for the copies before it, which costs microseconds, so the rows are not
    counted one at a time), then hands the packets to the engine. A fence of our sent mark of ``dest``
    (``sent``) ends."""
    lane_id = fx.thread_idx.x % fx.Int32(WARP_SIZE)
    copy_bytes = sdma.copy_bytes()
    fence_bytes = sdma.fence_bytes()
    q = sdma.Queue(queues, index)
    at = q.cursor()
    landed = _addr(peer, DISPATCH_LANDED_OFFSET, rank, 4)
    tag = epoch << fx.Int32(TAIL_EPOCH_SHIFT)
    rows = fx.Int32(0)
    fenced = fx.Int32(0)
    batch = fx.Int32(0)
    while batch < num_tokens:
        t = batch + lane_id
        is_valid = t < num_tokens
        safe_t = arith.select(is_valid, t, fx.Int32(0))
        routed = is_valid & (_load_u8(in_rank_res, safe_t * fx.Int32(num_ranks) + dest) != fx.Int32(0))
        mask = _ballot(routed)
        count = _popc(mask)
        below = _lanes_below(mask)
        row = first_row + rows + below
        rows = rows + count
        batch = batch + fx.Int32(WARP_SIZE)
        fence = (rows - fenced >= fx.Int32(chunk_rows)) | (batch >= num_tokens)
        copies = count * fx.Int32(copy_bytes)
        num_bytes = copies + arith.select(fence, fx.Int32(fence_bytes), fx.Int32(0))
        if num_bytes > fx.Int32(0):
            if lane_id == fx.Int32(0):
                sdma.wait_room(q, at + _i64(num_bytes), dest)
            if routed:
                sdma.put_copy(
                    q,
                    at + _i64(below * fx.Int32(copy_bytes)),
                    _addr(x_base, 0, t, hidden_bytes),
                    _addr(peer, x_offset, row, row_stride),
                    fx.Int32(hidden_bytes),
                )
            if lane_id == fx.Int32(0):
                if fence:
                    sdma.put_fence(q, at + _i64(copies), landed, tag | rows)
                sdma.submit(q, at + _i64(num_bytes))
        at = at + _i64(num_bytes)
        fenced = arith.select(fence, rows, fenced)
    if lane_id == fx.Int32(0):
        if num_tokens == fx.Int32(0):
            # no batch raised the landed count: one left from MAX_EPOCH calls ago would read as this call's
            sdma.wait_room(q, at + fx.Int64(fence_bytes), dest)
            at = sdma.put_fence(q, at, landed, tag)
        sdma.finish(q, at, _addr(sent, 0, fx.Int32(num_ranks) + dest, 4), epoch, dest)


@ASTRewriter.transform
def _wait_tagged(addr, idx, epoch, rank, channel):
    """Spin until the word at ``addr[idx]`` carries ``epoch``; its value below the epoch."""
    spin_start = read_clock()
    value = _readfirstlane_i32(_ld_sys(addr, idx))
    while (value >> fx.Int32(TAIL_EPOCH_SHIFT)) != epoch:
        if timed_out(spin_start):
            watchdog_report(
                "[DeepEP FlyDSL V2 dispatch] channel offset timeout: rank={} channel={} value={} epoch={}\n",
                rank,
                channel,
                value,
                epoch,
            )
            spin_start = read_clock()
        value = _readfirstlane_i32(_ld_sys(addr, idx))
    return value & fx.Int32(FLAG_VALUE_MASK)


@ASTRewriter.transform
def _claim_row(lds, counter_idx, slot_idx):
    """The next row index from the LDS counter ``counter_idx``, claimed by the warp's lane 0."""
    lane_id = fx.thread_idx.x % fx.Int32(WARP_SIZE)
    if lane_id == fx.Int32(0):
        st_lds(lds, slot_idx, atomic_add(lds, counter_idx, fx.Int32(1), scope="workgroup", space=3))
    return _readfirstlane_i32(ld_lds(lds, slot_idx))


def _landed_rows(landed, source, epoch):
    """How many of ``source``'s rows of this dispatch have landed (DISPATCH_LANDED_OFFSET); 0 before its
    first fence of this epoch."""
    value = _readfirstlane_i32(_ld_sys(landed, source))
    return arith.select(
        (value >> fx.Int32(TAIL_EPOCH_SHIFT)) == epoch, value & fx.Int32(TAIL_ROWS_MASK), fx.Int32(0)
    )


@ASTRewriter.transform
def _drain_received(
    first_source,
    lds,
    lds_claim: int,
    lds_grab: int,
    num_ranks: int,
    num_channels: int,
    local,
    layout,
    outputs,
    rank_prefix_res,
    recv_channel_offset_res,
    rank,
    epoch,
    channel,
    hidden_bytes: int,
    num_topk: int,
    num_scales: int,
    idx_bytes: int,
    num_experts_per_rank: int,
    landed=None,
):
    """The rows the other ranks send through this channel, copied from the heap into the outputs as
    their flags come up (ROW_FLAGS). Every warp of the block calls it once it is done sending and claims
    rows one at a time from per-source counters in LDS, starting with the ``first_source``-th other rank.
    A source's rows run from this channel's start offset to the next channel's (to its last row for the
    last channel), which the senders publish before any row. With ``landed`` (the SDMA dispatch), a row
    has to be covered by its source's landed count as well: the flag only says its metadata slot is in."""
    thread_id = fx.thread_idx.x
    lane_id = thread_id % fx.Int32(WARP_SIZE)
    warp_id = thread_id // fx.Int32(WARP_SIZE)
    offsets = local + fx.Int64(RECV_CHANNEL_OFFSET_OFFSET)
    flags = local + fx.Int64(DISPATCH_FLAGS_OFFSET)
    expert_begin = rank * fx.Int32(num_experts_per_rank)
    slot_idx = fx.Int32(lds_grab) + warp_id
    j = fx.Int32(0)
    while j < fx.Int32(num_ranks - 1):
        k = (first_source + j) % fx.Int32(num_ranks - 1)
        s = k + arith.select(k >= rank, fx.Int32(1), fx.Int32(0))
        idx = s * fx.Int32(num_channels) + channel
        # the load runs for s == 0 too: keep its index in range
        prev_row = arith.select(s > fx.Int32(0), s - fx.Int32(1), fx.Int32(0))
        src_begin = arith.select(
            s > fx.Int32(0),
            _uniform_load_i32(rank_prefix_res, prev_row * fx.Int32(num_ranks) + rank),
            fx.Int32(0),
        )
        src_end = _uniform_load_i32(rank_prefix_res, s * fx.Int32(num_ranks) + rank)
        offset = _wait_tagged(offsets, idx, epoch, rank, channel)
        start = src_begin + offset
        has_next = channel + fx.Int32(1) < fx.Int32(num_channels)
        next_offset = _wait_tagged(
            offsets, arith.select(has_next, idx + fx.Int32(1), idx), epoch, rank, channel
        )
        end = arith.select(has_next, src_begin + next_offset, src_end)
        if lane_id == fx.Int32(0):
            buffer_store(offset, recv_channel_offset_res, idx)
        row = start + _claim_row(lds, fx.Int32(lds_claim) + s, slot_idx)
        spin_start = read_clock()
        if fx.const_expr(landed is not None):
            have = fx.Int32(0)
            while row < end:
                if row - src_begin >= have:
                    have = _landed_rows(landed, s, epoch)
                meta = _addr(local, layout["meta"], row, layout["stride"])
                flag = _readfirstlane_i32(_ld_sys(flags, row))
                if (row - src_begin < have) & (flag == epoch):
                    _copy_row(
                        _addr(outputs["x"], 0, row, hidden_bytes),
                        _addr(local, layout["x"], row, layout["stride"]),
                        hidden_bytes,
                        RECV_COPY_PIECE_BYTES,
                        load_cache_modifier=SYS_LOAD,
                    )
                    _meta_to_outputs(
                        meta,
                        row,
                        outputs,
                        num_topk,
                        num_scales,
                        idx_bytes,
                        expert_begin,
                        num_experts_per_rank,
                    )
                    if lane_id == fx.Int32(0):
                        _st_sys(flags, row, fx.Int32(0))
                    row = start + _claim_row(lds, fx.Int32(lds_claim) + s, slot_idx)
                    spin_start = read_clock()
                else:
                    if timed_out(spin_start):
                        watchdog_report(
                            "[DeepEP FlyDSL V2 SDMA dispatch] row timeout: rank={} channel={} row={} "
                            "source={} landed={} flag={}\n",
                            rank,
                            channel,
                            row,
                            s,
                            have,
                            flag,
                        )
                        spin_start = read_clock()
        else:
            while row < end:
                meta = _addr(local, layout["meta"], row, layout["stride"])
                flag = _readfirstlane_i32(_ld_sys(flags, row))
                if flag == epoch:
                    _copy_row(
                        _addr(outputs["x"], 0, row, hidden_bytes),
                        _addr(local, layout["x"], row, layout["stride"]),
                        hidden_bytes,
                        RECV_COPY_PIECE_BYTES,
                        load_cache_modifier=SYS_LOAD,
                    )
                    _meta_to_outputs(
                        meta,
                        row,
                        outputs,
                        num_topk,
                        num_scales,
                        idx_bytes,
                        expert_begin,
                        num_experts_per_rank,
                    )
                    if lane_id == fx.Int32(0):
                        _st_sys(flags, row, fx.Int32(0))
                    row = start + _claim_row(lds, fx.Int32(lds_claim) + s, slot_idx)
                    spin_start = read_clock()
                else:
                    if timed_out(spin_start):
                        watchdog_report(
                            "[DeepEP FlyDSL V2 dispatch] row timeout: rank={} channel={} row={} flag={} epoch={}\n",
                            rank,
                            channel,
                            row,
                            flag,
                            epoch,
                        )
                        spin_start = read_clock()
        j = j + fx.Int32(1)


def _make_dispatch_v2(
    num_ranks,
    num_channels,
    hidden_bytes,
    num_topk,
    num_experts,
    num_scales,
    topk_idx_bytes,
    num_nvl_bytes,
    sdma_chunk_rows=0,
):
    assert num_ranks <= WARP_SIZE and num_topk <= WARP_SIZE and num_channels <= MAX_CHANNELS
    assert WARP_SIZE % NUM_WARPS == 0
    # SDMA (sdma_chunk_rows > 0): BUFFER_PTRS is the table of v2_sdma_table_words; warp p of block 0 drives
    # the queue to the p-th peer before the block starts its channel, and the blocks store only our own
    # rows and send every row's metadata (without TDM, its metadata slot and flag)
    use_sdma = sdma_chunk_rows > 0
    assert not use_sdma or (1 < num_ranks <= SDMA_MAX_RANKS and hidden_bytes <= sdma.MAX_COPY_BYTES)
    num_experts_per_rank = num_experts // num_ranks if num_topk > 0 else 0
    layout, _ = dispatch_v2_layout(num_nvl_bytes, hidden_bytes, num_topk, topk_idx_bytes, num_scales)
    meta_bytes = dispatch_v2_meta_bytes(num_topk, topk_idx_bytes, num_scales)
    idx_w, weight_w, scale_w = _meta_words(num_topk, topk_idx_bytes)
    idx_words = topk_idx_bytes // 4
    tile = NUM_THREADS
    # LDS: [num_ranks] running stream indices, [num_ranks] the channel's first stream indices,
    # [NUM_WARPS][num_ranks] warp bases, [tile][num_ranks] slots, and per source rank its received
    # stream of this channel: [num_ranks] rows copied, rows arrived, done, first row (-1: unknown)
    lds_running = 0
    lds_chan_start = num_ranks
    lds_warp = 2 * num_ranks
    lds_slot = lds_warp + NUM_WARPS * num_ranks
    lds_recv = lds_slot + tile * num_ranks
    lds_words = lds_recv + 4 * num_ranks
    # ROW_FLAGS: [num_ranks] rows claimed so far of each source's stream, [NUM_WARPS] a warp's claim
    drain = ROW_FLAGS and num_ranks > 1
    lds_claim = lds_words
    lds_grab = lds_claim + num_ranks
    if drain:
        lds_words = lds_grab + NUM_WARPS
    # with TDM, a row buffer per warp, room for the row and its metadata slot; a row that does not fit moves
    # through it in pieces
    lds_rows = _align(lds_words * 4, 128)
    row_buffer_bytes = min(
        _align(hidden_bytes + meta_bytes, 128), (MAX_LDS_BYTES - lds_rows) // NUM_WARPS // 128 * 128
    )
    if USE_TDM:
        lds_words = (lds_rows + NUM_WARPS * row_buffer_bytes) // 4
    # Read here and pass down, rather than reading in a helper, so these values are part of the kernel.
    # The environment is process-wide and cached (common.envs); changing it needs a new process.
    tdm_guard = envs.PRIMUS_TURBO_DEEPEP_V2_TDM_GUARD
    redo = tdm_guard in ("redo", "all")
    load_check = tdm_guard == "all"
    redo_ticks = TDM_REDO_TICKS
    redo_max = TDM_REDO_MAX
    grid_threads = num_channels * NUM_THREADS
    idx_dtype = fx.T.i64 if topk_idx_bytes == 8 else fx.T.i32

    @flyc.kernel(name="deep_ep_dispatch_v2_kernel", known_block_size=[NUM_THREADS, 1, 1])
    def dispatch_v2_kernel(
        RECV_X: fx.Tensor,
        RECV_X_SCALES: fx.Tensor,
        RECV_SRC_IDX: fx.Tensor,
        RECV_TOPK_IDX: fx.Tensor,
        RECV_TOPK_WEIGHTS: fx.Tensor,
        RECV_CHANNEL_OFFSET: fx.Tensor,
        SEND_HEAD: fx.Tensor,
        X: fx.Tensor,
        X_SCALES: fx.Tensor,
        TOPK_IDX: fx.Tensor,
        TOPK_WEIGHTS: fx.Tensor,
        IS_TOKEN_IN_RANK: fx.Tensor,
        CHANNEL_PREFIX_MATRIX: fx.Tensor,
        RANK_PREFIX_MATRIX: fx.Tensor,
        BUFFER_PTRS: fx.Tensor,
        num_tokens: fx.Int32,
        num_worst_tokens: fx.Int32,
        scale_token_stride: fx.Int32,
        scale_hidden_stride: fx.Int32,
        rank: fx.Int32,
        epoch: fx.Int32,
    ):
        thread_id = fx.thread_idx.x
        channel = fx.block_idx.x
        lane_id = thread_id % fx.Int32(WARP_SIZE)
        warp_id = thread_id // fx.Int32(WARP_SIZE)
        lds = lds_base()
        buffer_ptrs_res = create_buffer_resource(BUFFER_PTRS, max_size=True)
        local = _load_ptr(buffer_ptrs_res, rank)
        in_rank_res = create_buffer_resource(IS_TOKEN_IN_RANK, max_size=True)
        send_head_res = create_buffer_resource(SEND_HEAD, max_size=True)
        rank_prefix_res = create_buffer_resource(RANK_PREFIX_MATRIX, max_size=True)
        recv_channel_offset_res = create_buffer_resource(RECV_CHANNEL_OFFSET, max_size=True)
        x_base = tensor_addr(X)
        token_start, token_end = _channel_task_range(num_tokens, num_channels, channel)

        sdma_issuer = None
        sdma_dest = None
        if fx.const_expr(use_sdma):
            sdma_issuer = (channel == fx.Int32(0)) & (warp_id < fx.Int32(num_ranks - 1))
            sdma_dest = warp_id + arith.select(warp_id >= rank, fx.Int32(1), fx.Int32(0))
            if sdma_issuer:
                # where our rank's tokens start in the destination's receive order
                first_row = _uniform_load_i32(
                    rank_prefix_res,
                    arith.select(rank > fx.Int32(0), (rank - fx.Int32(1)) * fx.Int32(num_ranks), fx.Int32(0))
                    + sdma_dest,
                )
                _sdma_dispatch_push(
                    _load_ptr(buffer_ptrs_res, fx.Int32(num_ranks)),
                    warp_id,
                    num_ranks,
                    sdma_dest,
                    rank,
                    epoch,
                    num_tokens,
                    in_rank_res,
                    x_base,
                    _load_ptr(buffer_ptrs_res, sdma_dest),
                    arith.select(rank > fx.Int32(0), first_row, fx.Int32(0)),
                    layout["x"],
                    layout["stride"],
                    hidden_bytes,
                    sdma_chunk_rows,
                    local + fx.Int64(SDMA_SENT_OFFSET),
                )

        # the channel's first index in our stream to each rank, published to that rank before any
        # of its rows; and nothing received yet (our own rows go to the outputs directly)
        if thread_id < fx.Int32(num_ranks):
            prefix_res = create_buffer_resource(CHANNEL_PREFIX_MATRIX, max_size=True)
            prev_channel = arith.select(channel > fx.Int32(0), channel - fx.Int32(1), fx.Int32(0))
            start = load_i32(prefix_res, thread_id * fx.Int32(num_channels) + prev_channel)
            start = arith.select(channel > fx.Int32(0), start, fx.Int32(0))
            st_lds(lds, fx.Int32(lds_running) + thread_id, start)
            st_lds(lds, fx.Int32(lds_chan_start) + thread_id, start)
            idx = rank * fx.Int32(num_channels) + channel
            if thread_id == rank:
                buffer_store(start, recv_channel_offset_res, idx)
            else:
                _st_sys(
                    _load_lane_ptr(buffer_ptrs_res, thread_id) + fx.Int64(RECV_CHANNEL_OFFSET_OFFSET),
                    idx,
                    ((epoch << fx.Int32(TAIL_EPOCH_SHIFT)) | start) if ROW_FLAGS else start,
                )
            st_lds(lds, fx.Int32(lds_recv) + thread_id, fx.Int32(0))
            if fx.const_expr(drain):
                st_lds(lds, fx.Int32(lds_claim) + thread_id, fx.Int32(0))
            st_lds(lds, fx.Int32(lds_recv + num_ranks) + thread_id, fx.Int32(0))
            st_lds(
                lds,
                fx.Int32(lds_recv + 2 * num_ranks) + thread_id,
                arith.select(thread_id == rank, fx.Int32(1), fx.Int32(0)),
            )
            st_lds(lds, fx.Int32(lds_recv + 3 * num_ranks) + thread_id, fx.Int32(-1))
        fx.gpu.barrier()

        # per destination: where our rank's tokens start in its receive order, and where its rows go --
        # its heap, or for our own rank the output tensors themselves
        rank_offsets = []
        dst_x = []
        dst_flags = []
        is_peer = []
        is_own = []
        outputs = {
            "x": tensor_addr(RECV_X),
            "src_idx": tensor_addr(RECV_SRC_IDX),
            "topk_idx": tensor_addr(RECV_TOPK_IDX),
            "topk_weights": tensor_addr(RECV_TOPK_WEIGHTS),
            "x_scales": tensor_addr(RECV_X_SCALES),
        }
        for d in range_constexpr(num_ranks):
            peer = _load_ptr(buffer_ptrs_res, fx.Int32(d))
            dst_x.append(arith.select(rank == fx.Int32(d), outputs["x"], peer + fx.Int64(layout["x"])))
            dst_flags.append(peer + fx.Int64(DISPATCH_FLAGS_OFFSET))
            is_peer.append(rank != fx.Int32(d))
            is_own.append(rank == fx.Int32(d))
            offset = _uniform_load_i32(
                rank_prefix_res,
                arith.select(rank > fx.Int32(0), (rank - fx.Int32(1)) * fx.Int32(num_ranks), fx.Int32(0))
                + fx.Int32(d),
            )
            rank_offsets.append(arith.select(rank > fx.Int32(0), offset, fx.Int32(0)))
        row_lds = None
        if fx.const_expr(USE_TDM):
            row_lds = (
                fx.arith.ArithValue(lds, signed=True)
                + fx.Int32(lds_rows)
                + _readfirstlane_i32(warp_id) * fx.Int32(row_buffer_bytes)
            )
        tail_base = (epoch << fx.Int32(TAIL_EPOCH_SHIFT)) - ld_lds(lds, fx.Int32(lds_chan_start) + thread_id)

        meta_topk_idx_res = create_buffer_resource(TOPK_IDX, max_size=True)
        meta_topk_weights_res = create_buffer_resource(TOPK_WEIGHTS, max_size=True)
        meta_x_scales_res = create_buffer_resource(X_SCALES, max_size=True)
        tile_start = token_start
        while tile_start < token_end:
            # ---- the stream index of each token of the tile, per destination ----
            token = tile_start + thread_id
            is_valid = token < token_end
            safe_token = arith.select(is_valid, token, fx.Int32(0))
            flags = []
            belows = []
            for d in range_constexpr(num_ranks):
                flag = is_valid & (
                    _load_u8(in_rank_res, safe_token * fx.Int32(num_ranks) + fx.Int32(d)) != fx.Int32(0)
                )
                mask = _ballot(flag)
                if lane_id == fx.Int32(0):
                    st_lds(lds, fx.Int32(lds_warp + d) + warp_id * fx.Int32(num_ranks), _popc(mask))
                flags.append(flag)
                belows.append(_lanes_below(mask))
            fx.gpu.barrier()
            if thread_id < fx.Int32(num_ranks):
                base = ld_lds(lds, fx.Int32(lds_running) + thread_id)
                for w in range_constexpr(NUM_WARPS):
                    count = ld_lds(lds, fx.Int32(lds_warp + w * num_ranks) + thread_id)
                    st_lds(lds, fx.Int32(lds_warp + w * num_ranks) + thread_id, base)
                    base = base + count
                st_lds(lds, fx.Int32(lds_running) + thread_id, base)
            fx.gpu.barrier()
            for d in range_constexpr(num_ranks):
                warp_base = ld_lds(lds, fx.Int32(lds_warp + d) + warp_id * fx.Int32(num_ranks))
                slot = arith.select(flags[d], warp_base + belows[d], fx.Int32(-1))
                st_lds(lds, fx.Int32(lds_slot + d) + thread_id * fx.Int32(num_ranks), slot)
                if is_valid:
                    buffer_store(slot, send_head_res, token * fx.Int32(num_ranks) + fx.Int32(d))
            fx.gpu.barrier()

            # ---- one warp per token: its row loaded once and stored to every rank it goes to ----
            num_tile_tokens = arith.select(
                token_end - tile_start < fx.Int32(tile), token_end - tile_start, fx.Int32(tile)
            )
            i = warp_id
            while i < num_tile_tokens:
                t = tile_start + i
                rows = []
                routed = []
                for d in range_constexpr(num_ranks):
                    slot = _readfirstlane_i32(ld_lds(lds, fx.Int32(lds_slot + d) + i * fx.Int32(num_ranks)))
                    is_routed = slot >= fx.Int32(0)
                    rows.append(rank_offsets[d] + arith.select(is_routed, slot, fx.Int32(0)))
                    routed.append(is_routed)
                # the token's metadata slot as every peer gets it, a word a lane (_meta_words): its global
                # expert indices and every weight, of which each receiver keeps its own experts'
                meta_values = []
                for u in range_constexpr(_meta_steps(meta_bytes)):
                    w = lane_id + fx.Int32(u * WARP_SIZE)
                    value = arith.select(w == fx.Int32(0), t, fx.Int32(0))
                    if fx.const_expr(num_topk > 0 and u * WARP_SIZE < scale_w):
                        in_idx = (w >= fx.Int32(idx_w)) & (w < fx.Int32(weight_w))
                        in_weight = (w >= fx.Int32(weight_w)) & (w < fx.Int32(scale_w))
                        k = arith.select(
                            in_idx,
                            (w - fx.Int32(idx_w)) // fx.Int32(idx_words),
                            arith.select(in_weight, w - fx.Int32(weight_w), fx.Int32(0)),
                        )
                        elem = t * fx.Int32(num_topk) + k
                        expert = load_index(meta_topk_idx_res, elem, TOPK_IDX.element_type)
                        weight = buffer_load(meta_topk_weights_res, elem, vec_width=1, dtype=fx.T.f32)
                        idx_word = expert
                        if fx.const_expr(idx_words == 2):
                            # an int64 index: its high word is the sign of the low one
                            high = (w - fx.Int32(idx_w)) % fx.Int32(2) == fx.Int32(1)
                            idx_word = arith.select(
                                high, arith.select(expert < fx.Int32(0), fx.Int32(-1), fx.Int32(0)), expert
                            )
                        value = arith.select(in_idx, idx_word, value)
                        value = arith.select(
                            in_weight, fx.arith.ArithValue(weight).bitcast(fx.Int32.ir_type), value
                        )
                    if fx.const_expr(num_scales > 0 and (u + 1) * WARP_SIZE > scale_w):
                        in_scale = (w >= fx.Int32(scale_w)) & (w < fx.Int32(scale_w + num_scales))
                        scale_idx = arith.select(in_scale, w - fx.Int32(scale_w), fx.Int32(0))
                        scale = load_i32(
                            meta_x_scales_res, t * scale_token_stride + scale_idx * scale_hidden_stride
                        )
                        value = arith.select(in_scale, scale, value)
                    meta_values.append(value)

                if fx.const_expr(USE_TDM):
                    _send_x_row(
                        row_lds,
                        x_base,
                        t,
                        hidden_bytes,
                        row_buffer_bytes,
                        dst_x,
                        rows,
                        routed,
                        is_peer,
                        is_own,
                        meta_values,
                        meta_bytes,
                        layout["stride"],
                        redo_ticks,
                        redo_max,
                        redo,
                        load_check,
                        not use_sdma,
                    )
                else:
                    # the rows of x the CUs store: under SDMA the engines carry them to the peers, and the
                    # CUs store only our own rows
                    x_routed = routed
                    if fx.const_expr(use_sdma):
                        x_routed = [routed[d] & is_own[d] for d in range(num_ranks)]
                    dst_resources = [
                        create_buffer_resource_from_addr(
                            _uniform_i64(
                                arith.select(
                                    is_own[d],
                                    _addr(dst_x[d], 0, rows[d], hidden_bytes),
                                    _addr(dst_x[d], 0, rows[d], layout["stride"]),
                                )
                            ),
                            num_records_bytes=arith.select(x_routed[d], fx.Int32(hidden_bytes), fx.Int32(0)),
                        )
                        for d in range(num_ranks)
                    ]
                    src_res = create_buffer_resource_from_addr(
                        _uniform_i64(_addr(x_base, 0, t, hidden_bytes)), num_records_bytes=hidden_bytes
                    )
                    if fx.const_expr(use_sdma):
                        to_own = x_routed[0]
                        for d in range_constexpr(1, num_ranks):
                            to_own = to_own | x_routed[d]
                        if to_own:
                            _fanout_row(dst_resources, src_res, hidden_bytes)
                    else:
                        _fanout_row(dst_resources, src_res, hidden_bytes)
                    for d in range_constexpr(num_ranks):
                        if routed[d] & is_peer[d]:
                            meta = _addr(dst_x[d], hidden_bytes, rows[d], layout["stride"])
                            for u in range_constexpr(len(meta_values)):
                                # every lane stores: whole lines; on wave64 the last pass stops at the slot
                                if fx.const_expr((u + 1) * WARP_SIZE * 4 > meta_bytes):
                                    if lane_id < fx.Int32(meta_bytes // 4 - u * WARP_SIZE):
                                        _st_sys(meta, lane_id + fx.Int32(u * WARP_SIZE), meta_values[u])
                                else:
                                    _st_sys(meta, lane_id + fx.Int32(u * WARP_SIZE), meta_values[u])

                for d in range_constexpr(num_ranks):
                    # our own rows: their metadata straight into the outputs
                    if routed[d] & is_own[d]:
                        if lane_id == fx.Int32(0):
                            _st_sys(outputs["src_idx"], rows[d], t)
                        if fx.const_expr(num_topk > 0):
                            if lane_id < fx.Int32(num_topk):
                                topk_idx_res = create_buffer_resource(TOPK_IDX, max_size=True)
                                topk_weights_res = create_buffer_resource(TOPK_WEIGHTS, max_size=True)
                                elem = t * fx.Int32(num_topk) + lane_id
                                dst_elem = rows[d] * fx.Int32(num_topk) + lane_id
                                expert = load_index(topk_idx_res, elem, TOPK_IDX.element_type)
                                expert_begin = fx.Int32(d * num_experts_per_rank)
                                is_local = (expert >= expert_begin) & (
                                    expert < expert_begin + fx.Int32(num_experts_per_rank)
                                )
                                local_expert = arith.select(is_local, expert - expert_begin, fx.Int32(-1))
                                weight = buffer_load(topk_weights_res, elem, vec_width=1, dtype=fx.T.f32)
                                if fx.const_expr(topk_idx_bytes == 8):
                                    _st_sys(outputs["topk_idx"], dst_elem, _i64(local_expert))
                                else:
                                    _st_sys(outputs["topk_idx"], dst_elem, local_expert)
                                _st_sys(
                                    outputs["topk_weights"],
                                    dst_elem,
                                    arith.select(is_local, weight, fx.Float32(0.0)),
                                )
                        if fx.const_expr(num_scales > 0):
                            x_scales_res = create_buffer_resource(X_SCALES, max_size=True)
                            for u in range_constexpr((num_scales + WARP_SIZE - 1) // WARP_SIZE):
                                scale_idx = lane_id + fx.Int32(u * WARP_SIZE)
                                if scale_idx < fx.Int32(num_scales):
                                    value = load_i32(
                                        x_scales_res,
                                        t * scale_token_stride + scale_idx * scale_hidden_stride,
                                    )
                                    _st_sys(
                                        outputs["x_scales"],
                                        rows[d] * fx.Int32(num_scales) + scale_idx,
                                        value,
                                    )
                if fx.const_expr(ROW_FLAGS):
                    # a peer's row and its metadata slot have landed before its flag goes up
                    wait_mem_all()
                    for d in range_constexpr(num_ranks):
                        if routed[d] & is_peer[d]:
                            if lane_id == fx.Int32(0):
                                _st_sys(dst_flags[d], rows[d], epoch)
                i = i + fx.Int32(NUM_WARPS)
            tile_start = tile_start + fx.Int32(tile)

        # one tile a channel: copy what the other ranks send here as it lands, every warp once done sending
        one_tile = (token_end - token_start) <= fx.Int32(tile)
        if fx.const_expr(use_sdma and drain):
            # the rows land a chunk at a time, whatever the channel's tiles: no tails to wait for
            _drain_received(
                warp_id % fx.Int32(num_ranks - 1),
                lds,
                lds_claim,
                lds_grab,
                num_ranks,
                num_channels,
                local,
                layout,
                outputs,
                rank_prefix_res,
                recv_channel_offset_res,
                rank,
                epoch,
                channel,
                hidden_bytes,
                num_topk,
                num_scales,
                topk_idx_bytes,
                num_experts_per_rank,
                local + fx.Int64(DISPATCH_LANDED_OFFSET),
            )
        elif fx.const_expr(drain):
            if one_tile:
                _drain_received(
                    warp_id % fx.Int32(num_ranks - 1),
                    lds,
                    lds_claim,
                    lds_grab,
                    num_ranks,
                    num_channels,
                    local,
                    layout,
                    outputs,
                    rank_prefix_res,
                    recv_channel_offset_res,
                    rank,
                    epoch,
                    channel,
                    hidden_bytes,
                    num_topk,
                    num_scales,
                    topk_idx_bytes,
                    num_experts_per_rank,
                )
        # every warp's rows are visible: our streams are done
        if fx.const_expr(USE_TDM):
            tdm_ops.tensor_wait(0)
        wait_mem_all()
        fx.gpu.barrier()
        if (thread_id < fx.Int32(num_ranks)) & (thread_id != rank):
            _st_sys(
                _load_lane_ptr(buffer_ptrs_res, thread_id) + fx.Int64(TAILS_OFFSET),
                rank * fx.Int32(num_channels) + channel,
                tail_base + fx.Int32(TAIL_DONE_BIT) + ld_lds(lds, fx.Int32(lds_running) + thread_id),
            )

        # ---- the rest of what this channel receives ----
        spin_start = read_clock()
        # one plain assignment: FlyDSL carries a variable through the loop only if it is assigned before it
        remaining = (
            fx.Int32(0)
            if use_sdma and drain
            else (arith.select(one_tile, fx.Int32(0), fx.Int32(1)) if drain else fx.Int32(1))
        )
        while remaining > fx.Int32(0):
            _poll_tails(
                lds,
                lds_recv,
                num_ranks,
                num_channels,
                channel,
                local,
                rank,
                epoch,
                rank_prefix_res,
                recv_channel_offset_res,
                use_sdma,
            )
            fx.gpu.barrier()
            _copy_received(
                lds,
                lds_recv,
                num_ranks,
                local,
                layout,
                outputs,
                hidden_bytes,
                num_topk,
                num_scales,
                idx_dtype,
                row_lds,
                row_buffer_bytes,
                redo_ticks,
                redo_max,
                redo,
                load_check,
                rank,
                num_experts_per_rank,
            )
            remaining = fx.Int32(0)
            for s in range_constexpr(num_ranks):
                remaining = (
                    remaining
                    + fx.Int32(1)
                    - ld_lds(lds, fx.Int32(lds_recv + 2 * num_ranks + s))
                    + ld_lds(lds, fx.Int32(lds_recv + num_ranks + s))
                    - ld_lds(lds, fx.Int32(lds_recv + s))
                )
            if (thread_id == fx.Int32(0)) & timed_out(spin_start):
                watchdog_report(
                    "[DeepEP FlyDSL V2 dispatch] receive timeout: rank={} channel={} remaining={}\n",
                    rank,
                    channel,
                    remaining,
                )
                spin_start = read_clock()
            # everyone has read the counts before the next poll rewrites them
            fx.gpu.barrier()
        if fx.const_expr(USE_TDM):
            tdm_ops.tensor_wait(0)

        # with a worst-case allocation, the rows past the received ones read as unrouted
        if fx.const_expr(num_topk > 0):
            if num_worst_tokens > fx.Int32(0):
                recv_topk_idx_res = create_buffer_resource(RECV_TOPK_IDX, max_size=True)
                num_recv_tokens = _uniform_load_i32(
                    rank_prefix_res, fx.Int32((num_ranks - 1) * num_ranks) + rank
                )
                i = num_recv_tokens * fx.Int32(num_topk) + channel * fx.Int32(NUM_THREADS) + thread_id
                while i < num_worst_tokens * fx.Int32(num_topk):
                    if fx.const_expr(topk_idx_bytes == 8):
                        buffer_store(fx.Int64(-1), recv_topk_idx_res, i)
                    else:
                        buffer_store(fx.Int32(-1), recv_topk_idx_res, i)
                    i = i + fx.Int32(grid_threads)

        if fx.const_expr(use_sdma):
            # x may be reused once the kernel ends: wait for the engine to have read it
            if sdma_issuer & (lane_id == fx.Int32(0)):
                sdma.wait_value(
                    local + fx.Int64(SDMA_SENT_OFFSET),
                    fx.Int32(num_ranks) + sdma_dest,
                    epoch,
                    rank,
                    sdma_dest,
                )

    return dispatch_v2_kernel, lds_words


@flyc.jit
def launch_dispatch_v2(
    recv_x,
    recv_x_scales,
    recv_src_idx,
    recv_topk_idx,
    recv_topk_weights,
    recv_channel_offset,
    send_head,
    x,
    x_scales,
    topk_idx,
    topk_weights,
    is_token_in_rank,
    channel_prefix_matrix,
    rank_prefix_matrix,
    buffer_ptrs,
    num_tokens: fx.Int32,
    num_worst_tokens: fx.Int32,
    scale_token_stride: fx.Int32,
    scale_hidden_stride: fx.Int32,
    rank: fx.Int32,
    epoch: fx.Int32,
    num_ranks: fx.Constexpr[int],
    num_channels: fx.Constexpr[int],
    hidden_bytes: fx.Constexpr[int],
    num_topk: fx.Constexpr[int],
    num_experts: fx.Constexpr[int],
    num_scales: fx.Constexpr[int],
    topk_idx_bytes: fx.Constexpr[int],
    num_nvl_bytes: fx.Constexpr[int],
    sdma_chunk_rows: fx.Constexpr[int],
    stream: fx.Stream,
):
    kernel, lds_words = _make_dispatch_v2(
        num_ranks,
        num_channels,
        hidden_bytes,
        num_topk,
        num_experts,
        num_scales,
        topk_idx_bytes,
        num_nvl_bytes,
        sdma_chunk_rows,
    )
    kernel(
        recv_x,
        recv_x_scales,
        recv_src_idx,
        recv_topk_idx,
        recv_topk_weights,
        recv_channel_offset,
        send_head,
        x,
        x_scales,
        topk_idx,
        topk_weights,
        is_token_in_rank,
        channel_prefix_matrix,
        rank_prefix_matrix,
        buffer_ptrs,
        num_tokens,
        num_worst_tokens,
        scale_token_stride,
        scale_hidden_stride,
        rank,
        epoch,
    ).launch(grid=(num_channels, 1, 1), block=(NUM_THREADS, 1, 1), stream=stream, smem=lds_words * 4)


# ── barrier ──────────────────────────────────────────────────────────────────


def _make_barrier(num_ranks):
    @flyc.kernel(name="deep_ep_barrier_kernel", known_block_size=[NOTIFY_THREADS, 1, 1])
    def barrier_kernel(BARRIER_PTRS: fx.Tensor, rank: fx.Int32):
        barrier_ptrs_res = create_buffer_resource(BARRIER_PTRS, max_size=True)
        barrier_block(barrier_ptrs_res, rank, num_ranks, False, "v2/barrier")

    return barrier_kernel


@flyc.jit
def launch_barrier(barrier_ptrs, rank: fx.Int32, num_ranks: fx.Constexpr[int], stream: fx.Stream):
    _make_barrier(num_ranks)(barrier_ptrs, rank).launch(
        grid=(1, 1, 1), block=(NOTIFY_THREADS, 1, 1), stream=stream
    )


# ── combine ──────────────────────────────────────────────────────────────────


def _wait_lds():
    """Wait for this wave's LDS accesses, e.g. before a TDM store reads what it wrote."""
    llvm.inline_asm(
        res=None, operands_=[], asm_string="s_wait_dscnt 0x0", constraints="~{memory}", has_side_effects=True
    )


@ASTRewriter.transform
def _tdm_push_row(
    row,
    slot,
    row_lds,
    x_base,
    hidden_bytes: int,
    num_topk: int,
    topk_weights_res,
    peer,
    x_offset: int,
    slot_bytes: int,
    push_bytes: int,
    load_check: bool,
):
    """Combine: row ``row`` of x with its top-k weights, through the warp's LDS row buffer, into slot
    ``slot`` of the peer's heap."""
    lane_id = fx.thread_idx.x % fx.Int32(WARP_SIZE)
    weight = fx.Float32(0.0)
    if fx.const_expr(num_topk > 0):
        weight = buffer_load(
            topk_weights_res,
            row * fx.Int32(num_topk) + arith.select(lane_id < fx.Int32(num_topk), lane_id, fx.Int32(0)),
            vec_width=1,
            dtype=fx.T.f32,
        )
    _tdm_load_checked(
        row_lds,
        _uniform_i64(_addr(x_base, 0, row, hidden_bytes)),
        hidden_bytes,
        False,
        load_check,
    )
    if fx.const_expr(num_topk > 0):
        if lane_id < fx.Int32(num_topk):
            st_lds(row_lds, fx.Int32(hidden_bytes // 4) + lane_id, weight)
        _wait_lds()
    _tdm_store(
        row_lds,
        _uniform_i64(_addr(peer, x_offset, slot, slot_bytes)),
        push_bytes,
        cache_policy=SYS_STORE,
    )


@ASTRewriter.transform
def _tdm_push_again(pushed, row, start, redo_ticks: int, redo_max: int, redo: bool, *push_args):
    """Combine, after a tensor_wait(0): row ``row``'s push into slot ``pushed`` (none if < 0), issued after
    ``read_clock()`` read ``start``, done again until a pass is in time or the row reached the cap (see
    TDM_REDO_TICKS, TDM_REDO_MAX)."""
    passes = fx.Int32(1)
    moved = arith.select(
        pushed >= fx.Int32(0), _tdm_pass_done(start, passes, redo_ticks, redo_max, redo), fx.Int32(1)
    )
    while moved == fx.Int32(0):
        again = read_clock()
        _tdm_push_row(row, pushed, *push_args)
        tdm_ops.tensor_wait(0)
        passes = passes + fx.Int32(1)
        moved = _tdm_pass_done(again, passes, redo_ticks, redo_max, redo)


@ASTRewriter.transform
def _grab_tokens(counter, lds, lds_slot, base):
    """First of the warp's next ``REDUCE_GRAB_TOKENS`` tokens from the reduce queue."""
    lane_id = fx.thread_idx.x % fx.Int32(WARP_SIZE)
    if lane_id == fx.Int32(0):
        st_lds(lds, lds_slot, atomic_add(counter, fx.Int32(0), fx.Int32(1)))
    return (_readfirstlane_i32(ld_lds(lds, lds_slot)) - base) * fx.Int32(REDUCE_GRAB_TOKENS)


@ASTRewriter.transform
def _wait_rows(flags, flag_idx, waits, epoch, rank, token, sleep: bool = False):
    """Spin until every lane in ``waits`` reads ``epoch`` from its row's flag; ``sleep``: ``s_sleep`` between
    polls, for the SDMA combine, whose flags come a whole block of rows at a time."""
    spin_start = read_clock()
    value = _ld_sys(flags, flag_idx)
    while _popc(_ballot(waits & (value != epoch))) > fx.Int32(0):
        if fx.const_expr(sleep):
            rocdl.s_sleep(sdma.POLL_SLEEP)
        if timed_out(spin_start):
            watchdog_report(
                "[DeepEP FlyDSL V2 combine] row timeout: rank={} token={} flag={} epoch={}\n",
                rank,
                token,
                value,
                epoch,
            )
            spin_start = read_clock()
        value = _ld_sys(flags, flag_idx)


# a push warp, its last row landed and nothing of it in flight, also marks itself done on its destination
# (COMBINE_DONE_OFFSET), and a reducer that has waited long for a row takes that warp's mark for the row's
# flag. When a rank's call starts seconds after its peers' (a first call, compiled at different speeds)
# while their queues are evicted, a few flags they write into it in its next call never show, in memory
# either (a system-scope atomic reads the old epoch): the combine hung there. Where the marks do not fit
# (more than 32768 push warps a source, or a flag region full of slots), only the flags count
# a reducer reads the done marks only after this many realtime ticks (100 MHz) of waiting for a row: 1 ms
COMBINE_DONE_AFTER_TICKS = 100_000


def _done_index(waits, lane_r, index, warps_per_peer: int):
    """The push-done mark of a waiting lane: that of source lane_r's warp index % warps_per_peer."""
    return arith.select(
        waits, lane_r * fx.Int32(warps_per_peer) + index % fx.Int32(warps_per_peer), fx.Int32(0)
    )


@ASTRewriter.transform
def _wait_rows_or_done(flags, flag_idx, waits, epoch, rank, token, done, lane_r, index, warps_per_peer: int):
    """``_wait_rows``, where the done mark of the warp that pushed a lane's row counts as the row's flag;
    read only once the wait is past COMBINE_DONE_AFTER_TICKS, far beyond a flag's usual wait."""
    spin_start = read_clock()
    wait_start = spin_start
    value = _ld_sys(flags, flag_idx)
    while _popc(_ballot(waits & (value != epoch))) > fx.Int32(0):
        now = read_clock()
        if timed_out_at(now, spin_start):
            watchdog_report(
                "[DeepEP FlyDSL V2 combine] row timeout: rank={} token={} flag={} epoch={}\n",
                rank,
                token,
                value,
                epoch,
            )
            spin_start = read_clock()
        value = _ld_sys(flags, flag_idx)
        if (now - wait_start) > fx.Int64(COMBINE_DONE_AFTER_TICKS):
            mark = _ld_sys(done, _done_index(waits, lane_r, index, warps_per_peer))
            value = arith.select(mark == epoch, epoch, value)


def combine_v2_push_warps(num_channels):
    """Warps of each block that push before they reduce; the others reduce from the start. A grid
    of 96+ blocks saturates the links with about 2/3 of its warps pushing, and the rest overlap
    the reduce with the push; a narrower one is bound by how fast each CU sends, so all push."""
    return NUM_WARPS * 11 // 16 if num_channels >= 96 else NUM_WARPS


def combine_v2_grabs(num_recv_tokens, num_channels):
    """How far one combine advances the reduce queue counter: every claim of tokens, plus the one
    claim per warp that finds the queue empty."""
    return (num_recv_tokens + REDUCE_GRAB_TOKENS - 1) // REDUCE_GRAB_TOKENS + num_channels * NUM_WARPS


@ASTRewriter.transform
def _sdma_combine_push(
    queues,
    index,
    dest,
    x_base,
    topk_weights_base,
    row_begin,
    row_end,
    peer,
    base,
    epoch,
    hidden_bytes: int,
    num_topk: int,
    x_offset: int,
    weights_offset: int,
    chunk_rows: int,
    sent,
):
    """One lane, through queue ``index`` of ``queues``: rows ``row_begin..row_end`` of x and their top-k
    weights into slots ``base..`` of ``peer`` (rank ``dest``), ``chunk_rows`` rows at a time -- a copy of the
    rows, one of their weights, then a fence that raises the flag of the chunk's first slot to ``epoch`` --
    each chunk handed to the engine as soon as it is written; a fence of our sent mark of ``dest``
    (``sent``) ends."""
    copy_bytes = sdma.copy_bytes()
    fence_bytes = sdma.fence_bytes()
    q = sdma.Queue(queues, index)
    at = q.cursor()
    first = row_begin
    while first < row_end:
        rows = arith.select(row_end - first < fx.Int32(chunk_rows), row_end - first, fx.Int32(chunk_rows))
        slot = base + (first - row_begin)
        x_bytes = rows * fx.Int32(hidden_bytes)
        packets = sdma.copy_packets(x_bytes)
        if fx.const_expr(num_topk > 0):
            packets = packets + sdma.copy_packets(rows * fx.Int32(num_topk * 4))
        sdma.wait_room(q, at + _i64(packets * fx.Int32(copy_bytes) + fx.Int32(fence_bytes)), dest)
        at = sdma.put_copies(
            q, at, _addr(x_base, 0, first, hidden_bytes), _addr(peer, x_offset, slot, hidden_bytes), x_bytes
        )
        if fx.const_expr(num_topk > 0):
            at = sdma.put_copies(
                q,
                at,
                _addr(topk_weights_base, 0, first, num_topk * 4),
                _addr(peer, weights_offset, slot, num_topk * 4),
                rows * fx.Int32(num_topk * 4),
            )
        at = sdma.put_fence(q, at, _addr(peer, COMBINE_FLAGS_OFFSET, slot, 4), epoch)
        sdma.submit(q, at)
        first = first + fx.Int32(chunk_rows)
    sdma.finish(q, at, _addr(sent, 0, dest, 4), epoch, dest)


def _make_combine_v2(
    num_ranks,
    num_channels,
    hidden,
    elem_bytes,
    num_topk,
    has_bias_0,
    has_bias_1,
    num_nvl_bytes,
    sdma_chunk_rows=0,
):
    assert num_ranks <= WARP_SIZE and num_topk <= WARP_SIZE
    hidden_bytes = hidden * elem_bytes
    assert hidden_bytes % 16 == 0
    # SDMA (sdma_chunk_rows > 0): BUFFER_PTRS is the table of v2_sdma_table_words; warp p of block 0 drives
    # the queue to the p-th peer, and every warp reduces from the start. A chunk's rows are one copy in
    # i32 bytes, cut into packets of at most sdma.MAX_COPY_BYTES
    use_sdma = sdma_chunk_rows > 0
    assert not use_sdma or (
        1 < num_ranks <= SDMA_MAX_RANKS and sdma_chunk_rows * hidden_bytes < 2**31 - sdma.MAX_COPY_BYTES
    )
    layout, _ = combine_v2_layout(num_nvl_bytes, hidden_bytes, num_topk, use_sdma)
    slot_bytes = combine_v2_slot_bytes(hidden_bytes, num_topk)
    if use_sdma:
        row_stride = hidden_bytes
        weights_offset = layout["topk_weights"]
        weight_stride = num_topk * 4
    else:
        row_stride = slot_bytes
        weights_offset = layout["x"] + hidden_bytes
        weight_stride = slot_bytes
    # the whole slot, its padding included: a TDM store writes memory in 128-byte blocks, and one that ends
    # inside a block merges into it with a read-modify-write, which over XGMI costs far more than storing
    # the padding (hidden 7168 bf16 and top-8 end 32 bytes into the slot's last block). The padding comes
    # from the warp's LDS buffer and is never read
    push_bytes = slot_bytes
    push_warps = 0 if use_sdma else combine_v2_push_warps(num_channels)
    if USE_TDM:
        # each pusher holds a whole slot in LDS: the weights go with the row's store
        push_warps = min(push_warps, (MAX_LDS_BYTES - NUM_WARPS * 4) // slot_bytes)
    grid_push_warps = num_channels * push_warps
    assert (use_sdma or grid_push_warps >= num_ranks) and REDUCE_GRAB_TOKENS * num_ranks <= WARP_SIZE
    push_done = (
        not use_sdma
        and grid_push_warps * 4 * 8 <= COMBINE_DONE_BYTES
        and combine_v2_layout(num_nvl_bytes, hidden_bytes, num_topk)[1] * 4
        <= COMBINE_FLAGS_BYTES - COMBINE_DONE_BYTES
    )
    vec_elems = 16 // elem_bytes
    num_vecs = hidden_bytes // 16
    num_steps = (num_vecs + WARP_SIZE - 1) // WARP_SIZE
    steps_per_pass = max(1, TRAITS.combine_loads_in_flight // (num_ranks + int(has_bias_0) + int(has_bias_1)))
    row_buffer_bytes = slot_bytes
    lds_grab = (push_warps * row_buffer_bytes if USE_TDM else 0) // 4
    # Read here and pass down, rather than reading in a helper, so these values are part of the kernel.
    # The environment is process-wide and cached (common.envs); changing it needs a new process.
    tdm_guard = envs.PRIMUS_TURBO_DEEPEP_V2_TDM_GUARD
    redo = tdm_guard in ("redo", "all")
    load_check = tdm_guard == "all"
    redo_ticks = TDM_REDO_TICKS
    redo_max = TDM_REDO_MAX
    smem_bytes = lds_grab * 4 + NUM_WARPS * 4

    @flyc.kernel(name="deep_ep_combine_v2_kernel", known_block_size=[NUM_THREADS, 1, 1])
    def combine_v2_kernel(
        RECV_X: fx.Tensor,
        RECV_TOPK_WEIGHTS: fx.Tensor,
        X: fx.Tensor,
        TOPK_WEIGHTS: fx.Tensor,
        BIAS_0: fx.Tensor,
        BIAS_1: fx.Tensor,
        RANK_PREFIX_MATRIX: fx.Tensor,
        SEND_HEAD: fx.Tensor,
        BUFFER_PTRS: fx.Tensor,
        REDUCE_COUNTER: fx.Tensor,
        num_rows: fx.Int32,
        num_recv_tokens: fx.Int32,
        rank: fx.Int32,
        epoch: fx.Int32,
        grab_base: fx.Int32,
    ):
        thread_id = fx.thread_idx.x
        block_id = fx.block_idx.x
        lane_id = thread_id % fx.Int32(WARP_SIZE)
        warp_id = thread_id // fx.Int32(WARP_SIZE)
        buffer_ptrs_res = create_buffer_resource(BUFFER_PTRS, max_size=True)
        local = _load_ptr(buffer_ptrs_res, rank)
        rank_prefix_res = create_buffer_resource(RANK_PREFIX_MATRIX, max_size=True)
        lds = fx.arith.ArithValue(lds_base(), signed=True)

        # per source rank s: where its rows of x begin, and where our rank's rows start
        # in s's region (the tokens s sends to the ranks before ours)
        peers = []
        row_begins = []
        bases = []
        for s in range_constexpr(num_ranks):
            peers.append(_load_ptr(buffer_ptrs_res, fx.Int32(s)))
            row_begins.append(_rank_prefix(rank_prefix_res, num_ranks, s - 1, rank))
            base = fx.Int32(0)
            for r in range_constexpr(num_ranks):
                count = _rank_prefix(rank_prefix_res, num_ranks, s, fx.Int32(r)) - _rank_prefix(
                    rank_prefix_res, num_ranks, s - 1, fx.Int32(r)
                )
                base = base + arith.select(fx.Int32(r) < rank, count, fx.Int32(0))
            bases.append(base)

        x_base = tensor_addr(X)
        sdma_issuer = None
        sdma_dest = None
        if fx.const_expr(use_sdma):
            # ---- SDMA push: the rows of x for source rank s are consecutive, and so are their slots on s,
            # so warp p of block 0 drives the queue to the p-th peer: a copy of a block of sdma_chunk_rows
            # rows, one of their weights and a fence raising the block's first flag at a time ----
            rows_received = _rank_prefix(rank_prefix_res, num_ranks, num_ranks - 1, rank)
            sdma_issuer = (block_id == fx.Int32(0)) & (warp_id < fx.Int32(num_ranks - 1))
            sdma_dest = warp_id + arith.select(warp_id >= rank, fx.Int32(1), fx.Int32(0))
            dest_peer = peers[0]
            dest_begin = row_begins[0]
            dest_end = row_begins[1] if num_ranks > 1 else rows_received
            dest_base = bases[0]
            for s in range_constexpr(1, num_ranks):
                is_s = sdma_dest == fx.Int32(s)
                dest_peer = arith.select(is_s, peers[s], dest_peer)
                dest_begin = arith.select(is_s, row_begins[s], dest_begin)
                dest_end = arith.select(
                    is_s, row_begins[s + 1] if s + 1 < num_ranks else rows_received, dest_end
                )
                dest_base = arith.select(is_s, bases[s], dest_base)
            if sdma_issuer & (lane_id == fx.Int32(0)):
                _sdma_combine_push(
                    _load_ptr(buffer_ptrs_res, fx.Int32(num_ranks)),
                    warp_id,
                    sdma_dest,
                    x_base,
                    tensor_addr(TOPK_WEIGHTS),
                    dest_begin,
                    dest_end,
                    dest_peer,
                    dest_base,
                    epoch,
                    hidden_bytes,
                    num_topk,
                    layout["x"],
                    weights_offset,
                    sdma_chunk_rows,
                    local + fx.Int64(SDMA_SENT_OFFSET),
                )
        else:
            # ---- push (the first push_warps warps of each block): each row of x back to its source
            # rank, but for our own rows, which the reduce reads from x; a row's flag goes up once
            # the row is visible ----
            # rows are grouped by source, so a warp sticks to one source: walking them in order would
            # have the whole GPU writing to one peer, over one link, at a time
            global_warp = block_id * fx.Int32(push_warps) + warp_id
            num_peers = num_ranks - 1
            warps_per_peer = grid_push_warps // num_peers
            warp_source = global_warp % fx.Int32(num_peers)
            warp_source = warp_source + arith.select(warp_source >= rank, fx.Int32(1), fx.Int32(0))
            # the rows actually received, not num_rows: under a worst-case allocation x has
            # num_worst_tokens rows, and pushing its tail would land on other ranks' slots
            rows_received = _rank_prefix(rank_prefix_res, num_ranks, num_ranks - 1, rank)
            peer = peers[0]
            row_begin = row_begins[0]
            row_end = row_begins[1] if num_ranks > 1 else rows_received
            base = bases[0]
            for s in range_constexpr(1, num_ranks):
                is_s = warp_source == fx.Int32(s)
                peer = arith.select(is_s, peers[s], peer)
                row_begin = arith.select(is_s, row_begins[s], row_begin)
                row_end = arith.select(
                    is_s, row_begins[s + 1] if s + 1 < num_ranks else rows_received, row_end
                )
                base = arith.select(is_s, bases[s], base)
            row = row_begin + global_warp // fx.Int32(num_peers)
            is_pusher = (warp_id < fx.Int32(push_warps)) & (
                global_warp < fx.Int32(warps_per_peer * num_peers)
            )
            row = arith.select(is_pusher, row, row_end)
            peer_flags = peer + fx.Int64(COMBINE_FLAGS_OFFSET)
            row_lds = None
            if fx.const_expr(USE_TDM):
                row_lds = lds + _readfirstlane_i32(warp_id) * fx.Int32(row_buffer_bytes)
            pushed = fx.Int32(-1)
            topk_weights_res = create_buffer_resource(TOPK_WEIGHTS, max_size=True)
            push_args = (
                row_lds,
                x_base,
                hidden_bytes,
                num_topk,
                topk_weights_res,
                peer,
                layout["x"],
                slot_bytes,
                push_bytes,
                load_check,
            )
            pushed_row = row
            pushed_start = read_clock() if USE_TDM else fx.Int64(0)
            while row < row_end:
                slot = row - row_begin + base
                # the previous row has landed, and is done with the LDS buffer
                if fx.const_expr(USE_TDM):
                    tdm_ops.tensor_wait(0)
                else:
                    wait_mem_all()
                if fx.const_expr(USE_TDM):
                    # before its flag goes up
                    _tdm_push_again(pushed, pushed_row, pushed_start, redo_ticks, redo_max, redo, *push_args)
                    pushed_start = read_clock()
                weight = fx.Float32(0.0)
                if fx.const_expr(num_topk > 0):
                    weight = buffer_load(
                        topk_weights_res,
                        row * fx.Int32(num_topk)
                        + arith.select(lane_id < fx.Int32(num_topk), lane_id, fx.Int32(0)),
                        vec_width=1,
                        dtype=fx.T.f32,
                    )
                if fx.const_expr(USE_TDM):
                    _tdm_load_checked(
                        row_lds,
                        _uniform_i64(_addr(x_base, 0, row, hidden_bytes)),
                        hidden_bytes,
                        False,
                        load_check,
                    )
                    if fx.const_expr(num_topk > 0):
                        if lane_id < fx.Int32(num_topk):
                            st_lds(row_lds, fx.Int32(hidden_bytes // 4) + lane_id, weight)
                        _wait_lds()
                    _tdm_store(
                        row_lds,
                        _uniform_i64(_addr(peer, layout["x"], slot, slot_bytes)),
                        push_bytes,
                        cache_policy=SYS_STORE,
                    )
                else:
                    _copy_row(
                        _addr(peer, layout["x"], slot, slot_bytes),
                        _addr(x_base, 0, row, hidden_bytes),
                        hidden_bytes,
                        FANOUT_PIECE_BYTES,
                        store_cache_modifier=SYS_STORE,
                    )
                    if fx.const_expr(num_topk > 0):
                        if lane_id < fx.Int32(num_topk):
                            _st_sys(_addr(peer, weights_offset, slot, slot_bytes), lane_id, weight)
                # raise the previous row's flag only now: the store waits to be sent before the warp
                # goes on, which this row's transfer hides
                if (pushed >= fx.Int32(0)) & (lane_id == fx.Int32(0)):
                    _st_sys(peer_flags, pushed, epoch)
                pushed = slot
                pushed_row = row
                row = row + fx.Int32(warps_per_peer)
            if fx.const_expr(USE_TDM):
                tdm_ops.tensor_wait(0)
            else:
                wait_mem_all()
            if fx.const_expr(USE_TDM):
                _tdm_push_again(pushed, pushed_row, pushed_start, redo_ticks, redo_max, redo, *push_args)
            if (pushed >= fx.Int32(0)) & (lane_id == fx.Int32(0)):
                _st_sys(peer_flags, pushed, epoch)
            if fx.const_expr(push_done):
                # nothing of this warp is in flight any more: a reducer that waits too long for one of its
                # rows takes this mark for the row's flag
                if is_pusher & (lane_id == fx.Int32(0)):
                    _st_sys(
                        peer + fx.Int64(COMBINE_DONE_OFFSET),
                        rank * fx.Int32(warps_per_peer) + global_warp // fx.Int32(num_peers),
                        epoch,
                    )

        # ---- reduce: each of our tokens over the ranks it went to, as soon as its rows are in;
        # warps claim tokens in order from a queue, the pushers once they are done ----
        # where rank r's rows start in our region: the tokens we sent to the ranks before r
        own_bases = []
        running = fx.Int32(0)
        for r in range_constexpr(num_ranks):
            own_bases.append(running)
            own_prev = _uniform_load_i32(
                rank_prefix_res,
                arith.select(rank > fx.Int32(0), (rank - fx.Int32(1)) * fx.Int32(num_ranks), fx.Int32(0))
                + fx.Int32(r),
            )
            own_prev = arith.select(rank > fx.Int32(0), own_prev, fx.Int32(0))
            running = (
                running
                + _uniform_load_i32(rank_prefix_res, rank * fx.Int32(num_ranks) + fx.Int32(r))
                - own_prev
            )
        # lane l looks after rank l % num_ranks of the claim's token l / num_ranks
        lane_r = lane_id % fx.Int32(num_ranks)
        lane_base = own_bases[0]
        for r in range_constexpr(1, num_ranks):
            lane_base = arith.select(lane_r == fx.Int32(r), own_bases[r], lane_base)

        send_head_res = create_buffer_resource(SEND_HEAD, max_size=True)
        recv_x_base = tensor_addr(RECV_X)
        local_flags = local + fx.Int64(COMBINE_FLAGS_OFFSET)
        counter = tensor_addr(REDUCE_COUNTER)
        lds_slot = fx.Int32(lds_grab) + warp_id
        in_dtype = X.element_type
        f32_vec = fx.T.vec(vec_elems, fx.T.f32)
        in_vec = fx.T.vec(vec_elems, in_dtype.ir_type)
        first = _grab_tokens(counter, lds, lds_slot, grab_base)
        while first < num_recv_tokens:
            token_end = arith.select(
                first + fx.Int32(REDUCE_GRAB_TOKENS) < num_recv_tokens,
                first + fx.Int32(REDUCE_GRAB_TOKENS),
                num_recv_tokens,
            )
            # the claim's send_head entries in one load, and its rows' flags in one wait
            in_claim = lane_id < (token_end - first) * fx.Int32(num_ranks)
            index = load_i32(
                send_head_res, arith.select(in_claim, first * fx.Int32(num_ranks) + lane_id, fx.Int32(0))
            )
            index = arith.select(in_claim, index, fx.Int32(-1))
            waits = (lane_r != rank) & (index >= fx.Int32(0))
            if fx.const_expr(use_sdma):
                # the fence of the row's block raised the block's first flag
                _wait_rows(
                    local_flags,
                    arith.select(
                        waits,
                        lane_base + index // fx.Int32(sdma_chunk_rows) * fx.Int32(sdma_chunk_rows),
                        fx.Int32(0),
                    ),
                    waits,
                    epoch,
                    rank,
                    first,
                    True,
                )
            elif fx.const_expr(push_done):
                # source lane_r's warp index % warps_per_peer pushed the row
                _wait_rows_or_done(
                    local_flags,
                    arith.select(waits, lane_base + index, fx.Int32(0)),
                    waits,
                    epoch,
                    rank,
                    first,
                    local + fx.Int64(COMBINE_DONE_OFFSET),
                    lane_r,
                    index,
                    warps_per_peer,
                )
            else:
                _wait_rows(
                    local_flags,
                    arith.select(waits, lane_base + index, fx.Int32(0)),
                    waits,
                    epoch,
                    rank,
                    first,
                )
            token = first
            while token < token_end:
                claim_lane = (token - first) * fx.Int32(num_ranks)
                row_resources = []
                is_routed = []
                weight_addrs = []
                for r in range_constexpr(num_ranks):
                    index_r = _readlane_i32(index, claim_lane + fx.Int32(r))
                    routed = index_r >= fx.Int32(0)
                    index_r = arith.select(routed, index_r, fx.Int32(0))
                    # our own rows were not pushed: they are in x
                    is_own = rank == fx.Int32(r)
                    slot = arith.select(is_own, row_begins[r], own_bases[r]) + index_r
                    row_resources.append(
                        create_buffer_resource_from_addr(
                            _uniform_i64(
                                arith.select(
                                    is_own,
                                    _addr(x_base, 0, slot, hidden_bytes),
                                    _addr(local, layout["x"], slot, row_stride),
                                )
                            ),
                            num_records_bytes=arith.select(routed, fx.Int32(hidden_bytes), fx.Int32(0)),
                        )
                    )
                    # an unrouted rank's weight is masked out below: read it from our own region,
                    # since x and its weights are empty on a rank that received no tokens
                    weight_addrs.append(
                        arith.select(
                            routed,
                            arith.select(
                                is_own,
                                _addr(tensor_addr(TOPK_WEIGHTS), 0, slot, num_topk * 4),
                                _addr(local, weights_offset, slot, weight_stride),
                            ),
                            _addr(local, weights_offset, fx.Int32(0), weight_stride),
                        )
                    )
                    is_routed.append(routed)
                bias_resources = []
                for has_bias, bias in ((has_bias_0, BIAS_0), (has_bias_1, BIAS_1)):
                    if fx.const_expr(has_bias):
                        bias_resources.append(
                            create_buffer_resource_from_addr(
                                _addr(tensor_addr(bias), 0, token, hidden_bytes),
                                num_records_bytes=hidden_bytes,
                            )
                        )
                out_res = create_buffer_resource_from_addr(
                    _addr(recv_x_base, 0, token, hidden_bytes), num_records_bytes=hidden_bytes
                )
                for first_step in range_constexpr(0, num_steps, steps_per_pass):
                    steps = range(first_step, min(first_step + steps_per_pass, num_steps))
                    cols = [(lane_id + fx.Int32(step * WARP_SIZE)) * fx.Int32(vec_elems) for step in steps]
                    sums = [None] * len(cols)
                    sources = [(res, 0) for res in bias_resources]
                    sources += [(row_resources[r], SYS_LOAD) for r in range(num_ranks)]
                    for res, cache_modifier in sources:
                        values = [
                            buffer_load(
                                res, col, vec_width=vec_elems, dtype=in_dtype, cache_modifier=cache_modifier
                            )
                            for col in cols
                        ]
                        for k, value in enumerate(values):
                            term = value if fx.const_expr(elem_bytes == 4) else fx.arith.extf(f32_vec, value)
                            sums[k] = term if sums[k] is None else fx.arith.addf(sums[k], term)
                    for k, col in enumerate(cols):
                        out = sums[k] if fx.const_expr(elem_bytes == 4) else fx.arith.trunc_f(in_vec, sums[k])
                        buffer_store(out, out_res, col)
                if fx.const_expr(num_topk > 0):
                    if lane_id < fx.Int32(num_topk):
                        weight = fx.Float32(0.0)
                        for r in range_constexpr(num_ranks):
                            value = _ld_sys(weight_addrs[r], lane_id, dtype=fx.T.f32)
                            weight = weight + arith.select(is_routed[r], value, fx.Float32(0.0))
                        recv_topk_weights_res = create_buffer_resource(RECV_TOPK_WEIGHTS, max_size=True)
                        buffer_store(weight, recv_topk_weights_res, token * fx.Int32(num_topk) + lane_id)
                token = token + fx.Int32(1)
            first = _grab_tokens(counter, lds, lds_slot, grab_base)

        if fx.const_expr(use_sdma):
            # x and the weights may be reused once the kernel ends: wait for the engine to have read them
            if sdma_issuer & (lane_id == fx.Int32(0)):
                sdma.wait_value(local + fx.Int64(SDMA_SENT_OFFSET), sdma_dest, epoch, rank, sdma_dest)

    return combine_v2_kernel, smem_bytes


@flyc.jit
def launch_combine_v2(
    recv_x,
    recv_topk_weights,
    x,
    topk_weights,
    bias_0,
    bias_1,
    rank_prefix_matrix,
    send_head,
    buffer_ptrs,
    reduce_counter,
    num_rows: fx.Int32,
    num_recv_tokens: fx.Int32,
    rank: fx.Int32,
    epoch: fx.Int32,
    grab_base: fx.Int32,
    num_ranks: fx.Constexpr[int],
    num_channels: fx.Constexpr[int],
    hidden: fx.Constexpr[int],
    elem_bytes: fx.Constexpr[int],
    num_topk: fx.Constexpr[int],
    has_bias_0: fx.Constexpr[bool],
    has_bias_1: fx.Constexpr[bool],
    num_nvl_bytes: fx.Constexpr[int],
    sdma_chunk_rows: fx.Constexpr[int],
    stream: fx.Stream,
):
    kernel, smem_bytes = _make_combine_v2(
        num_ranks,
        num_channels,
        hidden,
        elem_bytes,
        num_topk,
        has_bias_0,
        has_bias_1,
        num_nvl_bytes,
        sdma_chunk_rows,
    )
    kernel(
        recv_x,
        recv_topk_weights,
        x,
        topk_weights,
        bias_0,
        bias_1,
        rank_prefix_matrix,
        send_head,
        buffer_ptrs,
        reduce_counter,
        num_rows,
        num_recv_tokens,
        rank,
        epoch,
        grab_base,
    ).launch(grid=(num_channels, 1, 1), block=(NUM_THREADS, 1, 1), stream=stream, smem=smem_bytes)
