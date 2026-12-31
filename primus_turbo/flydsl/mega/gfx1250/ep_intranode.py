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

from typing import Optional

import flydsl.expr as fx
import flydsl.expr.math as fmath
from flydsl._mlir import ir
from flydsl._mlir.dialects import llvm
from flydsl._mlir.dialects import vector as _vector
from flydsl.compiler.ast_rewriter import ASTRewriter
from flydsl.expr import arith, const_expr, range_constexpr
from flydsl.expr.rocdl import tdm_ops
from flydsl.expr.utils.arith import ArithValue

from primus_turbo.flydsl.deep_ep.common import SYS_STORE, _uniform_i64
from primus_turbo.flydsl.deep_ep.intranode_v2_kernel import (
    TDM_REDO_MAX,
    TDM_REDO_TICKS,
    _tdm_load,
    _tdm_load_checked,
    _tdm_pass_done,
    _tdm_store,
    _wait_lds,
)
from primus_turbo.flydsl.mega.gfx1250.prims import (
    CPOL_DEVICE_STREAM,
    CPOL_SYSTEM_STREAM,
    WAVE,
    _readfirstlane_i32,
    atomic_add,
    cast,
    ceildiv,
    copy_warp,
    elem_ptr,
    ld,
    memory_fence,
    read_clock,
    spin_timed_out,
    st,
    wait_mem_all,
)
from primus_turbo.flydsl.mega.gfx1250.symm_buffer import BLOCK_M as POOL_BLOCK_M
from primus_turbo.flydsl.mega.gfx1250.symm_buffer import SymBuffer, Workspace
from primus_turbo.flydsl.utils.buffer_ops import (
    buffer_load,
    buffer_store,
    create_buffer_resource_from_addr,
)
from primus_turbo.flydsl.utils.gemm_helper import emit_for, emit_if_then

_WARP = 64
_BLOCK_THREADS = 512
_PVEC = 8
_NUM_WARPS = _BLOCK_THREADS // _WARP
# fold rows a combine warp pushes per group; their index loads and payload stores overlap
_ROW_UNROLL = 4
# per-warp ceiling on bf16x8 loads in flight in _sum_pool_rows; above it the 8-row sum spills
_MAX_LOADS_IN_FLIGHT = 64


@ASTRewriter.transform
def spin_until_flag_reaches(
    flag_base: ArithValue,
    flag_idx: fx.Int32,
    expected: fx.Int64,
    scope: str,
    rank: int,
    tag: str,
):
    """Spin the calling lane until the i64 flag at flag_base[flag_idx] is at least expected."""
    message = f"[MEGA rank={rank} {tag}] flag wait timeout: flag_idx={{}} flag={{}} expected={{}}\n"
    spin_start = read_clock()
    wait_mem_all()
    flag = ld(flag_base, flag_idx, scope=scope, dtype=fx.T.i64)
    while flag < expected:
        fx.rocdl.s_sleep(fx.Int32(1))
        if spin_timed_out(spin_start):
            fx.printf(message, flag_idx, flag, expected)
            spin_start = read_clock()
        wait_mem_all()
        flag = ld(flag_base, flag_idx, scope=scope, dtype=fx.T.i64)


@ASTRewriter.transform
def spin_until_ticket(
    flag_base: ArithValue,
    flag_idx: fx.Int32,
    ticket: fx.Int64,
    scope: str,
    rank: int,
    tag: str,
    tag_id: int,
    timeouts_ptr: ArithValue,
):
    """Spin until an i64 flag reaches ``ticket``, and count each timeout print.

    ``tag_id`` selects ``timeouts[tag_id]``. The grid and xgmi barriers keep their own prints;
    this is for the waits added with the balance path.
    """
    message = f"[MEGA rank={rank} {tag}] flag wait timeout: flag_idx={{}} flag={{}} expected={{}}\n"
    spin_start = read_clock()
    wait_mem_all()
    flag = ld(flag_base, flag_idx, scope=scope, dtype=fx.T.i64)
    while flag < ticket:
        fx.rocdl.s_sleep(fx.Int32(1))
        if spin_timed_out(spin_start):
            fx.printf(message, flag_idx, flag, ticket)
            atomic_add(timeouts_ptr, fx.Int32(tag_id), fx.Int64(1), scope="agent")
            spin_start = read_clock()
        wait_mem_all()
        flag = ld(flag_base, flag_idx, scope=scope, dtype=fx.T.i64)


def same_rank_order(expert_ids, topk_position, num_experts_per_rank):
    """Return (same_rank_position, num_same_rank_routes) of a valid route among routes to its rank."""
    expert_id = expert_ids[topk_position]
    dst_rank = expert_id // fx.Int32(num_experts_per_rank)
    same_rank_position = fx.Int32(0)
    num_same_rank_routes = fx.Int32(1)
    for other_position, other_expert_id in enumerate(expert_ids):
        if other_position == topk_position:
            continue
        is_same_rank = (other_expert_id >= fx.Int32(0)) & (
            other_expert_id // fx.Int32(num_experts_per_rank) == dst_rank
        )
        # ties break by topk_position so the order stays total
        is_before = (
            other_expert_id <= expert_id if other_position < topk_position else other_expert_id < expert_id
        )
        same_rank_position += arith.select(is_same_rank & is_before, fx.Int32(1), fx.Int32(0))
        num_same_rank_routes += arith.select(is_same_rank, fx.Int32(1), fx.Int32(0))
    return same_rank_position, num_same_rank_routes


@ASTRewriter.transform
def _tdm_send_row(row_lds, src_addr, dst_addr, num_bytes: int, row2=None):
    """One row from ``src_addr`` to a peer's ``dst_addr`` through the warp's LDS row buffer ``row_lds`` with TDM, a
    load then a system-scope store, both done on return. A queue eviction can drop queued TDM ops, so a pass that
    took long enough to have been evicted moves the row again (DeepEP's ``TDM_REDO_TICKS``): nobody reads the row
    before its expert's flag, so moving it twice is harmless. ``row2`` = ``(lds, src, dst, num_bytes)``: a second row
    (an MXFP8 token's scale row) moved in the same passes."""
    moved = fx.Int32(0)
    passes = fx.Int32(0)
    while moved == fx.Int32(0):
        start = read_clock()
        tdm_ops.tensor_wait(0)
        if const_expr(row2 is None):
            _tdm_load_checked(row_lds, src_addr, num_bytes, False, False)
        else:
            _tdm_load(row_lds, src_addr, num_bytes)
            _tdm_load(row2[0], row2[1], row2[3])
            tdm_ops.tensor_wait(0)
        _tdm_store(row_lds, dst_addr, num_bytes, cache_policy=SYS_STORE)
        if const_expr(row2 is not None):
            _tdm_store(row2[0], row2[2], row2[3], cache_policy=SYS_STORE)
        tdm_ops.tensor_wait(0)
        passes = passes + fx.Int32(1)
        moved = _tdm_pass_done(start, passes, TDM_REDO_TICKS, TDM_REDO_MAX, True)


@ASTRewriter.transform
def _tdm_store_row(row_lds, dst_addr, num_bytes: int):
    """The row in the wave's LDS row buffer ``row_lds`` to a peer's ``dst_addr`` with a system-scope TDM store, done
    on return; stored again if the pass took long enough to have been evicted (see :func:`_tdm_send_row`)."""
    moved = fx.Int32(0)
    passes = fx.Int32(0)
    while moved == fx.Int32(0):
        start = read_clock()
        _tdm_store(row_lds, dst_addr, num_bytes, cache_policy=SYS_STORE)
        tdm_ops.tensor_wait(0)
        passes = passes + fx.Int32(1)
        moved = _tdm_pass_done(start, passes, TDM_REDO_TICKS, TDM_REDO_MAX, True)


def _st_lds_bf16x8(row_lds, col, value):
    """Eight bf16 at column ``col`` (a multiple of 8) of the LDS row at ``row_lds``, one 16-byte store."""
    word = llvm.BitcastOp(ir.IntegerType.get_signless(128), fx.as_ir_value(value)).result
    # a plain store: st() emits an atomic one, and atomics stop at 8 bytes
    llvm.StoreOp(word, elem_ptr(row_lds, col // fx.Int32(_PVEC), 3, 16), alignment=16)


def _finish_row(tdm_row, num_bytes: int):
    """Send the row the wave just wrote to its LDS buffer: ``tdm_row`` = ``(row_lds, dst_addr)``."""
    row_lds, dst_addr = tdm_row
    _wait_lds()
    _tdm_store_row(row_lds, dst_addr, num_bytes)


def is_primary_route(expert_ids, topk_position, num_experts_per_rank):
    """Return whether the route is first to its rank; only ids < 0 count as invalid, callers bound the top."""
    same_rank_position, _ = same_rank_order(expert_ids, topk_position, num_experts_per_rank)
    return (expert_ids[topk_position] >= fx.Int32(0)) & (same_rank_position == fx.Int32(0))


@ASTRewriter.transform
def dispatch_bf16_tile(
    sym: SymBuffer,
    workspace: Workspace,
    thread_index: fx.Int32,
    block_index: fx.Int32,
    hidden_size: int,
    input_res: ArithValue,
    expert_send_dst_rank_res: ArithValue,
    expert_send_count_res: ArithValue,
    expert_send_offset_res: ArithValue,
    dispatched_token_idx_res: ArithValue,
    dispatch_parity: fx.Int32,
    dispatch_chunk_counter_ptr: ArithValue,
    num_chunks: int,
    num_ranks: int,
    num_experts_per_rank: int,
    rank: int,
    block_threads: int = _BLOCK_THREADS,
    experts_per_publish: int = 1,
    scale_res: Optional[ArithValue] = None,
    input_ptr: Optional[ArithValue] = None,
    row_lds: Optional[ArithValue] = None,
    scale_ptr: Optional[ArithValue] = None,
):
    """Push this block's chunk of every expert's task to one dst rank, in ascending expert order.

    With ``row_lds`` (the LDS address of one ``hidden_bytes`` row buffer per warp) and ``input_ptr`` (the input's
    address), the token rows move with TDM (:func:`_tdm_send_row`) instead of a warp copy: on gfx1250 a CU copy
    to a peer GPU is much slower. With ``scale_ptr`` (MXFP8, the scale rows' address) a token's scale row rides the same
    TDM passes, after its row in the wave's buffer (``hidden_size + hidden_size / 32`` bytes a wave).

    ``experts_per_publish`` experts share one store retire + barrier before their flags go out (in
    ascending order, so the single-flag wait still holds); it must divide ``num_experts_per_rank``.

    With ``scale_res`` the tokens are MXFP8: ``input_res`` holds E4M3 rows of ``hidden_size`` bytes and
    ``scale_res`` their raw E8M0 scale rows (``hidden_size / 32`` bytes); they land in the dispatch
    token buffer's fp8 view (``SymmBuffer.dispatch_fp8_views``)."""
    assert num_experts_per_rank % experts_per_publish == 0, "publish groups tile the local experts"
    mx = scale_res is not None
    hidden_bytes = hidden_size * (1 if mx else 2)
    assert hidden_bytes % 16 == 0, "a token row is whole 16-byte words"
    assert not mx or hidden_size % 512 == 0, "an E8M0 scale row is whole 16-byte words: hidden % 512 == 0"
    scale_i32 = hidden_size // 128  # i32 words of an E8M0 scale row
    assert block_threads % _WARP == 0, "a block is a whole number of 64-lane copy warps"
    num_warps = block_threads // _WARP
    hidden_i32 = hidden_bytes // 4  # row stride in i32 words
    row_stride = num_chunks * num_warps
    num_max_pool_blocks = int(workspace.num_max_pool_blocks)
    recv_token_base = rank * int(workspace.num_max_tokens_per_rank)
    # hoist workspace-derived values before any dynamic control flow (rewriter can't carry Workspace)
    token_buffer_ptr = workspace.get_dispatch_token_buffer_ptr()
    # MXFP8: the scale plane follows the receive rows
    scale_buffer_ptr = (
        token_buffer_ptr + int(workspace.num_max_recv_tokens) * hidden_size if const_expr(mx) else None
    )
    dispatch_flag_ptr = workspace.get_dispatch_flag_ptr()

    tdm = row_lds is not None
    assert not tdm or input_ptr is not None, "the TDM path reads the input by address"
    if tdm:
        # TDM ops are issued and waited per hardware wave, so each wave is a copy unit with its own LDS row buffer:
        # the two waves of a 64-lane warp sharing one would store a row the other had already overwritten
        num_warps = block_threads // WAVE
        row_stride = num_chunks * num_warps
    block_dst_rank = block_index % fx.Int32(num_ranks)
    chunk_index = block_index // fx.Int32(num_ranks)
    unit_lanes = WAVE if tdm else _WARP
    warp_id = chunk_index * fx.Int32(num_warps) + thread_index // fx.Int32(unit_lanes)
    tdm_scales = tdm and mx and scale_ptr is not None
    row_buf_bytes = hidden_bytes + (scale_i32 * 4 if const_expr(tdm_scales) else 0)
    warp_row_lds = (
        _readfirstlane_i32(row_lds + (thread_index // fx.Int32(unit_lanes)) * fx.Int32(row_buf_bytes))
        if const_expr(tdm)
        else None
    )

    # ascending expert order: flag[g] complete implies every expert <= g landed (single-flag wait)
    for expert_group in range(fx.Int32(num_experts_per_rank // experts_per_publish)):
        first_expert = expert_group * fx.Int32(experts_per_publish)
        for local_expert in range(first_expert, first_expert + fx.Int32(experts_per_publish)):
            task_index = local_expert * fx.Int32(num_ranks) + block_dst_rank
            dst_rank = buffer_load(expert_send_dst_rank_res, task_index, vec_width=1, dtype=fx.T.i32)
            source_offset = buffer_load(expert_send_offset_res, task_index, vec_width=1, dtype=fx.T.i32)
            token_count = buffer_load(expert_send_count_res, task_index, vec_width=1, dtype=fx.T.i32)
            token_buffer_address = sym.map(token_buffer_ptr, dst_rank)
            scale_buffer_address = sym.map(scale_buffer_ptr, dst_rank) if const_expr(mx) else None

            # a task's rows start on the copy unit its send offset points at, not on unit 0: an expert's task is
            # shorter than the units of its dst rank, and units in fixed order gave the first ones a row of every
            # expert in turn while the others idled (each row is a serial round trip to the peer)
            first_row = warp_id - source_offset % fx.Int32(row_stride)
            first_row = arith.select(first_row < fx.Int32(0), first_row + fx.Int32(row_stride), first_row)
            local_count = (token_count - first_row + fx.Int32(row_stride - 1)) // fx.Int32(row_stride)

            for i in range(local_count):
                token_idx = buffer_load(
                    dispatched_token_idx_res,
                    source_offset + first_row + i * fx.Int32(row_stride),
                    vec_width=1,
                    dtype=fx.T.i32,
                )
                # dst = peer dispatch_token_buffer row of this recv token, src = local input
                if const_expr(tdm):
                    scale_row = None
                    if const_expr(tdm_scales):
                        scale_row = (
                            warp_row_lds + fx.Int32(hidden_bytes),
                            _uniform_i64(scale_ptr + cast(token_idx, fx.T.i64) * fx.Int64(scale_i32 * 4)),
                            _uniform_i64(
                                scale_buffer_address
                                + cast(fx.Int32(recv_token_base) + token_idx, fx.T.i64)
                                * fx.Int64(scale_i32 * 4)
                            ),
                            scale_i32 * 4,
                        )
                    _tdm_send_row(
                        warp_row_lds,
                        _uniform_i64(input_ptr + cast(token_idx, fx.T.i64) * fx.Int64(hidden_bytes)),
                        _uniform_i64(
                            token_buffer_address
                            + cast(fx.Int32(recv_token_base) + token_idx, fx.T.i64) * fx.Int64(hidden_bytes)
                        ),
                        hidden_bytes,
                        scale_row,
                    )
                else:
                    copy_warp(
                        token_buffer_address,
                        input_res,
                        hidden_bytes,
                        dst_off=(fx.Int32(recv_token_base) + token_idx) * fx.Int32(hidden_i32),
                        src_off=token_idx * fx.Int32(hidden_i32),
                        load_cache_modifier=CPOL_DEVICE_STREAM,  # read data produced by the same agent
                        store_cache_modifier=CPOL_SYSTEM_STREAM,
                    )
                if const_expr(mx and not tdm_scales):
                    copy_warp(
                        scale_buffer_address,
                        scale_res,
                        scale_i32 * 4,
                        dst_off=(fx.Int32(recv_token_base) + token_idx) * fx.Int32(scale_i32),
                        src_off=token_idx * fx.Int32(scale_i32),
                        load_cache_modifier=CPOL_DEVICE_STREAM,
                        store_cache_modifier=CPOL_SYSTEM_STREAM,
                        warp=unit_lanes,
                    )

        if const_expr(tdm):
            tdm_ops.tensor_wait(0)
        wait_mem_all()
        fx.gpu.barrier()
        if thread_index == fx.Int32(0):
            for local_expert in range(first_expert, first_expert + fx.Int32(experts_per_publish)):
                task_index = local_expert * fx.Int32(num_ranks) + block_dst_rank
                dst_rank = buffer_load(expert_send_dst_rank_res, task_index, vec_width=1, dtype=fx.T.i32)
                dispatch_flag_address = sym.map(dispatch_flag_ptr, dst_rank)
                # each chunk's stores retired before its counter add, so the last chunk's flag add publishes them all
                chunk_count_before_add = atomic_add(
                    dispatch_chunk_counter_ptr, task_index, fx.Int64(1), scope="agent"
                )
                if chunk_count_before_add == fx.Int64(num_chunks - 1):
                    # the last chunk rearms the counter, so every launch starts from 0 whatever its chunk count
                    st(dispatch_chunk_counter_ptr, task_index, fx.Int64(0), scope="agent")
                    bank = dispatch_parity * fx.Int32(num_max_pool_blocks)
                    atomic_add(dispatch_flag_address, bank + local_expert, fx.Int64(1), scope="sys")


@ASTRewriter.transform
def _push_one_plane(
    sym,
    thread_index: fx.Int32,
    block_dst_rank: fx.Int32,
    chunk_index: fx.Int32,
    rank: int,
    num_chunks: int,
    slots: int,
    owned: int,
    block_threads: int,
    which: int,
    nrows: int,
    row_bytes: int,
    src_base: ArithValue,
    dst_base: ArithValue,
    ready_base: ArithValue,
    slot_expert_base: ArithValue,
    chunk_cnt_base: ArithValue,
    push_count_base: ArithValue,
    push_seq: fx.Int64,
):
    """Copy this chunk of one weight plane into each slot this rank owns, then publish that plane.

    Rows are split as evenly as ``num_chunks`` allows: the first ``nrows % num_chunks`` chunks take one
    extra row, and a chunk with no row still counts. Every thread of the block enters the barriers.
    """
    assert num_chunks > 0 and owned > 0, "the push needs a destination chunk and an owned expert"
    assert row_bytes % 16 == 0, "a weight row is whole 16-byte words"
    assert block_threads % _WARP == 0, "a block is a whole number of copy warps"
    nwarps = block_threads // _WARP
    base_rows = nrows // num_chunks
    extra = nrows % num_chunks
    # A zero-row chunk still enters the loop once and copies nothing, so the counter add stays reached.
    trip = base_rows + (1 if extra else 0) or 1
    for slot in range(slots):
        expert = ld(slot_expert_base, block_dst_rank * fx.Int32(slots) + fx.Int32(slot), dtype=fx.T.i32)
        mine = (expert >= fx.Int32(0)) & (expert // fx.Int32(owned) == fx.Int32(rank))
        local = expert % fx.Int32(owned)
        ahead = chunk_index < fx.Int32(extra)
        row0 = chunk_index * fx.Int32(base_rows) + fx.arith.select(ahead, chunk_index, fx.Int32(extra))
        rows_here = fx.Int32(base_rows) + fx.arith.select(ahead, fx.Int32(1), fx.Int32(0))
        dst_plane = sym.map(dst_base, block_dst_rank)
        warp = thread_index // fx.Int32(_WARP)
        for row in range(trip):
            # One copy warp per row. Every warp calling copy_warp on the same row writes it again.
            mine_row = mine & (fx.Int32(row) < rows_here) & (fx.Int32(row) % fx.Int32(nwarps) == warp)
            if mine_row:
                # 64-bit row bases: the row offset overflows i32 once a rank's own weight plane passes 8 GiB
                at = cast(row0 + fx.Int32(row), fx.T.i64)
                copy_warp(
                    dst_plane + (fx.Int64(slot) * fx.Int64(nrows) + at) * fx.Int64(row_bytes),
                    src_base + (cast(local, fx.T.i64) * fx.Int64(nrows) + at) * fx.Int64(row_bytes),
                    row_bytes,
                    load_cache_modifier=CPOL_DEVICE_STREAM,
                    store_cache_modifier=CPOL_SYSTEM_STREAM,
                )
        wait_mem_all()
        fx.gpu.barrier()
        if thread_index == fx.Int32(0):
            if mine:
                counter = (block_dst_rank * fx.Int32(slots) + fx.Int32(slot)) * fx.Int32(2) + fx.Int32(which)
                before = atomic_add(chunk_cnt_base, counter, fx.Int64(1), scope="agent")
                if before == fx.Int64(num_chunks - 1):
                    st(chunk_cnt_base, counter, fx.Int64(0), scope="agent")
                    # A compile-and-run of the same launch can execute this twice. The ticket is the
                    # generation, so a repeat must not count or publish again.
                    ready = sym.map(ready_base, block_dst_rank)
                    have = ld(ready, fx.Int32(slot), scope="sys", dtype=fx.T.i64)
                    if have < push_seq:
                        # W2 publishes its own ticket but does not count. One lent slot adds one.
                        if which == 0:
                            atomic_add(push_count_base, fx.Int32(0), fx.Int64(1), scope="agent")
                        memory_fence(order="release", scope="sys")
                        st(ready, fx.Int32(slot), push_seq, scope="sys", order="release")
        # The next slot's copy uses the whole warp, so meet again after lane 0's atomic.
        fx.gpu.barrier()


@ASTRewriter.transform
def push_slot_weights(
    sym,
    thread_index: fx.Int32,
    block_dst_rank: fx.Int32,
    chunk_index: fx.Int32,
    rank: int,
    num_chunks: int,
    slots: int,
    owned: int,
    block_threads: int,
    w1_rows: int,
    w1_row_bytes: int,
    w2_rows: int,
    w2_row_bytes: int,
    w1_base: ArithValue,
    w2_base: ArithValue,
    slot_expert_base: ArithValue,
    w1_slots_base: ArithValue,
    w2_slots_base: ArithValue,
    w1_ready_base: ArithValue,
    w2_ready_base: ArithValue,
    chunk_cnt_base: ArithValue,
    push_count_base: ArithValue,
    push_seq: fx.Int64,
):
    """Push this chunk of W1 and then W2. The two planes do not share a chunk counter."""
    _push_one_plane(
        sym,
        thread_index,
        block_dst_rank,
        chunk_index,
        rank,
        num_chunks,
        slots,
        owned,
        block_threads,
        0,
        w1_rows,
        w1_row_bytes,
        w1_base,
        w1_slots_base,
        w1_ready_base,
        slot_expert_base,
        chunk_cnt_base,
        push_count_base,
        push_seq,
    )
    _push_one_plane(
        sym,
        thread_index,
        block_dst_rank,
        chunk_index,
        rank,
        num_chunks,
        slots,
        owned,
        block_threads,
        1,
        w2_rows,
        w2_row_bytes,
        w2_base,
        w2_slots_base,
        w2_ready_base,
        slot_expert_base,
        chunk_cnt_base,
        push_count_base,
        push_seq,
    )


def _pool_row_resource(l2_ptr, pool_row, row_bytes, is_present=True):
    """Buffer resource over one pool row; an absent row gets num_records 0, so its loads read 0 at no cost."""
    base = l2_ptr + cast(pool_row, fx.T.i64) * fx.Int64(row_bytes)
    num_records_bytes = (
        row_bytes if is_present is True else arith.select(is_present, fx.Int32(row_bytes), fx.Int32(0))
    )
    return create_buffer_resource_from_addr(base, num_records_bytes=num_records_bytes)


def _sum_pool_rows(
    pool_rows,
    l2_ptr,
    combine_token_res,
    dst_base,
    dropped_base,
    lane_col,
    hidden,
    bias=None,
    warp=_WARP,
    tdm_row=None,
):
    """Store the f32 sum of the present pool_rows (ascending, -1 absent) as one bf16 row at dst_base.

    ``tdm_row`` = ``(row_lds, dst_addr)``: the row goes through the wave's LDS row buffer and a TDM store to
    ``dst_addr`` instead of per-lane stores (whole rows of ``warp * 8`` columns only).

    ``bias`` = ``(bias_ptr, tile_to_expert_res, weight_res)`` adds each present row's routing weight
    times its expert's bias row, the ``out + b * p`` Megatron applies to an expert's fc2 output."""
    f32_vec = fx.T.vec(_PVEC, fx.T.f32)
    bf16_vec = fx.T.vec(_PVEC, fx.T.bf16)
    row_bytes = hidden * 2
    cols_per_step = warp * _PVEC
    num_full_chunks = hidden // cols_per_step
    tail_cols = hidden % cols_per_step
    row_resources = [_pool_row_resource(l2_ptr, pool_rows[0], row_bytes)]
    safe_rows, presence = [pool_rows[0]], [True]
    for pool_row in pool_rows[1:]:
        is_present = pool_row >= fx.Int32(0)
        safe_row = arith.select(is_present, pool_row, pool_rows[0])
        row_resources.append(_pool_row_resource(l2_ptr, safe_row, row_bytes, is_present))
        safe_rows.append(safe_row)
        presence.append(is_present)
    bias_terms = []
    if bias is not None:
        bias_ptr, tile_to_expert_res, weight_res = bias
        for safe_row, is_present in zip(safe_rows, presence):
            expert = buffer_load(
                tile_to_expert_res, safe_row // fx.Int32(POOL_BLOCK_M), vec_width=1, dtype=fx.T.i32
            )
            weight = buffer_load(weight_res, safe_row, vec_width=1, dtype=fx.T.f32)
            # an absent row's bias resource is empty too, so its term reads 0
            bias_terms.append(
                (
                    _pool_row_resource(bias_ptr, expert, row_bytes, is_present),
                    _vector.broadcast(f32_vec, weight),
                )
            )

    def accumulate(cols):
        sums = [None] * len(cols)
        for row_res in row_resources:
            # read the same-agent GEMM stage
            cpol = CPOL_DEVICE_STREAM
            values = [
                buffer_load(row_res, col, vec_width=_PVEC, dtype=fx.T.bf16, cache_modifier=cpol)
                for col in cols
            ]
            for i, value in enumerate(values):
                term = fx.arith.extf(f32_vec, value)
                sums[i] = term if sums[i] is None else fx.arith.addf(sums[i], term)
        for bias_res, weight in bias_terms:
            values = [buffer_load(bias_res, col, vec_width=_PVEC, dtype=fx.T.bf16) for col in cols]
            for i, value in enumerate(values):
                sums[i] = fx.arith.addf(sums[i], fx.arith.mulf(fx.arith.extf(f32_vec, value), weight))
        return sums

    # passes bound the loads in flight so the sum stays inside the GEMM's VGPR budget
    loads_per_chunk = len(pool_rows) + len(bias_terms)
    num_passes = max(
        1, min(num_full_chunks, ceildiv(loads_per_chunk * num_full_chunks, _MAX_LOADS_IN_FLIGHT))
    )
    chunks_per_pass = max(1, ceildiv(num_full_chunks, num_passes))
    assert tdm_row is None or not tail_cols, "the TDM row store takes whole rows of warp * 8 columns"
    for first_chunk in range(0, num_full_chunks, chunks_per_pass):
        last_chunk = min(first_chunk + chunks_per_pass, num_full_chunks)
        cols = [fx.Int32(chunk * cols_per_step) + lane_col for chunk in range(first_chunk, last_chunk)]
        for col, row_sum in zip(cols, accumulate(cols)):
            if tdm_row is not None:
                _st_lds_bf16x8(tdm_row[0], col, fx.arith.trunc_f(bf16_vec, row_sum))
            else:
                # publish to a remote agent
                buffer_store(
                    fx.arith.trunc_f(bf16_vec, row_sum),
                    combine_token_res,
                    dst_base + col,
                    cache_modifier=CPOL_SYSTEM_STREAM,
                )
    if tdm_row is not None:
        _finish_row(tdm_row, row_bytes)
    if tail_cols:
        col = fx.Int32(num_full_chunks * cols_per_step) + lane_col
        is_in_tail = lane_col < fx.Int32(tail_cols)
        row_sum = accumulate([arith.select(is_in_tail, col, fx.Int32(hidden - _PVEC))])[0]
        dst = arith.select(is_in_tail, dst_base + col, dropped_base)
        buffer_store(
            fx.arith.trunc_f(bf16_vec, row_sum), combine_token_res, dst, cache_modifier=CPOL_SYSTEM_STREAM
        )


def _wave_sum_f32(value, warp):
    """Butterfly sum of one f32 across the ``warp`` lanes of a wave."""
    value = fx.arith.ArithValue(value)
    distance = 1
    while distance < warp:
        value = value.addf(fx.arith.ArithValue(value.shuffle_xor(distance, warp)))
        distance *= 2
    return value


def _sum_pool_rows_post_norm(
    pool_rows, l2_ptr, combine_token_res, dst_base, lane_col, hidden, post_norm, warp, tdm_row=None
):
    """:func:`_sum_pool_rows` of each present row's post norm with its routing weight, also storing its rstd.

    Each present row ``y`` (bf16) becomes ``round(round(s * rstd) * p)`` with ``s = round(y * (1 + w))`` and
    ``rstd = 1 / sqrt(mean(s * s) + eps)``, the roundings of ``mega_post_expert_norm_kernel``'s forward; the rows
    are summed in f32 in the order the plain fold sums them. ``post_norm`` = ``(norm_weight_res, weight_res,
    rstd_res, rstd_dropped, eps)``: the bf16 norm weight [hidden], the f32 routing weight and the f32 rstd, one per
    pool row, and an rstd index past that resource (a store there is dropped). The present rows are taken one at a
    time, each read once and kept in registers: its sum of squares, then its normalized terms."""
    norm_weight_res, weight_res, rstd_res, rstd_dropped, eps = post_norm
    cols_per_step = warp * _PVEC
    assert hidden % cols_per_step == 0, "the post norm reads whole rows of warp * 8 columns"
    f32_vec = fx.T.vec(_PVEC, fx.T.f32)
    bf16_vec = fx.T.vec(_PVEC, fx.T.bf16)
    f32 = fx.T.f32
    row_bytes = hidden * 2
    cols = [fx.Int32(chunk * cols_per_step) + lane_col for chunk in range(hidden // cols_per_step)]
    one = fx.arith.constant_vector(1.0, f32_vec)
    lane_id = lane_col // fx.Int32(_PVEC)

    def scaled(y, col):
        # s = round(y * (1 + w)), back in f32
        w = fx.arith.extf(f32_vec, buffer_load(norm_weight_res, col, vec_width=_PVEC, dtype=fx.T.bf16))
        return fx.arith.extf(
            f32_vec,
            fx.arith.trunc_f(bf16_vec, fx.arith.mulf(fx.arith.extf(f32_vec, y), fx.arith.addf(one, w))),
        )

    # the f32 sum of the rows' terms, one vector per column chunk, carried across the rows
    sums = [fx.make_rmem_tensor(fx.make_layout(_PVEC, 1), fx.Float32) for _ in cols]

    def add_row(pool_row, first):
        row_res = _pool_row_resource(l2_ptr, pool_row, row_bytes)
        ys = [
            buffer_load(row_res, col, vec_width=_PVEC, dtype=fx.T.bf16, cache_modifier=CPOL_DEVICE_STREAM)
            for col in cols
        ]
        lane_sum = None
        for col, y in zip(cols, ys):
            s = scaled(y, col)
            part = fx.arith.ArithValue(_vector.reduction(f32, _vector.CombiningKind.ADD, fx.arith.mulf(s, s)))
            lane_sum = part if lane_sum is None else lane_sum.addf(part)
        mean = fx.arith.divf(_wave_sum_f32(lane_sum, warp), fx.arith.constant(float(hidden), type=f32))
        # IEEE sqrt and divide (no fast-math), as the Triton norm's sqrt_rn / div_rn
        root = fmath.sqrt(fx.arith.addf(mean, fx.arith.constant(float(eps), type=f32)))
        rstd = fx.arith.divf(fx.arith.constant(1.0, type=f32), root)
        buffer_store(rstd, rstd_res, arith.select(lane_id == fx.Int32(0), pool_row, rstd_dropped))
        rstd_v = _vector.broadcast(f32_vec, rstd)
        weight = _vector.broadcast(f32_vec, buffer_load(weight_res, pool_row, vec_width=1, dtype=f32))
        # n = round(s * rstd), round(n * p), added to the sum in route order
        for col, y, acc in zip(cols, ys, sums):
            n = fx.arith.extf(f32_vec, fx.arith.trunc_f(bf16_vec, fx.arith.mulf(scaled(y, col), rstd_v)))
            term = fx.arith.extf(f32_vec, fx.arith.trunc_f(bf16_vec, fx.arith.mulf(n, weight)))
            fx.memref_store_vec(term if first else fx.arith.addf(fx.memref_load_vec(acc), term), acc)

    # one row at a time, an absent route skipped whole (a warp folds one token, so the branch is
    # warp-uniform); adding an absent row's 0 to the f32 sum would not change it
    def later_row(pool_row):
        return lambda *_: add_row(pool_row, False)

    add_row(pool_rows[0], True)
    for pool_row in pool_rows[1:]:
        emit_if_then(pool_row >= fx.Int32(0), later_row(pool_row))
    for col, acc in zip(cols, sums):
        if tdm_row is not None:
            _st_lds_bf16x8(tdm_row[0], col, fx.arith.trunc_f(bf16_vec, fx.memref_load_vec(acc)))
        else:
            # publish to a remote agent
            buffer_store(
                fx.arith.trunc_f(bf16_vec, fx.memref_load_vec(acc)),
                combine_token_res,
                dst_base + col,
                cache_modifier=CPOL_SYSTEM_STREAM,
            )
    if tdm_row is not None:
        _finish_row(tdm_row, row_bytes)


# rows the workgroup-wide norm backward keeps in flight per pass (their loads overlap; one barrier per pass)
POST_NORM_BWD_ROWS_PER_PASS = 4


class _PostNormBwdRows:
    """The per-row work of :func:`post_norm_bwd_rows`: a few rows per pass over the whole workgroup, each thread 8
    columns per ``block_threads * 8``-column chunk, the passes' row sums combined across the waves through LDS."""

    def __init__(
        self,
        thread_index,
        lds,
        block_threads,
        token_buffer_ptr,
        num_recv,
        pool_row_to_recv_token_res,
        l2_ptr,
        dl2_ptr,
        rstd_res,
        weight_res,
        norm_weight_res,
        grad_gate_ptr,
        hidden,
        has_dw,
    ):
        cols_per_step = block_threads * _PVEC
        self.f32_vec = fx.T.vec(_PVEC, fx.T.f32)
        self.bf16_vec = fx.T.vec(_PVEC, fx.T.bf16)
        self.hidden, self.has_dw, self.num_recv = hidden, has_dw, num_recv
        self.num_waves = block_threads // WAVE
        self.row_bytes = hidden * 2
        self.token_buffer_ptr, self.l2_ptr, self.dl2_ptr = token_buffer_ptr, l2_ptr, dl2_ptr
        self.recv_res, self.rstd_res, self.weight_res = pool_row_to_recv_token_res, rstd_res, weight_res
        self.norm_weight_res, self.grad_gate_ptr = norm_weight_res, grad_gate_ptr
        self.lds = lds
        self.wave = thread_index // fx.Int32(WAVE)
        self.lane = thread_index % fx.Int32(WAVE)
        # columns past the row read 0 and their stores drop: the row resources span exactly one row
        self.cols = [
            fx.Int32(chunk * cols_per_step) + thread_index * fx.Int32(_PVEC)
            for chunk in range(ceildiv(hidden, cols_per_step))
        ]
        self.one = fx.arith.constant_vector(1.0, self.f32_vec)
        self.dw_sums = []
        if has_dw:
            self.dw_sums = [fx.make_rmem_tensor(fx.make_layout(_PVEC, 1), fx.Float32) for _ in self.cols]
            zero = fx.arith.constant_vector(0.0, self.f32_vec)
            for acc in self.dw_sums:
                fx.memref_store_vec(zero, acc)

    def _wp1(self, col):
        # past the row the weight reads 0 (bounded resource)
        w = buffer_load(self.norm_weight_res, col, vec_width=_PVEC, dtype=fx.T.bf16)
        return fx.arith.addf(self.one, fx.arith.extf(self.f32_vec, w))

    def _rounded(self, value):
        return fx.arith.extf(self.f32_vec, fx.arith.trunc_f(self.bf16_vec, value))

    def _workgroup_sums_n(self, it, values):
        """Each value summed over the workgroup: wave sums, lane 0 of each wave into LDS (slots alternating with
        the pass parity, so one barrier per pass suffices), then every thread adds the waves' entries."""
        n = len(values)
        sums = [_wave_sum_f32(v, WAVE) for v in values]
        base = (it % fx.Int32(2)) * fx.Int32(self.num_waves * n) + self.wave * fx.Int32(n)

        def publish(*_):
            for i, v in enumerate(sums):
                st(self.lds, base + fx.Int32(i), v, scope="workgroup", space=3)

        emit_if_then(self.lane == fx.Int32(0), publish)
        fx.gpu.barrier()
        first = (it % fx.Int32(2)) * fx.Int32(self.num_waves * n)
        total = [None] * n
        for w in range(self.num_waves):
            for i in range(n):
                v = ld(self.lds, first + fx.Int32(w * n + i), scope="workgroup", space=3, dtype=fx.T.f32)
                total[i] = v if total[i] is None else fx.arith.ArithValue(total[i]).addf(v)
        return [fx.arith.ArithValue(t) for t in total]

    def rows_pass(self, it, first_row, count):
        """Pass ``it``: rows ``first_row + it * R + j`` (j < R, R = POST_NORM_BWD_ROWS_PER_PASS) that are below
        ``count``; the others get empty resources (no loads, dropped stores)."""
        f32, f32_vec = fx.T.f32, self.f32_vec
        zero = fx.arith.constant(0.0, type=f32)
        R = POST_NORM_BWD_ROWS_PER_PASS
        wp1s = [self._wp1(col) for col in self.cols]
        rows = []
        for j in range(R):
            local = it * fx.Int32(R) + fx.Int32(j)
            valid = local < count
            pool_row = first_row + arith.select(valid, local, fx.Int32(0))
            recv_token = buffer_load(self.recv_res, pool_row, vec_width=1, dtype=fx.T.i32)
            live = valid & (recv_token < fx.Int32(self.num_recv))
            y_res = _pool_row_resource(self.l2_ptr, pool_row, self.row_bytes, live)
            g_res = _pool_row_resource(
                self.token_buffer_ptr, arith.select(live, recv_token, fx.Int32(0)), self.row_bytes, live
            )
            # a padding row's rstd and routing weight are unset: 0 makes its outputs 0
            r = arith.select(live, buffer_load(self.rstd_res, pool_row, vec_width=1, dtype=f32), zero)
            p = arith.select(live, buffer_load(self.weight_res, pool_row, vec_width=1, dtype=f32), zero)
            ys = [
                fx.arith.extf(f32_vec, buffer_load(y_res, col, vec_width=_PVEC, dtype=fx.T.bf16))
                for col in self.cols
            ]
            # dy rows a peer GPU pushed in this launch
            gs = [
                fx.arith.extf(
                    f32_vec,
                    buffer_load(
                        g_res, col, vec_width=_PVEC, dtype=fx.T.bf16, cache_modifier=CPOL_SYSTEM_STREAM
                    ),
                )
                for col in self.cols
            ]
            rows.append(dict(valid=valid, pool_row=pool_row, r=r, p=p, ys=ys, gs=gs))
        partials = []
        for row in rows:
            r_v, p_v = _vector.broadcast(f32_vec, row["r"]), _vector.broadcast(f32_vec, row["p"])
            row["ss"] = [self._rounded(fx.arith.mulf(y, w1)) for y, w1 in zip(row["ys"], wp1s)]
            row["gns"] = [self._rounded(fx.arith.mulf(g, p_v)) for g in row["gs"]]
            dp_t, gs_t = None, None
            for s_, g, gn in zip(row["ss"], row["gs"], row["gns"]):
                n_ = self._rounded(fx.arith.mulf(s_, r_v))
                dp_part = fx.arith.ArithValue(
                    _vector.reduction(f32, _vector.CombiningKind.ADD, fx.arith.mulf(g, n_))
                )
                gs_part = fx.arith.ArithValue(
                    _vector.reduction(f32, _vector.CombiningKind.ADD, fx.arith.mulf(gn, s_))
                )
                dp_t = dp_part if dp_t is None else dp_t.addf(dp_part)
                gs_t = gs_part if gs_t is None else gs_t.addf(gs_part)
            partials += [dp_t, gs_t]
        sums = self._workgroup_sums_n(it, partials)
        for j, row in enumerate(rows):
            dp, gsum = sums[2 * j], sums[2 * j + 1]
            r = row["r"]
            # every thread stores the same grad_gate into a resource bounded to this row (dropped if not valid)
            gg_res = create_buffer_resource_from_addr(
                self.grad_gate_ptr + cast(row["pool_row"], fx.T.i64) * fx.Int64(4),
                num_records_bytes=arith.select(row["valid"], fx.Int32(4), fx.Int32(0)),
            )
            buffer_store(dp, gg_res, fx.Int32(0))
            c = fx.arith.mulf(
                fx.arith.mulf(fx.arith.mulf(r, r), r),
                fx.arith.divf(gsum, fx.arith.constant(float(self.hidden), type=f32)),
            )
            r_v, c_v = _vector.broadcast(f32_vec, r), _vector.broadcast(f32_vec, c)
            dl2_res = _pool_row_resource(self.dl2_ptr, row["pool_row"], self.row_bytes, row["valid"])
            for k, (col, y, s_, gn, w1) in enumerate(zip(self.cols, row["ys"], row["ss"], row["gns"], wp1s)):
                ds = self._rounded(fx.arith.subf(fx.arith.mulf(r_v, gn), fx.arith.mulf(s_, c_v)))
                # read by the dgrad tiles of the same launch, on other CUs
                buffer_store(
                    fx.arith.trunc_f(self.bf16_vec, fx.arith.mulf(ds, w1)),
                    dl2_res,
                    col,
                    cache_modifier=CPOL_DEVICE_STREAM,
                )
                if self.has_dw:
                    acc = self.dw_sums[k]
                    fx.memref_store_vec(fx.arith.addf(fx.memref_load_vec(acc), fx.arith.mulf(ds, y)), acc)

    def store_dw_partial(self, dw_partial_ptr, partial_row, partial_live):
        if not self.has_dw:
            return
        partial_res = create_buffer_resource_from_addr(
            dw_partial_ptr + cast(partial_row, fx.T.i64) * fx.Int64(self.hidden * 4),
            num_records_bytes=arith.select(partial_live, fx.Int32(self.hidden * 4), fx.Int32(0)),
        )
        f32x4 = fx.T.vec(4, fx.T.f32)
        for col, acc in zip(self.cols, self.dw_sums):
            # a buffer store moves at most 128 bits
            v = fx.memref_load_vec(acc)
            for half in range(2):
                part = _vector.extract_strided_slice(f32x4, v, [half * 4], [4], [1])
                buffer_store(part, partial_res, col + fx.Int32(half * 4))


def post_norm_bwd_rows(
    thread_index: fx.Int32,
    lds: ArithValue,
    block_threads: int,
    first_row: fx.Int32,
    num_rows,
    partial_row: fx.Int32,
    token_buffer_ptr: ArithValue,
    num_recv: int,
    pool_row_to_recv_token_res: ArithValue,
    l2_ptr: ArithValue,
    dl2_ptr: ArithValue,
    rstd_res: ArithValue,
    weight_res: ArithValue,
    norm_weight_res: ArithValue,
    grad_gate_ptr: ArithValue,
    dw_partial_ptr: ArithValue,
    hidden: int,
    has_dw: bool,
    partial_live,
):
    """The post norm's backward over pool rows ``[first_row, first_row + num_rows)`` (``mega_post_norm_bwd_kernel``'s
    math and roundings), the whole workgroup on ``POST_NORM_BWD_ROWS_PER_PASS`` rows at a time, once their dy rows
    have landed in the dispatch token buffer. ``lds``: the LDS address of ``2 * waves * 2 * R`` f32 scratch;
    ``grad_gate_ptr``: the f32 routing-weight gradient per pool row.

    Per row, ``y`` its L2 output, ``g`` its dy (token buffer row ``pool_row_to_recv_token``), ``r`` its rstd and
    ``p`` its routing weight: ``grad_gate = sum(g * n)``, and ``dl2 = round(round(r * gn - s * c) * (1 + w))``
    with ``s = round(y * (1 + w))``, ``n = round(s * r)``, ``gn = round(g * p)``, ``c = r^3 * sum(gn * s) / hidden``.
    A padding row (receive index ``num_recv``) reads 0 and writes 0. With ``has_dw`` the workgroup stores its f32
    partial of ``sum(ds * y)`` as row ``partial_row`` of ``dw_partial_ptr`` (summed on the host), unless
    ``partial_live`` is false: a masked tile shares its ``partial_row`` with a real one, whose partial its zeros
    would overwrite. ``num_rows`` may be a runtime count."""
    rows = _PostNormBwdRows(
        thread_index,
        lds,
        block_threads,
        token_buffer_ptr,
        num_recv,
        pool_row_to_recv_token_res,
        l2_ptr,
        dl2_ptr,
        rstd_res,
        weight_res,
        norm_weight_res,
        grad_gate_ptr,
        hidden,
        has_dw,
    )
    count = fx.Int32(num_rows) if isinstance(num_rows, int) else num_rows
    R = POST_NORM_BWD_ROWS_PER_PASS
    emit_for((count + fx.Int32(R - 1)) // fx.Int32(R), lambda it: rows.rows_pass(it, first_row, count))
    rows.store_dw_partial(dw_partial_ptr, partial_row, partial_live)


@ASTRewriter.transform
def combine_bf16_tile(
    sym: SymBuffer,
    workspace: Workspace,
    thread_index: fx.Int32,
    segment_idx: fx.Int32,
    first_fold_row: fx.Int32,
    num_fold_rows: fx.Int32,
    recv_dst_rank_res: ArithValue,
    pool_row_to_route_res: ArithValue,
    pool_row_to_recv_token_res: ArithValue,
    recv_token_to_pool_rows_res: ArithValue,
    l2_ptr: ArithValue,
    epoch: fx.Int64,
    reduce_bank: fx.Int32,
    grad_gate_res: Optional[ArithValue] = None,
    has_grad_gate: bool = False,
    bias: Optional[tuple] = None,
    block_threads: int = _BLOCK_THREADS,
    post_norm: Optional[tuple] = None,
    row_lds: Optional[ArithValue] = None,
):
    """Push each fold row in [first_fold_row, +num_fold_rows) as its recv token's sum to the primary route.

    With ``row_lds`` (the LDS address of one ``hidden``-wide bf16 row buffer per wave) each pushed row is written to
    the wave's buffer and moves to the peer with a TDM store: on gfx1250 a CU copy to a peer GPU is much slower.

    ``l2_ptr`` (i64) is this rank's L2 GEMM output, one row per pool row; only this rank reads it.
    ``bias``: the experts' fc2 bias, see :func:`_sum_pool_rows`. ``post_norm``: each row normalized and weighted
    before the sum, see :func:`_sum_pool_rows_post_norm`."""
    assert bias is None or post_norm is None, "the post norm takes no bias"
    hidden = int(workspace.hidden)
    num_topk = int(workspace.num_topk)
    # A copy warp is one hardware wave: a row's flag goes out after this wave's own stores
    # retire, which on wave32 would not cover a 64-lane warp's other half.
    warp = WAVE
    assert num_topk <= warp, "lane k pushes the grad_gate of pool row k"
    assert block_threads % warp == 0, "a block is a whole number of copy warps"
    num_warps = block_threads // warp
    num_max_routes = int(workspace.num_max_routes)
    row_bytes = hidden * 2
    row_words = hidden // 2
    cols_per_step = warp * _PVEC
    num_full_chunks = hidden // cols_per_step
    tail_cols = hidden % cols_per_step
    warp_id = thread_index // fx.Int32(warp)
    lane_id = thread_index % fx.Int32(warp)
    lane_col = lane_id * fx.Int32(_PVEC)
    dropped_base = fx.Int32(num_max_routes * hidden)
    tdm = row_lds is not None
    assert not tdm or (tail_cols == 0 and bias is None), "the TDM push takes whole rows and no bias"
    wave_row_lds = _readfirstlane_i32(row_lds + warp_id * fx.Int32(row_bytes)) if const_expr(tdm) else None

    dst_rank = buffer_load(recv_dst_rank_res, segment_idx, vec_width=1, dtype=fx.T.i32)
    # hoist workspace-derived values before the dynamic loop (rewriter can't carry Workspace)
    combine_token_addr = sym.map(workspace.get_combine_token_buffer_ptr(), dst_rank)
    reduce_flag_addr = sym.map(workspace.get_reduce_flag_ptr(), dst_rank)
    combine_token_res = create_buffer_resource_from_addr(
        combine_token_addr, num_records_bytes=num_max_routes * row_bytes
    )
    combine_gate_res = (
        create_buffer_resource_from_addr(
            sym.map(workspace.get_combine_gate_ptr(), dst_rank), num_records_bytes=num_max_routes * 4
        )
        if has_grad_gate
        else None
    )

    def push_rows(fold_rows):
        # stage each index level for every row first, so the dependent loads overlap across rows
        recv_tokens = [
            buffer_load(pool_row_to_recv_token_res, fold_row, vec_width=1, dtype=fx.T.i32)
            for fold_row in fold_rows
        ]
        pool_rows_per_row = [
            [
                buffer_load(
                    recv_token_to_pool_rows_res,
                    recv_token * fx.Int32(num_topk) + fx.Int32(k),
                    vec_width=1,
                    dtype=fx.T.i32,
                )
                for k in range_constexpr(num_topk)
            ]
            for recv_token in recv_tokens
        ]
        # a fold row is one wave's, so its pool rows are wave-uniform; left in VGPRs, the sum's
        # row descriptors put each load behind a readfirstlane waterfall that drains loadcnt
        pool_rows_per_row = [
            [_readfirstlane_i32(row) for row in pool_rows] for pool_rows in pool_rows_per_row
        ]
        # pool_rows[0] is the primary route's row; the sum lands in that route's combine row
        dst_routes = [
            buffer_load(pool_row_to_route_res, pool_rows[0], vec_width=1, dtype=fx.T.i32)
            for pool_rows in pool_rows_per_row
        ]
        for u in range_constexpr(len(fold_rows)):
            push_payload(fold_rows[u], pool_rows_per_row[u], dst_routes[u])
        # payload and grad_gate stores retire before the flags that topk_reduce_bf16_tile waits on
        if const_expr(tdm):
            tdm_ops.tensor_wait(0)
        wait_mem_all()
        for u in range_constexpr(len(fold_rows)):
            st(reduce_flag_addr, reduce_bank + dst_routes[u], epoch, scope="sys")

    def push_payload(fold_row, pool_rows, dst_route):
        dst_base = dst_route * fx.Int32(hidden)
        tdm_row = (
            (
                wave_row_lds,
                _uniform_i64(combine_token_addr + cast(dst_route, fx.T.i64) * fx.Int64(row_bytes)),
            )
            if const_expr(tdm)
            else None
        )
        if const_expr(post_norm is not None):
            _sum_pool_rows_post_norm(
                pool_rows, l2_ptr, combine_token_res, dst_base, lane_col, hidden, post_norm, warp, tdm_row
            )
        elif const_expr(bias is not None):
            # a bias term rides the sum, so with one the single-row copy has nothing to offer
            _sum_pool_rows(
                pool_rows, l2_ptr, combine_token_res, dst_base, dropped_base, lane_col, hidden, bias, warp
            )
        else:
            push_rows_sum(fold_row, pool_rows, dst_route, dst_base, tdm_row)
        if const_expr(has_grad_gate):
            # lane k pushes the grad_gate of pool_rows[k] to that row's own route
            lane_pool_row = pool_rows[0]
            for k in range_constexpr(1, num_topk):
                lane_pool_row = arith.select(lane_id == fx.Int32(k), pool_rows[k], lane_pool_row)
            is_gate_lane = (lane_id < fx.Int32(num_topk)) & (lane_pool_row >= fx.Int32(0))
            gate_row = arith.select(is_gate_lane, lane_pool_row, pool_rows[0])
            gate_value = buffer_load(grad_gate_res, gate_row, vec_width=1, dtype=fx.T.f32)
            gate_route = buffer_load(pool_row_to_route_res, gate_row, vec_width=1, dtype=fx.T.i32)
            gate_dst = arith.select(is_gate_lane, gate_route, fx.Int32(num_max_routes))
            buffer_store(gate_value, combine_gate_res, gate_dst, cache_modifier=CPOL_SYSTEM_STREAM)

    def push_rows_sum(fold_row, pool_rows, dst_route, dst_base, tdm_row):
        second_pool_row = pool_rows[1] if num_topk > 1 else fx.Int32(-1)
        if const_expr(tdm):
            if second_pool_row < fx.Int32(0):
                # one route: its L2 row as it is, through the wave's LDS row
                _tdm_send_row(
                    tdm_row[0],
                    _uniform_i64(l2_ptr + cast(fold_row, fx.T.i64) * fx.Int64(row_bytes)),
                    tdm_row[1],
                    row_bytes,
                )
            else:
                _sum_pool_rows(
                    pool_rows,
                    l2_ptr,
                    combine_token_res,
                    dst_base,
                    dropped_base,
                    lane_col,
                    hidden,
                    warp=warp,
                    tdm_row=tdm_row,
                )
        else:
            if second_pool_row < fx.Int32(0):
                copy_warp(
                    combine_token_addr,
                    # i64 row base: fold_row * row_words overflows i32 on large pools
                    l2_ptr + cast(fold_row, fx.T.i64) * fx.Int64(row_bytes),
                    num_full_chunks * cols_per_step * 2,
                    dst_off=dst_route * fx.Int32(row_words),
                    load_cache_modifier=CPOL_DEVICE_STREAM,  # read the same-agent GEMM stage
                    store_cache_modifier=CPOL_SYSTEM_STREAM,  # publish to a remote agent
                    warp=warp,
                )
                if const_expr(tail_cols):
                    col = fx.Int32(num_full_chunks * cols_per_step) + lane_col
                    is_in_tail = lane_col < fx.Int32(tail_cols)
                    fold_row_res = _pool_row_resource(l2_ptr, fold_row, row_bytes)
                    safe_col = arith.select(is_in_tail, col, fx.Int32(hidden - _PVEC))
                    tail_value = buffer_load(
                        fold_row_res,
                        safe_col,
                        vec_width=_PVEC,
                        dtype=fx.T.bf16,
                        cache_modifier=CPOL_DEVICE_STREAM,
                    )
                    dst = arith.select(is_in_tail, dst_base + col, dropped_base)
                    buffer_store(tail_value, combine_token_res, dst, cache_modifier=CPOL_SYSTEM_STREAM)
            else:
                _sum_pool_rows(
                    pool_rows, l2_ptr, combine_token_res, dst_base, dropped_base, lane_col, hidden, warp=warp
                )

    local_count = (num_fold_rows - warp_id + fx.Int32(num_warps - 1)) // fx.Int32(num_warps)
    num_grouped = (local_count // fx.Int32(_ROW_UNROLL)) * fx.Int32(_ROW_UNROLL)
    for i in range(0, num_grouped, _ROW_UNROLL):
        push_rows(
            [
                first_fold_row + warp_id + (i + fx.Int32(u)) * fx.Int32(num_warps)
                for u in range_constexpr(_ROW_UNROLL)
            ]
        )
    for i in range(num_grouped, local_count):
        push_rows([first_fold_row + warp_id + i * fx.Int32(num_warps)])


def _steps(first: int, count: int, end: int) -> list:
    return list(range(first, min(first + count, end)))


@ASTRewriter.transform
def topk_reduce_bf16_tile(
    thread_index: fx.Int32,
    reduce_block_idx: fx.Int32,
    num_reduce_warps: int,
    num_topk: int,
    hidden: int,
    num_experts: int,
    num_experts_per_rank: int,
    num_max_routes: int,
    rank: int,
    combine_token_res: ArithValue,
    output_res: ArithValue,
    topk_indices_res: ArithValue,
    num_tokens_res: ArithValue,
    reduce_flag_base: ArithValue,
    reduce_bank: fx.Int32,
    epoch: fx.Int64,
    combine_gate_res: Optional[ArithValue] = None,
    grad_topk_weights_res: Optional[ArithValue] = None,
    has_grad_gate: bool = False,
    block_threads: int = _BLOCK_THREADS,
    vec_unroll: int = 1,
):
    """Sum each token's primary-route combine rows into its output row once their reduce flags reach epoch.

    ``vec_unroll`` > 1 issues the loads of that many 64-lane column steps before summing any, so
    a warp keeps more of the row in flight; 1 is the one-step-at-a-time loop."""
    f32_vec = fx.T.vec(_PVEC, fx.T.f32)
    bf16_vec = fx.T.vec(_PVEC, fx.T.bf16)
    num_vec_chunks = hidden // _PVEC
    lane_id = thread_index % fx.Int32(_WARP)
    warp_id = thread_index // fx.Int32(_WARP)
    num_tokens = buffer_load(num_tokens_res, fx.Int32(rank), vec_width=1, dtype=fx.T.i32)
    token = reduce_block_idx * fx.Int32(block_threads // _WARP) + warp_id
    # A 64-lane copy warp is two waves; each wave's own first lane waits for the flags
    # (a workgroup barrier would pair with another warp whose token count differs).
    hw_wave = WAVE
    is_wave_leader = thread_index % fx.Int32(hw_wave) == fx.Int32(0)
    while token < num_tokens:
        route_base = token * fx.Int32(num_topk)
        expert_ids = []
        for j in range_constexpr(num_topk):
            expert_id = buffer_load(topk_indices_res, route_base + fx.Int32(j), vec_width=1, dtype=fx.T.i64)
            is_valid = (expert_id >= fx.Int64(0)) & (expert_id < fx.Int64(num_experts))
            expert_ids.append(arith.select(is_valid, cast(expert_id, fx.T.i32), fx.Int32(-1)))
        is_primary = [is_primary_route(expert_ids, j, num_experts_per_rank) for j in range(num_topk)]
        for j in range_constexpr(num_topk):
            if is_primary[j]:
                if is_wave_leader:
                    spin_until_flag_reaches(
                        reduce_flag_base, reduce_bank + route_base + fx.Int32(j), epoch, "sys", rank, "reduce"
                    )
        # a non-primary route points past num_records, so its load reads 0 and moves no bytes
        route_offsets = [
            arith.select(
                is_primary[j],
                (route_base + fx.Int32(j)) * fx.Int32(hidden),
                fx.Int32(num_max_routes * hidden),
            )
            for j in range(num_topk)
        ]
        if const_expr(vec_unroll > 1):
            num_steps = ceildiv(num_vec_chunks, _WARP)
            for first_step in range_constexpr(0, num_steps, vec_unroll):
                vec_ids = [
                    lane_id + fx.Int32(step * _WARP) for step in _steps(first_step, vec_unroll, num_steps)
                ]
                # a lane past the row's last chunk reads chunk 0 and skips its store
                cols = [
                    arith.select(v < fx.Int32(num_vec_chunks), v * fx.Int32(_PVEC), fx.Int32(0))
                    for v in vec_ids
                ]
                values = [
                    [
                        buffer_load(
                            combine_token_res,
                            route_offsets[j] + col,
                            vec_width=_PVEC,
                            dtype=fx.T.bf16,
                            cache_modifier=CPOL_SYSTEM_STREAM,  # system-visible non-temporal read
                        )
                        for j in range_constexpr(num_topk)
                    ]
                    for col in cols
                ]
                for u in range_constexpr(len(vec_ids)):
                    row_sum = fx.arith.extf(f32_vec, values[u][0])
                    for j in range_constexpr(1, num_topk):
                        row_sum = fx.arith.addf(row_sum, fx.arith.extf(f32_vec, values[u][j]))
                    if vec_ids[u] < fx.Int32(num_vec_chunks):
                        buffer_store(
                            fx.arith.trunc_f(bf16_vec, row_sum),
                            output_res,
                            token * fx.Int32(hidden) + cols[u],
                        )
        else:
            vec_idx = lane_id
            while vec_idx < fx.Int32(num_vec_chunks):
                col = vec_idx * fx.Int32(_PVEC)
                row_sum = None
                for j in range_constexpr(num_topk):
                    value = buffer_load(
                        combine_token_res,
                        route_offsets[j] + col,
                        vec_width=_PVEC,
                        dtype=fx.T.bf16,
                        cache_modifier=CPOL_SYSTEM_STREAM,  # system-visible non-temporal read
                    )
                    term = fx.arith.extf(f32_vec, value)
                    row_sum = term if row_sum is None else fx.arith.addf(row_sum, term)
                buffer_store(fx.arith.trunc_f(bf16_vec, row_sum), output_res, token * fx.Int32(hidden) + col)
                vec_idx = vec_idx + fx.Int32(_WARP)
        if const_expr(has_grad_gate):
            # every valid route's dst has a primary route whose flag was awaited above
            for j in range_constexpr(num_topk):
                if lane_id == fx.Int32(0):
                    gate_value = buffer_load(
                        combine_gate_res,
                        route_base + fx.Int32(j),
                        vec_width=1,
                        dtype=fx.T.f32,
                        cache_modifier=CPOL_SYSTEM_STREAM,
                    )
                    is_valid = expert_ids[j] >= fx.Int32(0)
                    gate_value = arith.select(is_valid, gate_value, fx.Float32(0.0))
                    buffer_store(gate_value, grad_topk_weights_res, route_base + fx.Int32(j))
        token = token + fx.Int32(num_reduce_warps)
