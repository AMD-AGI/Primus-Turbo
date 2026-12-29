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

"""In-kernel balance: count, exchange, plan, relabel.

The planner follows ``plan_ref``. Block 0's first wave runs it. Expert order is a rank count
on that wave (larger own count, then smaller id). A move stops when it no longer applies.
The candidate scan and the sums stay uniform. Every other thread waits at ``grid_sync``.
The decisions match the reference bit for bit.
"""

from typing import NamedTuple

import flydsl.compiler as flyc
import flydsl.expr as fx
import torch
from flydsl.expr.primitive import get_dyn_shared
from flydsl.expr.primitive import ptrtoint as _fly_ptrtoint

from primus_turbo.flydsl.mega.balance_config import BalanceConfig
from primus_turbo.flydsl.mega.gfx1250.balance_heap import BalanceHeap
from primus_turbo.flydsl.mega.gfx1250.barrier import grid_sync, xgmi_barrier
from primus_turbo.flydsl.mega.gfx1250.prims import (
    WAVE,
    atomic_add,
    ceildiv,
    ld,
    read_clock,
    st,
    wait_mem_all,
    wave_match_rank,
)
from primus_turbo.flydsl.mega.gfx1250.symm_buffer import Workspace
from primus_turbo.flydsl.utils.buffer_ops import (
    buffer_load,
    buffer_store,
    create_buffer_resource,
    create_buffer_resource_from_addr,
    extract_base_index,
)

_MAX_EXPERTS = 512
_MAX_RANKS = 8
_BLOCK_THREADS = 256


class BalancePush(NamedTuple):
    """Passed to the forward GEMMs. ``w2`` is this rank's own weight; the slots live on ``heap``."""

    is_first: bool
    push_seq: int
    slots: int
    w2: torch.Tensor
    heap: BalanceHeap


class BalanceCall(NamedTuple):
    """One forward's relabel. ``alloc`` is this micro-batch; ``slot_expert`` is the step's."""

    call_seq: int
    phys_topk: torch.Tensor
    alloc: torch.Tensor
    slot_expert: torch.Tensor
    heap: BalanceHeap


def _lds_layout(num_experts: int, num_ranks: int, slots: int) -> dict:
    local = num_experts // num_ranks
    items = {}
    cursor = 0

    def take(name: str, words: int) -> None:
        nonlocal cursor
        items[name] = cursor
        cursor += words

    take("cnt", num_experts)
    take("own", num_experts)
    take("load", num_ranks)
    take("slots", num_ranks * slots)
    take("free", num_ranks)
    take("lent", num_ranks)
    take("hosted", num_experts)
    take("alloc", num_experts * num_ranks)
    take("best_alloc", num_experts * num_ranks)
    take("best_slots", num_ranks * slots)
    take("group", num_ranks)
    take("order_e", local)
    take("order_r", num_ranks)
    take("ok", 1)
    items["words"] = cursor
    return items


def _make_balance_kernel(
    num_tokens,
    num_topk,
    num_experts,
    num_ranks,
    rank,
    slots,
    max_lend,
    min_rows,
    block,
    min_gain_permille,
    replica_cost,
    counts_off,
    alloc0_off,
    slot_off,
    cycles_off,
):
    local = num_experts // num_ranks
    total_pairs = num_tokens * num_topk
    num_blocks = max(1, min((total_pairs + 1023) // 1024, 64))
    block_threads = _BLOCK_THREADS
    routes_per_block = ceildiv(ceildiv(total_pairs, num_blocks), WAVE) * WAVE
    num_route_iters = max(1, ceildiv(routes_per_block, block_threads))
    num_waves = block_threads // WAVE
    lay = _lds_layout(num_experts, num_ranks, slots)
    smem_words = max(lay["words"], 2 * num_experts) + 1
    flag_off = smem_words - 1
    need_open = max(1, min_rows)
    counts_bytes = num_ranks * num_experts * 4
    check_gain = min_gain_permille > 0 or replica_cost > 0
    # Without a threshold a plan is dropped only if it gains nothing: gain * R * 1000 < 1 is gain <= 0.
    gain_floor = 0 if min_gain_permille > 0 else 1

    @flyc.kernel(name="mega_gfx1250_balance_kernel", known_block_size=[block_threads, 1, 1])
    def balance_kernel(
        TOPK,
        HIST,
        BLOCK_COUNTS,
        LPOS,
        SRC_PREFIX,
        ALLOC_OUT,
        SLOT_OUT,
        PHYS,
        IS_FIRST,
        sym_buffer,
    ):
        thread_index = fx.thread_idx.x
        block_index, _, _ = fx.block_idx
        lds_base = fx.as_ir_value(_fly_ptrtoint(get_dyn_shared()))
        # Barrier methods only. BalanceWorkspace does not satisfy the rewriter's Workspace annotation.
        barrier_ws = Workspace(sym_buffer.get_base_ptr(), num_ranks, num_ranks, 1, 1, 0)
        heap_base = sym_buffer.get_base_ptr()
        counts_base = heap_base + fx.Int64(counts_off)
        alloc0_base = heap_base + fx.Int64(alloc0_off)
        slot_base = heap_base + fx.Int64(slot_off)
        cycles_base = heap_base + fx.Int64(cycles_off)

        topk_resource = create_buffer_resource(TOPK, max_size=True)
        hist_resource = create_buffer_resource(HIST, max_size=True)
        hist_base = extract_base_index(HIST, address_space=1)
        block_resource = create_buffer_resource(BLOCK_COUNTS, max_size=True)
        lpos_resource = create_buffer_resource(LPOS, max_size=True)
        prefix_resource = create_buffer_resource(SRC_PREFIX, max_size=True)
        alloc_resource = create_buffer_resource(ALLOC_OUT, max_size=True)
        slot_resource = create_buffer_resource(SLOT_OUT, max_size=True)
        first_resource = create_buffer_resource(IS_FIRST, max_size=True)
        phys_base = extract_base_index(PHYS, address_space=1)
        idx_is_i64 = fx.const_expr(TOPK.element_type.width == 64)

        def load_expert(elem):
            value = buffer_load(topk_resource, elem, vec_width=1, dtype=TOPK.element_type)
            if idx_is_i64:
                value = fx.arith.ArithValue(fx.arith.trunci(fx.T.i32, fx.as_ir_value(value)), signed=True)
            return value

        def lds(off):
            return ld(lds_base, off, scope="workgroup", space=3)

        def lds_set(off, value):
            st(lds_base, off, value, scope="workgroup", space=3)

        def ext_i64(value):
            return fx.arith.ArithValue(fx.arith.extsi(fx.T.i64, fx.as_ir_value(value)), signed=True)

        def trunc_i32(value):
            return fx.arith.ArithValue(fx.arith.trunci(fx.T.i32, fx.as_ir_value(value)), signed=True)

        def wide_div(cum, cnt, tot):
            return trunc_i32((ext_i64(cum) * ext_i64(cnt)) // ext_i64(tot))

        zero_idx = thread_index
        while zero_idx < fx.Int32(num_experts):
            lds_set(zero_idx, fx.Int32(0))
            zero_idx = zero_idx + fx.Int32(block_threads)
        if thread_index == fx.Int32(0):
            lds_set(fx.Int32(flag_off), fx.Int32(0))
        fx.gpu.barrier()

        block_route_begin = block_index * fx.Int32(routes_per_block)
        block_route_end = block_route_begin + fx.Int32(routes_per_block)
        block_route_end = fx.arith.select(
            block_route_end < fx.Int32(total_pairs), block_route_end, fx.Int32(total_pairs)
        )
        route_idx = block_route_begin + thread_index
        while route_idx < block_route_end:
            expert_id = load_expert(route_idx)
            valid = (expert_id >= fx.Int32(0)) & (expert_id < fx.Int32(num_experts))
            if valid:
                atomic_add(lds_base, expert_id, fx.Int32(1), "workgroup", 3)
            route_idx = route_idx + fx.Int32(block_threads)
        fx.gpu.barrier()
        flush_idx = thread_index
        while flush_idx < fx.Int32(num_experts):
            block_count = lds(flush_idx)
            buffer_store(block_count, block_resource, flush_idx * fx.Int32(num_blocks) + block_index)
            if block_count > fx.Int32(0):
                atomic_add(hist_base, flush_idx, block_count, "agent", 1)
            flush_idx = flush_idx + fx.Int32(block_threads)
        grid_sync(barrier_ws, thread_index, block_index, num_blocks, rank, "balance_grid")

        base_idx = thread_index
        while base_idx < fx.Int32(num_experts):
            before = fx.Int32(0)
            for other in range(num_blocks):
                earlier = fx.Int32(other) < block_index
                count_value = buffer_load(
                    block_resource,
                    base_idx * fx.Int32(num_blocks) + fx.Int32(other),
                    vec_width=1,
                    dtype=fx.T.i32,
                )
                before = before + fx.arith.select(earlier, count_value, fx.Int32(0))
            lds_set(fx.Int32(num_experts) + base_idx, before)
            lds_set(base_idx, fx.Int32(0))
            base_idx = base_idx + fx.Int32(block_threads)
        fx.gpu.barrier()
        wave = thread_index // fx.Int32(WAVE)
        route_iter = fx.Int32(0)
        while route_iter < fx.Int32(num_route_iters):
            route_idx = block_route_begin + route_iter * fx.Int32(block_threads) + thread_index
            in_range = route_idx < block_route_end
            expert_id = load_expert(fx.arith.select(in_range, route_idx, fx.Int32(0)))
            is_route = in_range & (expert_id >= fx.Int32(0)) & (expert_id < fx.Int32(num_experts))
            key = fx.arith.select(is_route, expert_id, fx.Int32(-1))
            lane_rank, is_last = wave_match_rank(key)
            local_position = fx.Int32(0)
            for turn in range(num_waves):
                if wave == fx.Int32(turn):
                    counter = lds(fx.arith.select(is_route, key, fx.Int32(0)))
                    local_position = counter + lane_rank
                    if is_last:
                        lds_set(key, local_position + fx.Int32(1))
                fx.gpu.barrier()
            if in_range:
                block_base = lds(fx.Int32(num_experts) + expert_id)
                written = fx.arith.select(is_route, block_base + local_position, fx.Int32(-1))
                buffer_store(written, lpos_resource, route_idx)
            route_iter = route_iter + fx.Int32(1)

        xgmi_barrier(barrier_ws, sym_buffer, rank, num_ranks, thread_index, block_index, True, "balance_xgmi")
        if block_index == fx.Int32(0):
            for peer in range(num_ranks):
                peer_counts = create_buffer_resource_from_addr(
                    sym_buffer.map(counts_base, fx.Int32(peer)),
                    num_records_bytes=counts_bytes,
                )
                push_idx = thread_index
                while push_idx < fx.Int32(num_experts):
                    buffer_store(
                        buffer_load(hist_resource, push_idx, vec_width=1, dtype=fx.T.i32),
                        peer_counts,
                        fx.Int32(rank * num_experts) + push_idx,
                    )
                    push_idx = push_idx + fx.Int32(block_threads)
        wait_mem_all()
        xgmi_barrier(
            barrier_ws, sym_buffer, rank, num_ranks, thread_index, block_index, False, "balance_xgmi"
        )

        def shed(tau):
            for expert_i in range(num_experts):
                owner = expert_i // fx.Int32(local)
                cnt_e = lds(fx.Int32(lay["cnt"]) + expert_i)
                for dest in range(num_ranks):
                    cell = fx.arith.select(fx.Int32(dest) == owner, cnt_e, fx.Int32(0))
                    lds_set(fx.Int32(lay["alloc"]) + expert_i * fx.Int32(num_ranks) + fx.Int32(dest), cell)
                lds_set(fx.Int32(lay["own"]) + expert_i, cnt_e)
                lds_set(fx.Int32(lay["hosted"]) + expert_i, fx.Int32(0))
            for rr in range(num_ranks):
                lds_set(fx.Int32(lay["load"]) + fx.Int32(rr), lds(fx.Int32(lay["group"]) + fx.Int32(rr)))
                lds_set(fx.Int32(lay["free"]) + fx.Int32(rr), fx.Int32(slots))
                lds_set(fx.Int32(lay["lent"]) + fx.Int32(rr), fx.Int32(0))
                lds_set(fx.Int32(lay["order_r"]) + fx.Int32(rr), fx.Int32(rr))
                for ss in range(slots):
                    lds_set(fx.Int32(lay["slots"]) + fx.Int32(rr * slots + ss), fx.Int32(-1))
            for order_i in range(num_ranks):
                best = fx.Int32(order_i)
                for order_j in range(order_i + 1, num_ranks):
                    ra = lds(fx.Int32(lay["order_r"]) + best)
                    rb = lds(fx.Int32(lay["order_r"]) + fx.Int32(order_j))
                    ex_a = lds(fx.Int32(lay["load"]) + ra) - tau
                    ex_b = lds(fx.Int32(lay["load"]) + rb) - tau
                    # Largest excess first, then the smaller rank. Same key as plan_ref.
                    j_better = (ex_b > ex_a) | ((ex_a == ex_b) & (rb < ra))
                    best = fx.arith.select(j_better, fx.Int32(order_j), best)
                left = lds(fx.Int32(lay["order_r"]) + fx.Int32(order_i))
                right = lds(fx.Int32(lay["order_r"]) + best)
                lds_set(fx.Int32(lay["order_r"]) + fx.Int32(order_i), right)
                lds_set(fx.Int32(lay["order_r"]) + best, left)
            active = fx.Int32(1)
            for rank_i in range(num_ranks):
                owner_rank = lds(fx.Int32(lay["order_r"]) + fx.Int32(rank_i))
                exc = lds(fx.Int32(lay["load"]) + owner_rank) - tau
                exc = fx.arith.select(active == fx.Int32(1), exc, fx.Int32(0))
                # One expert per lane. A larger own count, then a smaller id, sorts earlier.
                me = thread_index
                while me < fx.Int32(local):
                    expert = owner_rank * fx.Int32(local) + me
                    own_me = lds(fx.Int32(lay["own"]) + expert)
                    ahead = fx.Int32(0)
                    for other in range(local):
                        other_e = owner_rank * fx.Int32(local) + fx.Int32(other)
                        own_o = lds(fx.Int32(lay["own"]) + other_e)
                        better = (own_o > own_me) | ((own_o == own_me) & (other_e < expert))
                        ahead = ahead + fx.arith.select(better, fx.Int32(1), fx.Int32(0))
                    lds_set(fx.Int32(lay["order_e"]) + ahead, expert)
                    me = me + fx.Int32(WAVE)
                wait_mem_all()
                for exp_i in range(local):
                    expert = lds(fx.Int32(lay["order_e"]) + fx.Int32(exp_i))
                    own_e = lds(fx.Int32(lay["own"]) + expert)
                    move_steps = fx.arith.select(exc > fx.Int32(0), exc, fx.Int32(0))
                    done = fx.Int32(0)
                    step = fx.Int32(0)
                    # plan_ref stops when a move does not apply. A trip of `exc` repeats that no-op.
                    while (step < move_steps) & (done == fx.Int32(0)):
                        go = fx.arith.select(
                            (done == fx.Int32(0)) & (exc > fx.Int32(0)) & (own_e > fx.Int32(0)),
                            fx.Int32(1),
                            fx.Int32(0),
                        )
                        dest = fx.Int32(-1)
                        best_load = fx.Int32(0)
                        have = fx.Int32(0)
                        for cand in range(num_ranks):
                            present = fx.Int32(0)
                            for slot in range(slots):
                                held = lds(fx.Int32(lay["slots"]) + fx.Int32(cand * slots + slot))
                                present = fx.arith.select(held == expert, fx.Int32(1), present)
                            opens_c = present == fx.Int32(0)
                            free_c = lds(fx.Int32(lay["free"]) + fx.Int32(cand))
                            lent_r = lds(fx.Int32(lay["lent"]) + owner_rank)
                            hosted = lds(fx.Int32(lay["hosted"]) + expert)
                            can = (fx.Int32(cand) != owner_rank) & (
                                (present != fx.Int32(0)) | (free_c > fx.Int32(0))
                            )
                            blocked = fx.arith.select(
                                opens_c & (hosted == fx.Int32(0)) & (lent_r >= fx.Int32(max_lend)),
                                fx.Int32(1),
                                fx.Int32(0),
                            )
                            load_c = lds(fx.Int32(lay["load"]) + fx.Int32(cand))
                            extra = fx.arith.select(opens_c, fx.Int32(replica_cost), fx.Int32(0))
                            better = (have == fx.Int32(0)) | (load_c < best_load)
                            take = can & (blocked == fx.Int32(0)) & ((load_c + extra) < tau) & better
                            dest = fx.arith.select(take, fx.Int32(cand), dest)
                            best_load = fx.arith.select(take, load_c, best_load)
                            have = fx.arith.select(take, fx.Int32(1), have)
                        dest = fx.arith.select(go == fx.Int32(1), dest, fx.Int32(-1))
                        dest_safe = fx.arith.select(dest < fx.Int32(0), fx.Int32(0), dest)
                        present_d = fx.Int32(0)
                        for slot in range(slots):
                            held = lds(fx.Int32(lay["slots"]) + dest_safe * fx.Int32(slots) + fx.Int32(slot))
                            present_d = fx.arith.select(held == expert, fx.Int32(1), present_d)
                        opens = (present_d == fx.Int32(0)) & (dest >= fx.Int32(0))
                        load_d = lds(fx.Int32(lay["load"]) + dest_safe)
                        extra = fx.arith.select(opens, fx.Int32(replica_cost), fx.Int32(0))
                        room = tau - load_d - extra
                        need = fx.arith.select(opens, fx.Int32(need_open), fx.Int32(1))
                        delta = fx.arith.select(exc < room, exc, room)
                        delta = fx.arith.select(delta < own_e, delta, own_e)
                        short = delta < need
                        bumped = fx.arith.select(need < room, need, room)
                        bumped = fx.arith.select(bumped < own_e, bumped, own_e)
                        delta = fx.arith.select(short, bumped, delta)
                        if block > 1:
                            aligned = delta - (delta % fx.Int32(block))
                            delta = fx.arith.select(delta < own_e, aligned, delta)
                        apply = (go == fx.Int32(1)) & (dest >= fx.Int32(0)) & (delta >= need)
                        written = fx.Int32(0)
                        for slot in range(slots):
                            cur = lds(fx.Int32(lay["slots"]) + dest_safe * fx.Int32(slots) + fx.Int32(slot))
                            do_slot = apply & opens & (written == fx.Int32(0)) & (cur == fx.Int32(-1))
                            lds_set(
                                fx.Int32(lay["slots"]) + dest_safe * fx.Int32(slots) + fx.Int32(slot),
                                fx.arith.select(do_slot, expert, cur),
                            )
                            written = fx.arith.select(do_slot, fx.Int32(1), written)
                        first_open = lds(fx.Int32(lay["hosted"]) + expert) == fx.Int32(0)
                        do_open = apply & opens
                        lds_set(
                            fx.Int32(lay["hosted"]) + expert,
                            fx.arith.select(
                                do_open & first_open, fx.Int32(1), lds(fx.Int32(lay["hosted"]) + expert)
                            ),
                        )
                        lds_set(
                            fx.Int32(lay["lent"]) + owner_rank,
                            lds(fx.Int32(lay["lent"]) + owner_rank)
                            + fx.arith.select(do_open & first_open, fx.Int32(1), fx.Int32(0)),
                        )
                        lds_set(
                            fx.Int32(lay["free"]) + dest_safe,
                            lds(fx.Int32(lay["free"]) + dest_safe)
                            - fx.arith.select(do_open, fx.Int32(1), fx.Int32(0)),
                        )
                        add_cost = fx.arith.select(do_open, fx.Int32(replica_cost), fx.Int32(0))
                        add_rows = fx.arith.select(apply, delta, fx.Int32(0))
                        lds_set(fx.Int32(lay["load"]) + dest_safe, load_d + add_cost + add_rows)
                        lds_set(
                            fx.Int32(lay["load"]) + owner_rank,
                            lds(fx.Int32(lay["load"]) + owner_rank) - add_rows,
                        )
                        new_own = own_e - add_rows
                        lds_set(fx.Int32(lay["own"]) + expert, new_own)
                        owner = expert // fx.Int32(local)
                        lds_set(fx.Int32(lay["alloc"]) + expert * fx.Int32(num_ranks) + owner, new_own)
                        prev = lds(fx.Int32(lay["alloc"]) + expert * fx.Int32(num_ranks) + dest_safe)
                        lds_set(
                            fx.Int32(lay["alloc"]) + expert * fx.Int32(num_ranks) + dest_safe,
                            prev + add_rows,
                        )
                        exc = exc - add_rows
                        own_e = new_own
                        done = fx.arith.select(apply, done, fx.Int32(1))
                        step = step + fx.Int32(1)
                active = fx.arith.select((active == fx.Int32(1)) & (exc > fx.Int32(0)), fx.Int32(0), active)
            lds_set(fx.Int32(lay["ok"]), active)

        def keep_best():
            for word in range(num_experts * num_ranks):
                src = lds(fx.Int32(lay["alloc"]) + fx.Int32(word))
                dst = lds(fx.Int32(lay["best_alloc"]) + fx.Int32(word))
                lds_set(
                    fx.Int32(lay["best_alloc"]) + fx.Int32(word),
                    fx.arith.select(lds(fx.Int32(lay["ok"])) == fx.Int32(1), src, dst),
                )
            for word in range(num_ranks * slots):
                src = lds(fx.Int32(lay["slots"]) + fx.Int32(word))
                dst = lds(fx.Int32(lay["best_slots"]) + fx.Int32(word))
                lds_set(
                    fx.Int32(lay["best_slots"]) + fx.Int32(word),
                    fx.arith.select(lds(fx.Int32(lay["ok"])) == fx.Int32(1), src, dst),
                )

        if block_index == fx.Int32(0):
            if thread_index < fx.Int32(WAVE):
                clock_start = read_clock()
                for expert_i in range(num_experts):
                    total = fx.Int32(0)
                    prefix = fx.Int32(0)
                    for src in range(num_ranks):
                        got = ld(counts_base, fx.Int32(src * num_experts) + expert_i, scope="sys")
                        total = total + got
                        prefix = prefix + fx.arith.select(fx.Int32(src) < fx.Int32(rank), got, fx.Int32(0))
                    lds_set(fx.Int32(lay["cnt"]) + expert_i, total)
                    buffer_store(prefix, prefix_resource, expert_i)
                for rr in range(num_ranks):
                    group_rows = fx.Int32(0)
                    for owned in range(local):
                        group_rows = group_rows + lds(
                            fx.Int32(lay["cnt"]) + fx.Int32(rr * local) + fx.Int32(owned)
                        )
                    lds_set(fx.Int32(lay["group"]) + fx.Int32(rr), group_rows)
                is_first = buffer_load(first_resource, fx.Int32(0), vec_width=1, dtype=fx.T.i32)
                if is_first != fx.Int32(0):
                    hi = fx.Int32(0)
                    total_rows = fx.Int32(0)
                    for rr in range(num_ranks):
                        group_rows = lds(fx.Int32(lay["group"]) + fx.Int32(rr))
                        total_rows = total_rows + group_rows
                        hi = fx.arith.select(group_rows > hi, group_rows, hi)
                    lo = (total_rows + fx.Int32(num_ranks - 1)) // fx.Int32(num_ranks)
                    for expert_i in range(num_experts):
                        owner = expert_i // fx.Int32(local)
                        cnt_e = lds(fx.Int32(lay["cnt"]) + expert_i)
                        for dest in range(num_ranks):
                            cell = fx.arith.select(fx.Int32(dest) == owner, cnt_e, fx.Int32(0))
                            lds_set(
                                fx.Int32(lay["best_alloc"]) + expert_i * fx.Int32(num_ranks) + fx.Int32(dest),
                                cell,
                            )
                    for word in range(num_ranks * slots):
                        lds_set(fx.Int32(lay["best_slots"]) + fx.Int32(word), fx.Int32(-1))
                    shed(hi)
                    keep_best()
                    # At most 40 probes: each one halves an i32 gap, and a probe past lo == hi is skipped.
                    for _probe in range(40):
                        if lo < hi:
                            mid = (lo + hi) // fx.Int32(2)
                            shed(mid)
                            succeeded = lds(fx.Int32(lay["ok"])) == fx.Int32(1)
                            lo = fx.arith.select(succeeded, lo, mid + fx.Int32(1))
                            hi = fx.arith.select(succeeded, mid, hi)
                            keep_best()
                    if check_gain:
                        raw = lds(fx.Int32(lay["group"]))
                        for rr in range(1, num_ranks):
                            group_rows = lds(fx.Int32(lay["group"]) + fx.Int32(rr))
                            raw = fx.arith.select(group_rows > raw, group_rows, raw)
                        cost_max = fx.Int32(0)
                        for rr in range(num_ranks):
                            rows = fx.Int32(0)
                            for expert_i in range(num_experts):
                                rows = rows + lds(
                                    fx.Int32(lay["best_alloc"])
                                    + expert_i * fx.Int32(num_ranks)
                                    + fx.Int32(rr)
                                )
                            replicas = fx.Int32(0)
                            for ss in range(slots):
                                held = lds(fx.Int32(lay["best_slots"]) + fx.Int32(rr * slots + ss))
                                replicas = replicas + fx.arith.select(
                                    held >= fx.Int32(0), fx.Int32(1), fx.Int32(0)
                                )
                            cost = rows + fx.Int32(replica_cost) * replicas
                            cost_max = fx.arith.select(
                                (fx.Int32(rr) == fx.Int32(0)) | (cost > cost_max), cost, cost_max
                            )
                        gain = raw - cost_max
                        # One expression: the rewriter turns every ``if`` into a branch function, so a name set
                        # inside one is not visible after it. gain_floor makes the 0 case ``gain <= 0``.
                        abandon = (ext_i64(gain) * fx.Int64(num_ranks) * fx.Int64(1000)) < (
                            fx.Int64(min_gain_permille) * ext_i64(total_rows) + fx.Int64(gain_floor)
                        )
                        if abandon:
                            for expert_i in range(num_experts):
                                owner = expert_i // fx.Int32(local)
                                cnt_e = lds(fx.Int32(lay["cnt"]) + expert_i)
                                for dest in range(num_ranks):
                                    cell = fx.arith.select(fx.Int32(dest) == owner, cnt_e, fx.Int32(0))
                                    lds_set(
                                        fx.Int32(lay["best_alloc"])
                                        + expert_i * fx.Int32(num_ranks)
                                        + fx.Int32(dest),
                                        cell,
                                    )
                            for word in range(num_ranks * slots):
                                lds_set(fx.Int32(lay["best_slots"]) + fx.Int32(word), fx.Int32(-1))
                    for expert_i in range(num_experts):
                        for dest in range(num_ranks):
                            cell = lds(
                                fx.Int32(lay["best_alloc"]) + expert_i * fx.Int32(num_ranks) + fx.Int32(dest)
                            )
                            st(
                                alloc0_base,
                                expert_i * fx.Int32(num_ranks) + fx.Int32(dest),
                                cell,
                                scope="agent",
                            )
                            buffer_store(
                                cell, alloc_resource, expert_i * fx.Int32(num_ranks) + fx.Int32(dest)
                            )
                    for rr in range(num_ranks):
                        for ss in range(slots):
                            held = lds(fx.Int32(lay["best_slots"]) + fx.Int32(rr * slots + ss))
                            st(slot_base, fx.Int32(rr * slots + ss), held, scope="agent")
                            buffer_store(held, slot_resource, fx.Int32(rr * slots + ss))
                else:
                    for expert_i in range(num_experts):
                        cnt_e = lds(fx.Int32(lay["cnt"]) + expert_i)
                        total0 = fx.Int32(0)
                        for dest in range(num_ranks):
                            total0 = total0 + ld(
                                alloc0_base, expert_i * fx.Int32(num_ranks) + fx.Int32(dest), scope="agent"
                            )
                        cum = fx.Int32(0)
                        prev = fx.Int32(0)
                        owner = expert_i // fx.Int32(local)
                        for dest in range(num_ranks):
                            share = ld(
                                alloc0_base, expert_i * fx.Int32(num_ranks) + fx.Int32(dest), scope="agent"
                            )
                            cum = cum + share
                            safe_tot = fx.arith.select(total0 == fx.Int32(0), fx.Int32(1), total0)
                            bound = fx.arith.select(
                                fx.Int32(dest) == fx.Int32(num_ranks - 1),
                                cnt_e,
                                wide_div(cum, cnt_e, safe_tot),
                            )
                            split_cell = bound - prev
                            owner_cell = fx.arith.select(fx.Int32(dest) == owner, cnt_e, fx.Int32(0))
                            use_owner = total0 == fx.Int32(0)
                            use_copy = (total0 != fx.Int32(0)) & (cnt_e == total0)
                            cell = fx.arith.select(
                                use_owner, owner_cell, fx.arith.select(use_copy, share, split_cell)
                            )
                            buffer_store(
                                cell, alloc_resource, expert_i * fx.Int32(num_ranks) + fx.Int32(dest)
                            )
                            prev = bound
                    for rr in range(num_ranks):
                        for ss in range(slots):
                            held = ld(slot_base, fx.Int32(rr * slots + ss), scope="agent")
                            buffer_store(held, slot_resource, fx.Int32(rr * slots + ss))
                clock_end = read_clock()
                st(cycles_base, fx.Int64(0), clock_end - clock_start, scope="agent")
        # The other threads of block 0, and every other block, wait here. The plan has no barrier.
        grid_sync(barrier_ws, thread_index, block_index, num_blocks, rank, "balance_grid")

        route_idx = block_route_begin + thread_index
        while route_idx < block_route_end:
            expert_id = load_expert(route_idx)
            valid = (expert_id >= fx.Int32(0)) & (expert_id < fx.Int32(num_experts))
            expert = fx.arith.select(valid, expert_id, fx.Int32(0))
            ordinal = buffer_load(prefix_resource, expert, vec_width=1, dtype=fx.T.i32) + buffer_load(
                lpos_resource, route_idx, vec_width=1, dtype=fx.T.i32
            )
            owner = expert // fx.Int32(local)
            cursor = fx.Int32(0)
            dest_rank = fx.Int32(-1)
            owner_rows = buffer_load(
                alloc_resource, expert * fx.Int32(num_ranks) + owner, vec_width=1, dtype=fx.T.i32
            )
            take_owner = valid & (ordinal < cursor + owner_rows)
            dest_rank = fx.arith.select(take_owner, owner, dest_rank)
            cursor = cursor + owner_rows
            for dest in range(num_ranks):
                rows = buffer_load(
                    alloc_resource, expert * fx.Int32(num_ranks) + fx.Int32(dest), vec_width=1, dtype=fx.T.i32
                )
                is_helper = fx.Int32(dest) != owner
                take = valid & is_helper & (dest_rank < fx.Int32(0)) & (ordinal < cursor + rows)
                dest_rank = fx.arith.select(take, fx.Int32(dest), dest_rank)
                cursor = cursor + fx.arith.select(is_helper, rows, fx.Int32(0))
            dest_safe = fx.arith.select(dest_rank < fx.Int32(0), fx.Int32(0), dest_rank)
            found = fx.Int32(0)
            slot_id = fx.Int32(0)
            for slot in range(slots):
                held = buffer_load(
                    slot_resource, dest_safe * fx.Int32(slots) + fx.Int32(slot), vec_width=1, dtype=fx.T.i32
                )
                hit = (found == fx.Int32(0)) & (held == expert)
                slot_id = fx.arith.select(hit, fx.Int32(slot), slot_id)
                found = fx.arith.select(hit, fx.Int32(1), found)
            width = fx.Int32(local + slots)
            owner_phys = dest_rank * width + (expert % fx.Int32(local))
            helper_phys = dest_rank * width + fx.Int32(local) + slot_id
            phys = fx.arith.select(dest_rank == owner, owner_phys, helper_phys)
            phys = fx.arith.select(valid & (dest_rank >= fx.Int32(0)), phys, fx.Int32(-1))
            st(phys_base, route_idx, ext_i64(phys), scope="agent")
            route_idx = route_idx + fx.Int32(block_threads)

    return balance_kernel, num_blocks, block_threads, smem_words * 4


@flyc.jit
def _compiled_balance(
    topk_flat,
    hist,
    block_counts,
    lpos,
    src_prefix,
    alloc_out,
    slot_out,
    phys_flat,
    is_first,
    sym_buffer,
    num_tokens: fx.Constexpr[int],
    num_topk: fx.Constexpr[int],
    num_experts: fx.Constexpr[int],
    num_ranks: fx.Constexpr[int],
    rank: fx.Constexpr[int],
    slots: fx.Constexpr[int],
    max_lend: fx.Constexpr[int],
    min_rows: fx.Constexpr[int],
    block: fx.Constexpr[int],
    min_gain_permille: fx.Constexpr[int],
    replica_cost: fx.Constexpr[int],
    counts_off: fx.Constexpr[int],
    alloc0_off: fx.Constexpr[int],
    slot_off: fx.Constexpr[int],
    cycles_off: fx.Constexpr[int],
    stream: fx.Stream,
):
    kernel, num_blocks, block_threads, smem = _make_balance_kernel(
        num_tokens,
        num_topk,
        num_experts,
        num_ranks,
        rank,
        slots,
        max_lend,
        min_rows,
        block,
        min_gain_permille,
        replica_cost,
        counts_off,
        alloc0_off,
        slot_off,
        cycles_off,
    )
    kernel(
        topk_flat,
        hist,
        block_counts,
        lpos,
        src_prefix,
        alloc_out,
        slot_out,
        phys_flat,
        is_first,
        sym_buffer,
    ).launch(grid=(num_blocks, 1, 1), block=(block_threads, 1, 1), stream=stream, smem=smem)


def run_balance(
    topk_idx, group, cfg: BalanceConfig, heap: BalanceHeap, is_first: bool, push_seq: int
) -> BalanceCall:
    """Count, plan or resplit, and relabel this rank's routes. ``push_seq`` is the slot ticket."""
    if push_seq < 0:
        raise ValueError(f"balance: push_seq {push_seq} must be >= 0")
    if topk_idx.ndim != 2 or topk_idx.dtype not in (torch.int32, torch.int64):
        raise ValueError(
            f"balance: topk_idx must be [T, K] int32 or int64, got {tuple(topk_idx.shape)} {topk_idx.dtype}"
        )
    if cfg.layer != heap.layer or cfg.slots != heap.slots:
        raise ValueError(
            f"balance: config layer {cfg.layer} slots {cfg.slots} does not match the heap "
            f"layer {heap.layer} slots {heap.slots}"
        )
    num_ranks = heap.num_ranks
    num_experts = heap.num_experts
    if group.size() != num_ranks or heap.rank != group.rank():
        raise ValueError("balance: the heap was built for a different group")
    if num_experts > _MAX_EXPERTS or num_ranks > _MAX_RANKS or num_experts % num_ranks != 0:
        raise ValueError(f"balance: E={num_experts} R={num_ranks} is outside the planner's LDS bound")
    if topk_idx.device != heap.buffer.device:
        raise ValueError("balance: topk_idx is not on the heap's device")
    torch.cuda.set_device(topk_idx.device)
    num_tokens, num_topk = topk_idx.shape
    num_blocks = max(1, min((num_tokens * num_topk + 1023) // 1024, 64))
    dev = topk_idx.device
    hist = torch.zeros(num_experts, dtype=torch.int32, device=dev)
    block_counts = torch.empty(num_experts * num_blocks, dtype=torch.int32, device=dev)
    lpos = torch.empty(num_tokens * num_topk, dtype=torch.int32, device=dev)
    src_prefix = torch.empty(num_experts, dtype=torch.int32, device=dev)
    alloc = torch.empty(num_experts, num_ranks, dtype=torch.int32, device=dev)
    slot_out = torch.empty(num_ranks, max(cfg.slots, 1), dtype=torch.int32, device=dev)
    phys = torch.empty(num_tokens, num_topk, dtype=torch.int64, device=dev)
    first = heap.first_flag(is_first)
    lay = heap.layout
    # Enter together on the heap's first call, so the first compile does not leave one rank spinning in the
    # kernel's XGMI barrier. Later calls need no host barrier or sync: the kernel's own XGMI barriers order the
    # count exchange against the peers' previous call, and nothing on the host reads the plan.
    warmup = heap.call_seq == 0
    if warmup:
        heap.group.barrier()
    _compiled_balance(
        topk_idx.contiguous().view(-1),
        hist,
        block_counts,
        lpos,
        src_prefix,
        alloc.view(-1),
        slot_out.view(-1),
        phys.view(-1),
        first,
        heap.get_sym_buffer(),
        num_tokens=int(num_tokens),
        num_topk=int(num_topk),
        num_experts=int(num_experts),
        num_ranks=int(num_ranks),
        rank=int(heap.rank),
        slots=int(cfg.slots),
        max_lend=int(cfg.max_lend),
        min_rows=int(cfg.min_rows),
        block=int(cfg.block),
        min_gain_permille=int(cfg.min_gain_permille),
        replica_cost=int(cfg.replica_cost),
        counts_off=int(lay.counts),
        alloc0_off=int(lay.alloc0),
        slot_off=int(lay.slot_expert),
        cycles_off=int(lay.plan_cycles),
        stream=torch.cuda.current_stream(dev),
    )
    if warmup:
        torch.cuda.synchronize()
    heap.call_seq += 1
    slots_view = slot_out[:, : cfg.slots]
    return BalanceCall(heap.call_seq, phys, alloc, slots_view, heap)
