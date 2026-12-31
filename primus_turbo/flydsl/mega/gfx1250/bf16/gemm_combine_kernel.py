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

"""Mega MoE fused L2 GEMM + combine for gfx1250: ``out[t] = sum over t's routes of act[p] @ w2[e(p)].T``.

The three roles of the gfx950 ``grouped_gemm_combine_bf16_kernel``, in one launch:

* **GEMM** -- one ``tile_m x tile_n`` tile of the pool, ``l2[pool block] = act @ w2[e].T``, stored
  at device scope into a local staging buffer; once all its waves' stores retire, the workgroup
  bumps the pool block's combine flag.
* **combine** -- takes 16-fold-row chunks in pool order from a counter, waits for the pool blocks
  a chunk depends on, sums each recv token's rows on this rank and pushes the sum to the source
  rank's combine buffer (``combine_bf16_tile``).
* **reduce** -- run by the combine workgroups once no chunk is left: takes token groups from a
  second counter, waits for each token's primary-route rows to land and sums them into ``out``
  (``topk_reduce_bf16_tile``); it also tops up the flags of the pool blocks this call left empty. The last
  workgroup through it tells every peer, whose next launch's combine waits for that before it pushes.

``COMBINE_ONLY`` (``combine_only_gfx1250``) is the combine and the reduce over an L2 output computed
elsewhere: the GEMM role is compiled out and every workgroup combines.

Workgroup order: the GEMM tiles, then the tail combine workgroups (one per CU; they start as the
GEMM drains), so nothing that spins can keep a GEMM tile from a CU. ``num_lead_combine`` > 0 moves
that many combine workgroups to after ``lead_gemm_percent`` of the tiles, to push while the GEMM
runs; on MI455X they slow the GEMM by more than their early push saves, so the default has none. The GEMM tile is reached by every workgroup in straight-line code before the
role branches and is masked with ``live`` elsewhere -- no dynamic branch covers the TDM pipeline.
"""

from __future__ import annotations

import functools

import flydsl.compiler as flyc
import flydsl.expr as fx
import torch
from flydsl.expr import arith, const_expr, rocdl
from flydsl.expr.typing import Constexpr, T

import primus_turbo.common.envs as envs
from primus_turbo.flydsl.grouped_gemm.grouped_gemm_bf16_kernel_gfx1250 import (
    _as_ptr,
    _i32_table,
    _require_gfx1250,
)
from primus_turbo.flydsl.mega.gfx1250.bf16.gemm_nt_tile import (
    EB,
    GFX1250_LDS_BYTES,
    NUM_BUFFERS,
    WAVE,
    nt_gemm_tile,
    resolve_lds_cosched,
    tile_geometry,
    xcd_band_tile,
)
from primus_turbo.flydsl.mega.gfx1250.dispatch_prologue_kernel import DispatchHandle
from primus_turbo.flydsl.mega.gfx1250.ep_intranode import (
    combine_bf16_tile,
    spin_until_flag_reaches,
    spin_until_ticket,
    topk_reduce_bf16_tile,
)
from primus_turbo.flydsl.mega.gfx1250.prims import (
    CPOL_DEVICE_STREAM,
    _segments,
    atomic_add,
    cast,
    ld,
    st,
    wait_mem_all,
)
from primus_turbo.flydsl.mega.gfx1250.symm_buffer import (
    BLOCK_M,
    EPOCH_SLOT_WORDS,
    EPOCH_SLOTS,
    TOKEN_DTYPE,
    Workspace,
    get_symm_buffer_for_mega_moe,
)
from primus_turbo.flydsl.utils.buffer_ops import create_buffer_resource_from_addr

_COMBINE_TDM = envs.PRIMUS_TURBO_MEGA_COMBINE_TDM
# GEMM tiles each XCD takes per XCD round (the grouped GEMM's xcd_band).
_XCD_BAND = 16

# fold rows per combine work item: two rows for each wave of the default 8-wave workgroup
_FOLD_CHUNK_ROWS = 16
# reduce work item: this many workgroup-sized token groups per counter take
_REDUCE_GROUPS_PER_TAKE = 4


def _addr(p):
    return fx.Int64(fx.ptrtoint(p))


@flyc.jit
def _launch_gemm_combine_nt(
    arg_out: fx.Pointer,
    arg_act: fx.Pointer,
    arg_w: fx.Pointer,
    arg_l2: fx.Pointer,
    arg_tile_to_expert: fx.Pointer,
    arg_num_tile_blocks: fx.Pointer,
    arg_recv_dst_rank: fx.Pointer,
    arg_recv_start_row: fx.Pointer,
    arg_recv_fold_count: fx.Pointer,
    arg_pool_row_to_route: fx.Pointer,
    arg_pool_row_to_recv_token: fx.Pointer,
    arg_recv_token_to_pool_rows: fx.Pointer,
    arg_topk_idx: fx.Pointer,
    arg_num_tokens_per_rank: fx.Pointer,
    arg_parity: fx.Pointer,
    arg_combine_expected: fx.Pointer,
    arg_reduce_expected: fx.Pointer,
    arg_epoch: fx.Pointer,
    arg_chunk_counter: fx.Pointer,
    arg_grad_gate: fx.Pointer,
    arg_grad_topk_weights: fx.Pointer,
    arg_bias: fx.Pointer,
    arg_bias_scale: fx.Pointer,
    arg_norm_weight: fx.Pointer,
    arg_route_weight: fx.Pointer,
    arg_rstd: fx.Pointer,
    sym_buffer,
    stream: fx.Stream,
    grid_size: fx.Int32,
    # Weight segments 1..3 (see `_segments`): first expert, and the byte offset added to that
    # expert's slab. Runtime so that a new segment address does not compile a new kernel.
    seg_first1: fx.Int32,
    seg_first2: fx.Int32,
    seg_first3: fx.Int32,
    seg_delta1: fx.Int64,
    seg_delta2: fx.Int64,
    seg_delta3: fx.Int64,
    # Slot-weight ticket. Runtime so a new heap does not compile a new kernel. Unused when BALANCE
    # is false.
    arg_push_seq: fx.Int64,
    arg_w2_ready: fx.Pointer,
    arg_timeouts: fx.Pointer,
    N: Constexpr[int],
    K: Constexpr[int],
    MAX_TILES: Constexpr[int],
    N_BLOCKS_N: Constexpr[int],
    NUM_LEAD_COMBINE: Constexpr[int],
    NUM_TAIL_COMBINE: Constexpr[int],
    LEAD_GEMM_PERCENT: Constexpr[int],
    NUM_RANKS: Constexpr[int],
    RANK: Constexpr[int],
    NUM_EXPERTS: Constexpr[int],
    NUM_MAX_TOKENS_PER_RANK: Constexpr[int],
    NUM_TOPK: Constexpr[int],
    tile_m: Constexpr[int],
    tile_n: Constexpr[int],
    tile_k: Constexpr[int],
    m_warp: Constexpr[int],
    n_warp: Constexpr[int],
    HAS_GRAD_GATE: Constexpr[bool],
    B_NN: Constexpr[bool],
    HAS_BIAS: Constexpr[bool],
    issue_first: Constexpr[int],
    wmma_b2b: Constexpr[int],
    lds_cosched: Constexpr[int],
    COMBINE_ONLY: Constexpr[bool],
    # 1 = one weight tensor; the segment arguments above are then never read.
    n_segs: Constexpr[int],
    BALANCE: Constexpr[bool],
    SLOTS: Constexpr[int],
    HAS_POST_NORM: Constexpr[bool] = False,
    POST_NORM_EPS: Constexpr[float] = 0.0,
    COMBINE_TDM: Constexpr[bool] = False,
    XCD_BAND: Constexpr[int] = 0,
):
    block = m_warp * n_warp * WAVE
    # COMBINE_ONLY: the L2 output comes in through ``arg_l2``, computed elsewhere (the MXFP8 Mega's grouped
    # GEMM); every workgroup combines, and the LDS holds only the combine's chunk table
    arena_bytes = (NUM_EXPERTS + 3) * 4 if COMBINE_ONLY else tile_geometry(tile_m, tile_n, tile_k, B_NN)[3]
    # the combine workgroups' TDM row buffers (one hidden-wide bf16 row per wave) after their chunk counters
    row_lds_offset = ((NUM_EXPERTS + 3) * 4 + 255) // 256 * 256
    if COMBINE_TDM:
        arena_bytes = max(arena_bytes, row_lds_offset + m_warp * n_warp * N * EB)
    if arena_bytes > GFX1250_LDS_BYTES:
        raise ValueError(f"LDS arena {arena_bytes} B exceeds {GFX1250_LDS_BYTES} B")
    NUM_COMBINE = NUM_LEAD_COMBINE + NUM_TAIL_COMBINE
    num_experts_per_rank = NUM_EXPERTS // NUM_RANKS
    assert NUM_RANKS <= block - WAVE, "a lane past the first wave per peer waits for its reduce-done flag"

    @flyc.kernel(name="mega_gfx1250_combine_epoch_bump", known_block_size=[64, 1, 1])
    def epoch_bump(
        arg_parity: fx.Pointer,
        arg_combine_expected: fx.Pointer,
        arg_reduce_expected: fx.Pointer,
        arg_epoch: fx.Pointer,
        arg_chunk_counter: fx.Pointer,
    ):
        """Flip the parity; the new bank expects N_BLOCKS_N more per pool block and one more per route.

        Also rearms the combine, reduce and reduce-done counters for this launch, and copies the epoch, with the
        previous launch's reduce epoch (the other bank's), into every workgroup's slot."""
        tid = fx.Int32(fx.thread_idx.x)
        parity_addr = _addr(arg_parity)
        combine_addr, reduce_addr = _addr(arg_combine_expected), _addr(arg_reduce_expected)
        new_parity = ld(parity_addr, fx.Int32(0), dtype=fx.T.i64) ^ fx.Int64(1)
        bank = cast(new_parity, fx.T.i32)
        new_combine = ld(combine_addr, bank, dtype=fx.T.i64) + fx.Int64(N_BLOCKS_N)
        new_reduce = ld(reduce_addr, bank, dtype=fx.T.i64) + fx.Int64(1)
        prev_reduce = ld(reduce_addr, fx.Int32(1) - bank, dtype=fx.T.i64)
        fx.gpu.barrier()  # every lane read the old epoch before lane 0 replaces it
        if tid == fx.Int32(0):
            st(_addr(arg_chunk_counter), fx.Int32(0), fx.Int32(0))
            st(_addr(arg_chunk_counter), fx.Int32(1), fx.Int32(0))
            st(_addr(arg_chunk_counter), fx.Int32(2), fx.Int32(0))
            st(parity_addr, fx.Int32(0), new_parity)
            st(combine_addr, bank, new_combine)
            st(reduce_addr, bank, new_reduce)
        slot = tid
        while slot < fx.Int32(EPOCH_SLOTS):
            st(_addr(arg_epoch), slot * fx.Int32(EPOCH_SLOT_WORDS), new_parity)
            st(_addr(arg_epoch), slot * fx.Int32(EPOCH_SLOT_WORDS) + fx.Int32(1), new_combine)
            st(_addr(arg_epoch), slot * fx.Int32(EPOCH_SLOT_WORDS) + fx.Int32(2), new_reduce)
            st(_addr(arg_epoch), slot * fx.Int32(EPOCH_SLOT_WORDS) + fx.Int32(3), prev_reduce)
            slot = slot + fx.Int32(64)

    @flyc.kernel(name="gemm_combine_nt", known_block_size=[block, 1, 1])
    def gemm_combine_nt(
        arg_out: fx.Pointer,
        arg_act: fx.Pointer,
        arg_w: fx.Pointer,
        arg_l2: fx.Pointer,
        arg_tile_to_expert: fx.Pointer,
        arg_num_tile_blocks: fx.Pointer,
        arg_recv_dst_rank: fx.Pointer,
        arg_recv_start_row: fx.Pointer,
        arg_recv_fold_count: fx.Pointer,
        arg_pool_row_to_route: fx.Pointer,
        arg_pool_row_to_recv_token: fx.Pointer,
        arg_recv_token_to_pool_rows: fx.Pointer,
        arg_topk_idx: fx.Pointer,
        arg_num_tokens_per_rank: fx.Pointer,
        arg_parity: fx.Pointer,
        arg_combine_expected: fx.Pointer,
        arg_reduce_expected: fx.Pointer,
        arg_epoch: fx.Pointer,
        arg_chunk_counter: fx.Pointer,
        arg_grad_gate: fx.Pointer,
        arg_grad_topk_weights: fx.Pointer,
        arg_bias: fx.Pointer,
        arg_bias_scale: fx.Pointer,
        arg_norm_weight: fx.Pointer,
        arg_route_weight: fx.Pointer,
        arg_rstd: fx.Pointer,
        sym_buffer,
        seg_first1: fx.Int32,
        seg_first2: fx.Int32,
        seg_first3: fx.Int32,
        seg_delta1: fx.Int64,
        seg_delta2: fx.Int64,
        seg_delta3: fx.Int64,
        arg_push_seq: fx.Int64,
        arg_w2_ready: fx.Pointer,
        arg_timeouts: fx.Pointer,
    ):
        if const_expr(wmma_b2b):
            rocdl.disable_xdl_arb_stall()
        arena = fx.SharedAllocator(static=False)
        arena.allocate(arena_bytes)
        base_ptr = arena.base_ptr
        tid = fx.thread_idx.x
        bid = fx.Int32(fx.block_idx.x)

        # token pools are N wide (the model hidden); hoist everything workspace-derived above
        # the branches (the rewriter can't carry Workspace)
        workspace = Workspace(
            sym_buffer.get_base_ptr(),
            NUM_RANKS,
            NUM_EXPERTS,
            NUM_MAX_TOKENS_PER_RANK,
            NUM_TOPK,
            N,
            token_dtype=TOKEN_DTYPE,
        )
        num_max_routes = int(workspace.num_max_routes)
        combine_flag_base = workspace.get_combine_flag_ptr()
        reduce_flag_base = workspace.get_reduce_flag_ptr()
        combine_done_base = workspace.get_combine_done_ptr()
        combine_token_res = create_buffer_resource_from_addr(
            workspace.get_combine_token_buffer_ptr(), num_records_bytes=num_max_routes * N * EB
        )
        combine_gate_res = (
            create_buffer_resource_from_addr(
                workspace.get_combine_gate_ptr(), num_records_bytes=num_max_routes * 4
            )
            if HAS_GRAD_GATE
            else None
        )
        # this launch's epoch, already bumped, from this workgroup's own slot
        epoch_slot = _addr(arg_epoch) + fx.Int64(bid % fx.Int32(EPOCH_SLOTS)) * fx.Int64(EPOCH_SLOT_WORDS * 8)
        parity = cast(ld(epoch_slot, fx.Int32(0), dtype=fx.T.i64), fx.T.i32)
        combine_bank = parity * fx.Int32(MAX_TILES)
        reduce_bank = parity * fx.Int32(num_max_routes)
        expected_combine = ld(epoch_slot, fx.Int32(1), dtype=fx.T.i64)
        expected_reduce = ld(epoch_slot, fx.Int32(2), dtype=fx.T.i64)
        prev_reduce = ld(epoch_slot, fx.Int32(3), dtype=fx.T.i64)
        l2_base = _addr(fx.recast_iter(fx.Int8, arg_l2))

        num_tiles_m = rocdl.readfirstlane(T.i32, _i32_table(arg_num_tile_blocks)[fx.Int32(0)])
        if const_expr(COMBINE_ONLY):
            # no GEMM tile: no combine waits, and the flags of every pool block topped up
            num_tiles_m = fx.Int32(0)
        combine_start = num_tiles_m * fx.Int32(N_BLOCKS_N * LEAD_GEMM_PERCENT // 100)
        tail_combine_start = num_tiles_m * fx.Int32(N_BLOCKS_N) + fx.Int32(NUM_LEAD_COMBINE)
        is_lead_combine = (bid >= combine_start) & (bid < combine_start + fx.Int32(NUM_LEAD_COMBINE))
        is_combine = is_lead_combine | (bid >= tail_combine_start)
        # the combine workgroups also run the reduce, numbered lead first
        combine_idx = arith.select(
            is_lead_combine, bid - combine_start, bid - tail_combine_start + fx.Int32(NUM_LEAD_COMBINE)
        )
        gemm_block_idx = arith.select(bid < combine_start, bid, bid - fx.Int32(NUM_LEAD_COMBINE))

        # ---- GEMM role: straight-line for every workgroup, masked by `live` ----
        is_gemm = arith.select(is_combine, fx.Int32(0), fx.Int32(1)) == fx.Int32(1)
        live = is_gemm & (gemm_block_idx < num_tiles_m * fx.Int32(N_BLOCKS_N))
        gemm_block_idx = live.select(gemm_block_idx, fx.Int32(0))
        gemm_block_idx = xcd_band_tile(gemm_block_idx, num_tiles_m * fx.Int32(N_BLOCKS_N), XCD_BAND)
        block_m = rocdl.readfirstlane(T.i32, gemm_block_idx // fx.Int32(N_BLOCKS_N))
        block_n = rocdl.readfirstlane(T.i32, gemm_block_idx % fx.Int32(N_BLOCKS_N))
        expert = rocdl.readfirstlane(T.i32, _i32_table(arg_tile_to_expert)[block_m])
        expert = live.select(expert, fx.Int32(0))
        if const_expr(BALANCE):
            # Slot tiles wait for this generation's W2. A masked tile, or a real expert, waits for 0.
            owned = num_experts_per_rank - SLOTS
            if fx.Int32(tid) == fx.Int32(0):
                is_slot = live & (expert >= fx.Int32(owned))
                spin_until_ticket(
                    _addr(arg_w2_ready),
                    fx.arith.select(is_slot, expert - fx.Int32(owned), fx.Int32(0)),
                    fx.arith.select(is_slot, arg_push_seq, fx.Int64(0)),
                    "sys",
                    RANK,
                    "w2_ready",
                    1,
                    _addr(arg_timeouts),
                )
            fx.gpu.barrier()
        # Byte offset of the expert's weight slab from `arg_w`; the expert is workgroup-uniform, so
        # the segment pick stays scalar.
        w_slab = fx.Int64(expert) * fx.Int64(N * K * EB)
        if const_expr(n_segs > 1):
            delta = (expert >= seg_first1).select(seg_delta1, fx.Int64(0))
            if const_expr(n_segs > 2):
                delta = (expert >= seg_first2).select(seg_delta2, delta)
            if const_expr(n_segs > 3):
                delta = (expert >= seg_first3).select(seg_delta3, delta)
            w_slab = w_slab + delta
        blk_n = block_n * fx.Int32(tile_n)
        m_row = block_m * fx.Int32(tile_m)
        if const_expr(not COMBINE_ONLY):
            nt_gemm_tile(
                base_ptr,
                gA_base=fx.recast_iter(fx.Int8, arg_act),
                lda=K,
                a_row0=m_row,
                a_rows=fx.Int32(0),
                row_idx_table=_i32_table(arg_tile_to_expert),
                row_idx_base=fx.Int32(0),
                gB_base=fx.recast_iter(fx.Int8, arg_w),
                ldb=N if B_NN else K,
                b_slab=w_slab,
                blk_n=blk_n,
                c_addr=l2_base + (fx.Int64(m_row) * fx.Int64(N) + fx.Int64(blk_n)) * fx.Int64(EB),
                ldc=N,
                m_rows=fx.Int32(tile_m),
                n_valid=fx.Int32(N) - blk_n,
                i32_k=fx.Int32(K),
                live=live,
                tile_m=tile_m,
                tile_n=tile_n,
                tile_k=tile_k,
                m_warp=m_warp,
                n_warp=n_warp,
                gather=False,
                c_cache_modifier=CPOL_DEVICE_STREAM,  # read by combine workgroups on other CUs
                b_nn=B_NN,
                issue_first=bool(issue_first),
                lds_cosched=bool(lds_cosched),
                i32_n=fx.Int32(N),
            )
            # every wave's C stores retire before the flag; two rendezvous, which LLVM would fold
            wait_mem_all()
            fx.gpu.barrier()
            wait_mem_all()
            fx.gpu.barrier()
            if live:
                if fx.Int32(tid) == fx.Int32(0):
                    atomic_add(combine_flag_base, combine_bank + block_m, fx.Int64(1))

        if is_combine:
            # Work items are _FOLD_CHUNK_ROWS-row chunks of the fold rows of all segments, in pool
            # order, taken from one counter: a segment can hold most of the fold rows (a token's
            # fold row sits in its highest local expert's segment), and the lead workgroups, if
            # any, get the early chunks while the tail ones, which start once the GEMM has drained,
            # take what is left. LDS: [0] the taken chunk, [2 + s] segment s's first
            # chunk, [2 + NUM_EXPERTS] the chunk count.
            lds = _addr(base_ptr)
            seg = fx.Int32(tid)
            while seg < fx.Int32(NUM_EXPERTS):
                fold_count = _i32_table(arg_recv_fold_count)[seg]
                num_chunks = (fold_count + fx.Int32(_FOLD_CHUNK_ROWS - 1)) // fx.Int32(_FOLD_CHUNK_ROWS)
                st(lds, fx.Int32(2) + seg, num_chunks, scope="workgroup", space=3)
                seg = seg + fx.Int32(block)
            fx.gpu.barrier()
            if fx.Int32(tid) == fx.Int32(0):
                running = fx.Int32(0)
                for s_idx in range(fx.Int32(NUM_EXPERTS)):
                    num_chunks = ld(lds, fx.Int32(2) + s_idx, scope="workgroup", space=3)
                    st(lds, fx.Int32(2) + s_idx, running, scope="workgroup", space=3)
                    running = running + num_chunks
                st(lds, fx.Int32(2 + NUM_EXPERTS), running, scope="workgroup", space=3)
                taken = atomic_add(_addr(arg_chunk_counter), fx.Int32(0), fx.Int32(1))
                st(lds, fx.Int32(0), taken, scope="workgroup", space=3)
            # The combine buffers are single: a peer may still be reducing the previous launch out of the rows
            # this one overwrites (nothing orders two combine launches across ranks), so no push before every peer
            # has finished that reduce. One lane per peer, beside thread 0's counter round trip.
            peer = fx.Int32(tid) - fx.Int32(block - NUM_RANKS)
            if peer >= fx.Int32(0):
                spin_until_flag_reaches(
                    combine_done_base,
                    (fx.Int32(1) - parity) * fx.Int32(NUM_RANKS) + peer,
                    prev_reduce,
                    "sys",
                    RANK,
                    "combine_done",
                )
            fx.gpu.barrier()
            total_chunks = rocdl.readfirstlane(
                T.i32, ld(lds, fx.Int32(2 + NUM_EXPERTS), scope="workgroup", space=3)
            )
            chunk = rocdl.readfirstlane(T.i32, ld(lds, fx.Int32(0), scope="workgroup", space=3))
            # every pool block below next_tile_m is already confirmed, so each is polled once
            next_tile_m = fx.Int32(0)
            segment_idx = fx.Int32(0)
            while chunk < total_chunks:
                # taken chunks only grow, so the segment cursor only moves forward
                while ld(lds, fx.Int32(3) + segment_idx, scope="workgroup", space=3) <= chunk:
                    segment_idx = segment_idx + fx.Int32(1)
                segment_idx = rocdl.readfirstlane(T.i32, segment_idx)
                first_chunk = ld(lds, fx.Int32(2) + segment_idx, scope="workgroup", space=3)
                start_row = rocdl.readfirstlane(T.i32, _i32_table(arg_recv_start_row)[segment_idx])
                fold_count = rocdl.readfirstlane(T.i32, _i32_table(arg_recv_fold_count)[segment_idx])
                part_offset = (chunk - first_chunk) * fx.Int32(_FOLD_CHUNK_ROWS)
                num_part_rows = arith.select(
                    fold_count - part_offset < fx.Int32(_FOLD_CHUNK_ROWS),
                    fold_count - part_offset,
                    fx.Int32(_FOLD_CHUNK_ROWS),
                )
                # a fold row's other pool rows lie in lower blocks, so wait for the whole prefix
                last_tile_m = (start_row + part_offset + num_part_rows - fx.Int32(1)) // fx.Int32(BLOCK_M)
                if fx.Int32(tid) == fx.Int32(0):
                    if const_expr(not COMBINE_ONLY):
                        polled_tile_m = next_tile_m
                        while polled_tile_m <= last_tile_m:
                            spin_until_flag_reaches(
                                combine_flag_base,
                                combine_bank + polled_tile_m,
                                expected_combine,
                                "agent",
                                RANK,
                                "combine",
                            )
                            polled_tile_m = polled_tile_m + fx.Int32(1)
                    # take the next chunk now, so its counter round trip overlaps this one's push
                    taken = atomic_add(_addr(arg_chunk_counter), fx.Int32(0), fx.Int32(1))
                    st(lds, fx.Int32(1), taken, scope="workgroup", space=3)
                next_tile_m = arith.select(last_tile_m < next_tile_m, next_tile_m, last_tile_m + fx.Int32(1))
                wait_mem_all()
                fx.gpu.barrier()
                combine_bf16_tile(
                    sym_buffer,
                    workspace,
                    thread_index=tid,
                    segment_idx=segment_idx,
                    first_fold_row=start_row + part_offset,
                    num_fold_rows=num_part_rows,
                    recv_dst_rank_res=create_buffer_resource_from_addr(_addr(arg_recv_dst_rank)),
                    pool_row_to_route_res=create_buffer_resource_from_addr(_addr(arg_pool_row_to_route)),
                    pool_row_to_recv_token_res=create_buffer_resource_from_addr(
                        _addr(arg_pool_row_to_recv_token)
                    ),
                    recv_token_to_pool_rows_res=create_buffer_resource_from_addr(
                        _addr(arg_recv_token_to_pool_rows)
                    ),
                    l2_ptr=l2_base,
                    epoch=expected_reduce,
                    reduce_bank=reduce_bank,
                    grad_gate_res=(
                        create_buffer_resource_from_addr(_addr(arg_grad_gate)) if HAS_GRAD_GATE else None
                    ),
                    has_grad_gate=HAS_GRAD_GATE,
                    bias=(
                        (
                            _addr(arg_bias),
                            create_buffer_resource_from_addr(_addr(arg_tile_to_expert)),
                            create_buffer_resource_from_addr(_addr(arg_bias_scale)),
                        )
                        if HAS_BIAS
                        else None
                    ),
                    block_threads=block,
                    row_lds=cast(lds, T.i32) + fx.Int32(row_lds_offset) if const_expr(COMBINE_TDM) else None,
                    post_norm=(
                        (
                            create_buffer_resource_from_addr(
                                _addr(arg_norm_weight), num_records_bytes=N * EB
                            ),
                            create_buffer_resource_from_addr(_addr(arg_route_weight)),
                            create_buffer_resource_from_addr(
                                _addr(arg_rstd), num_records_bytes=MAX_TILES * BLOCK_M * 4
                            ),
                            fx.Int32(MAX_TILES * BLOCK_M),
                            POST_NORM_EPS,
                        )
                        if HAS_POST_NORM
                        else None
                    ),
                )
                chunk = rocdl.readfirstlane(T.i32, ld(lds, fx.Int32(1), scope="workgroup", space=3))
                fx.gpu.barrier()  # every wave has the chunk before thread 0 takes the next one

            # ---- reduce: every chunk is taken by a running workgroup, so the flags waited on come ----
            # pool blocks this call left empty still have to reach the never-reset expected
            num_empty_tiles_m = fx.Int32(MAX_TILES) - num_tiles_m
            num_local_empty_tiles_m = (
                num_empty_tiles_m - combine_idx + fx.Int32(NUM_COMBINE - 1)
            ) // fx.Int32(NUM_COMBINE)
            for empty_iter in range(num_local_empty_tiles_m):
                empty_tile_m = num_tiles_m + combine_idx + empty_iter * fx.Int32(NUM_COMBINE)
                if fx.Int32(tid) == fx.Int32(0):
                    atomic_add(combine_flag_base, combine_bank + empty_tile_m, fx.Int64(N_BLOCKS_N))
            # tokens are taken from a counter too: the workgroups do not all become resident at
            # once (blocks are spread over the XCDs unevenly), and a late one must not hold a
            # static share of the tokens
            group_tokens = block // 64
            take_tokens = _REDUCE_GROUPS_PER_TAKE * group_tokens
            num_tokens = rocdl.readfirstlane(T.i32, _i32_table(arg_num_tokens_per_rank)[fx.Int32(RANK)])
            if fx.Int32(tid) == fx.Int32(0):
                taken = atomic_add(_addr(arg_chunk_counter), fx.Int32(1), fx.Int32(1))
                st(lds, fx.Int32(0), taken, scope="workgroup", space=3)
            fx.gpu.barrier()
            take = rocdl.readfirstlane(T.i32, ld(lds, fx.Int32(0), scope="workgroup", space=3))
            while take * fx.Int32(take_tokens) < num_tokens:
                if fx.Int32(tid) == fx.Int32(0):
                    taken = atomic_add(_addr(arg_chunk_counter), fx.Int32(1), fx.Int32(1))
                    st(lds, fx.Int32(1), taken, scope="workgroup", space=3)
                for group in range(fx.Int32(_REDUCE_GROUPS_PER_TAKE)):
                    topk_reduce_bf16_tile(
                        thread_index=tid,
                        reduce_block_idx=take * fx.Int32(_REDUCE_GROUPS_PER_TAKE) + group,
                        num_reduce_warps=NUM_MAX_TOKENS_PER_RANK,  # one token per warp per group
                        num_topk=NUM_TOPK,
                        hidden=N,
                        num_experts=NUM_EXPERTS,
                        num_experts_per_rank=num_experts_per_rank,
                        num_max_routes=num_max_routes,
                        rank=RANK,
                        combine_token_res=combine_token_res,
                        output_res=create_buffer_resource_from_addr(_addr(arg_out)),
                        topk_indices_res=create_buffer_resource_from_addr(_addr(arg_topk_idx)),
                        num_tokens_res=create_buffer_resource_from_addr(_addr(arg_num_tokens_per_rank)),
                        reduce_flag_base=reduce_flag_base,
                        reduce_bank=reduce_bank,
                        epoch=expected_reduce,
                        combine_gate_res=combine_gate_res,
                        grad_topk_weights_res=(
                            create_buffer_resource_from_addr(_addr(arg_grad_topk_weights))
                            if HAS_GRAD_GATE
                            else None
                        ),
                        has_grad_gate=HAS_GRAD_GATE,
                        block_threads=block,
                        vec_unroll=4,
                    )
                fx.gpu.barrier()
                take = rocdl.readfirstlane(T.i32, ld(lds, fx.Int32(1), scope="workgroup", space=3))
                fx.gpu.barrier()  # every wave has the take before thread 0 takes the next one

            # past the loop's barrier every wave has stored what its combine buffer reads returned; the last
            # workgroup tells every peer, one lane each, that this rank's reduce of the launch is done
            if fx.Int32(tid) == fx.Int32(0):
                num_done = atomic_add(_addr(arg_chunk_counter), fx.Int32(2), fx.Int32(1))
                st(lds, fx.Int32(0), num_done, scope="workgroup", space=3)
            fx.gpu.barrier()
            is_last = ld(lds, fx.Int32(0), scope="workgroup", space=3) == fx.Int32(NUM_COMBINE - 1)
            if is_last & (fx.Int32(tid) < fx.Int32(NUM_RANKS)):
                st(
                    sym_buffer.map(combine_done_base, fx.Int32(tid)),
                    parity * fx.Int32(NUM_RANKS) + fx.Int32(RANK),
                    expected_reduce,
                    scope="sys",
                )

    epoch_bump(arg_parity, arg_combine_expected, arg_reduce_expected, arg_epoch, arg_chunk_counter).launch(
        grid=(1, 1, 1), block=(64, 1, 1), stream=stream
    )
    gemm_combine_nt(
        arg_out,
        arg_act,
        arg_w,
        arg_l2,
        arg_tile_to_expert,
        arg_num_tile_blocks,
        arg_recv_dst_rank,
        arg_recv_start_row,
        arg_recv_fold_count,
        arg_pool_row_to_route,
        arg_pool_row_to_recv_token,
        arg_recv_token_to_pool_rows,
        arg_topk_idx,
        arg_num_tokens_per_rank,
        arg_parity,
        arg_combine_expected,
        arg_reduce_expected,
        arg_epoch,
        arg_chunk_counter,
        arg_grad_gate,
        arg_grad_topk_weights,
        arg_bias,
        arg_bias_scale,
        arg_norm_weight,
        arg_route_weight,
        arg_rstd,
        sym_buffer,
        seg_first1,
        seg_first2,
        seg_first3,
        seg_delta1,
        seg_delta2,
        seg_delta3,
        arg_push_seq,
        arg_w2_ready,
        arg_timeouts,
    ).launch(grid=(grid_size, 1, 1), block=(block, 1, 1), stream=stream)


_launch_gemm_combine_nt.compile_hints["llvm_options"] = {"amdgpu-expert-scheduling-mode": True}

_COMPILED: dict = {}


@functools.lru_cache(maxsize=None)
def _chunk_counter(device: torch.device) -> torch.Tensor:
    """The combine chunk, reduce token and reduce-done counters; the launch's epoch bump rearms them."""
    return torch.zeros(3, dtype=torch.int32, device=device)


_CONSTEXPR0 = 38


def gemm_combine_nt_gfx1250(
    act: torch.Tensor,
    w2: torch.Tensor | None,
    handle: DispatchHandle,
    topk_idx: torch.Tensor,
    *,
    num_lead_combine: int = 0,
    num_tail_combine: int = 0,
    lead_gemm_percent: int = 25,
    tile_m: int = 256,
    tile_n: int = 256,
    tile_k: int = 0,
    m_warp: int = 4,
    n_warp: int = 2,
    grad_gate: torch.Tensor | None = None,
    b_nn: bool = False,
    bias: torch.Tensor | None = None,
    bias_scale: torch.Tensor | None = None,
    issue_first: int = 1,
    wmma_b2b: int | None = None,
    lds_cosched: int = -1,
    post_norm: tuple | None = None,
    balance=None,
):
    """``act`` [pool rows, K] (pool order, as the L1 + activation left it) -> ``[tokens, N]`` combined,
    ``tokens = topk_idx.shape[0]``.

    With ``grad_gate`` (f32, one per pool row) each row's value also travels to its route and the
    call returns ``(out, grad_topk_weights [tokens, topk])``, the backward's gate gradient.

    ``out[t]`` is the sum of ``act[p] @ w2[e(p)].T`` over the pool rows ``p`` of every route of
    this rank's token ``t``, on whichever rank holds them. No routing weight is applied here.
    ``w2`` is ``[experts, N, K]``, or ``[experts, K, N]`` with ``b_nn`` (``act[p] @ w2[e(p)]``), or a
    sequence of up to ``MAX_SEGMENTS`` such tensors holding consecutive experts (``_segments``), e.g.
    this rank's own experts and its replica slots; not with ``bias``.
    ``bias`` [experts, N] adds ``bias[e(p)] * bias_scale[p]`` to every pool row before the sum,
    ``bias_scale`` being the rows' f32 routing weight. ``tile_k`` 0 is 128 when it divides K, else 64.
    ``issue_first`` issues each k-tile's prefetch at the top of the previous one, ``lds_cosched``
    interleaves the fragment reads with the matrix ops (``nt_gemm_tile``; -1: wherever the tile and
    ``issue_first`` allow it) and ``wmma_b2b`` turns the WMMA arbitration stall off (None: on for NT,
    off with ``b_nn``).

    ``w2`` None (``combine_only_gfx1250``): ``act`` is the L2 output already, ``[pool rows, N]`` computed
    elsewhere, and the launch is the combine and the reduce alone.

    ``post_norm`` = ``(norm_weight [N] bf16, route_weight [pool rows] f32, eps)``: every pool row is normalized
    and scaled by its routing weight before the sum (Muse Spark's post-expert norm, see
    ``ep_intranode._sum_pool_rows_post_norm``); the call returns ``(out, l2, rstd)``, the L2 output and the
    per-pool-row f32 rstd the norm's backward reads (padding rows' rstd unset)."""
    if wmma_b2b is None:
        wmma_b2b = 0 if b_nn else 1
    lds_cosched = resolve_lds_cosched(lds_cosched, issue_first, tile_m, tile_n, m_warp, n_warp)
    _require_gfx1250(act.device)
    symm = get_symm_buffer_for_mega_moe()
    combine_only = w2 is None
    if combine_only:
        assert not b_nn and bias is None and num_lead_combine == 0, "the combine-only launch has no GEMM"
        # only the GEMM's shape is read: an identity-shaped w2
        experts, hidden = int(symm.num_experts) // int(symm.num_ranks), act.shape[1]
        w2 = act.new_empty(hidden).as_strided((experts, hidden, hidden), (0, 0, 1))
    segs = [w2] if isinstance(w2, torch.Tensor) else list(w2)
    w2, G, seg_args, n_segs = _segments(w2, "gemm_combine_nt_gfx1250", "weight")
    _, N, K = w2.shape
    if b_nn:
        K, N = N, K
        assert N >= tile_n, "an NN block backs its B read off into the row, so N >= tile_n"
    rows = act.shape[0]
    tile_k = tile_k or (128 if K % 128 == 0 else 64)
    assert act.dtype == w2.dtype == torch.bfloat16 and act.is_contiguous()
    assert combine_only or all(s.is_contiguous() for s in segs)
    assert n_segs == 1 or bias is None, "the bias is one [experts, N] tensor: no weight segments with it"
    assert act.shape[1] == K and N == int(symm.hidden), "w2's output dim is the model hidden"
    assert rows == handle.pool_row_to_route.numel(), "act holds the rows dispatched to this rank"
    assert tile_m == BLOCK_M, "a GEMM tile is one Mega pool block"
    assert K % tile_k == 0 and K // tile_k >= NUM_BUFFERS, "K must be a whole number of >= 2 k-tiles"
    assert topk_idx.dim() == 2 and topk_idx.shape[1] == int(symm.num_topk)
    num_tokens = topk_idx.shape[0]
    # the reduce walks num_max_tokens_per_rank tokens; the rows past this call's read as unrouted
    max_tokens = int(symm.num_max_tokens_per_rank)
    topk_flat = torch.full((max_tokens, topk_idx.shape[1]), -1, dtype=torch.int64, device=act.device)
    topk_flat[:num_tokens] = topk_idx
    num_ranks = int(symm.num_ranks)
    assert int(symm.num_experts) // num_ranks == G, "w2 holds this rank's experts"
    num_cu = torch.cuda.get_device_properties(act.device).multi_processor_count
    # lead combine workgroups spin on GEMM tiles, so they must leave CUs for the GEMM to finish
    assert 0 <= num_lead_combine < num_cu
    num_tail_combine = num_tail_combine or num_cu - num_lead_combine
    out = torch.empty(int(symm.num_max_tokens_per_rank), N, dtype=torch.bfloat16, device=act.device)
    has_grad_gate = grad_gate is not None
    if has_grad_gate:
        assert grad_gate.dtype == torch.float32 and grad_gate.numel() == rows, (
            "one f32 gate grad per pool row"
        )
        grad_gate = grad_gate.contiguous()
        grad_topk_weights = torch.empty(int(symm.num_max_routes), dtype=torch.float32, device=act.device)
    has_bias = bias is not None
    if has_bias:
        assert bias.dtype == torch.bfloat16 and tuple(bias.shape) == (G, N), f"bias must be bf16 [{G}, {N}]"
        assert bias_scale is not None and bias_scale.dtype == torch.float32 and bias_scale.numel() == rows
        bias, bias_scale = bias.contiguous(), bias_scale.contiguous()
    has_post_norm = post_norm is not None
    if has_post_norm:
        norm_weight, route_weight, post_norm_eps = post_norm
        assert not (has_bias or has_grad_gate or b_nn), "the post norm is a forward-only, bias-free combine"
        assert norm_weight.dtype == torch.bfloat16 and norm_weight.shape == (N,), (
            f"norm_weight must be bf16 [{N}]"
        )
        assert route_weight.dtype == torch.float32 and route_weight.numel() >= rows, (
            "one f32 weight per pool row"
        )
        assert N % 256 == 0, "the post norm reads whole rows of 256 columns"
        norm_weight, route_weight = norm_weight.contiguous(), route_weight.contiguous()
        rstd = torch.empty(int(symm.num_max_pool_tokens), dtype=torch.float32, device=act.device)
    # local stage of the L2 output: only this rank's combine workgroups read it
    l2 = act if combine_only else torch.empty(rows, N, dtype=torch.bfloat16, device=act.device)
    if balance is not None and combine_only:
        raise ValueError("balance: a combine-only launch has no GEMM to wait on slot weights")
    if balance is None:
        bal_on, bal_slots, bal_seq = False, 0, 0
        bal_ready = bal_time = out
    else:
        views = balance.heap.views()
        bal_on, bal_slots, bal_seq = True, int(balance.slots), int(balance.push_seq)
        # the NT forward reads W2, the NN dgrad reads W1
        bal_ready, bal_time = views["w1_ready" if b_nn else "w2_ready"], views["timeouts"]
    args = (
        _as_ptr(out),
        _as_ptr(act),
        _as_ptr(w2),
        _as_ptr(l2),
        _as_ptr(handle.tile_to_expert),
        _as_ptr(handle.num_tile_blocks),
        _as_ptr(handle.combine_recv_dst_rank),
        _as_ptr(handle.combine_recv_start_row),
        _as_ptr(handle.combine_recv_fold_count),
        _as_ptr(handle.pool_row_to_route),
        _as_ptr(handle.pool_row_to_recv_token),
        _as_ptr(handle.recv_token_to_pool_rows),
        _as_ptr(topk_flat),
        _as_ptr(symm.num_tokens_per_rank),
        _as_ptr(symm._combine_parity),
        _as_ptr(symm._combine_expected),
        _as_ptr(symm._reduce_expected),
        _as_ptr(symm._combine_epoch),
        _as_ptr(_chunk_counter(act.device)),
        # traced out without a grad gate; any device tensor fills them
        _as_ptr(grad_gate if has_grad_gate else out),
        _as_ptr(grad_topk_weights if has_grad_gate else out),
        _as_ptr(bias if has_bias else out),
        _as_ptr(bias_scale if has_bias else out),
        _as_ptr(norm_weight if has_post_norm else out),
        _as_ptr(route_weight if has_post_norm else out),
        _as_ptr(rstd if has_post_norm else out),
        symm.get_sym_buffer(),
        torch.cuda.current_stream(),
        # GEMM tiles of this call's pool (the prologue's num_tile_blocks), then the combine
        # workgroups: a worst-case grid would queue idle tiles ahead of the tail combine
        (0 if combine_only else rows // BLOCK_M * ((N + tile_n - 1) // tile_n))
        + num_lead_combine
        + num_tail_combine,
        *seg_args,
        bal_seq,
        _as_ptr(bal_ready),
        _as_ptr(bal_time),
        N,
        K,
        int(symm.num_max_pool_tokens) // BLOCK_M,
        (N + tile_n - 1) // tile_n,
        num_lead_combine,
        num_tail_combine,
        lead_gemm_percent,
        num_ranks,
        int(symm.rank),
        int(symm.num_experts),
        int(symm.num_max_tokens_per_rank),
        int(symm.num_topk),
        tile_m,
        tile_n,
        tile_k,
        m_warp,
        n_warp,
        has_grad_gate,
        b_nn,
        has_bias,
        issue_first,
        wmma_b2b,
        lds_cosched,
        combine_only,
        n_segs,
        bal_on,
        bal_slots,
        has_post_norm,
        float(post_norm_eps) if has_post_norm else 0.0,
        _COMBINE_TDM and N % (WAVE * 8) == 0 and not has_bias,
        # lead combine workgroups sit inside the GEMM tiles' ids
        0 if num_lead_combine else _XCD_BAND,
    )
    key = args[_CONSTEXPR0:]
    fn = _COMPILED.get(key)
    if fn is None:
        fn = flyc.compile(_launch_gemm_combine_nt, *args)
        if fn is not None:
            _COMPILED[key] = fn
    if fn is not None:
        fn(*args)
    if has_grad_gate:
        return out[:num_tokens], grad_topk_weights[: num_tokens * topk_idx.shape[1]].view(num_tokens, -1)
    if has_post_norm:
        return out[:num_tokens], l2, rstd[:rows]
    return out[:num_tokens]


def combine_only_gfx1250(
    l2: torch.Tensor,
    handle: DispatchHandle,
    topk_idx: torch.Tensor,
    *,
    grad_gate=None,
    post_norm=None,
    num_tail_combine: int = 0,
):
    """The combine and reduce of ``gemm_combine_nt_gfx1250`` over an L2 output computed elsewhere: ``l2`` [pool rows,
    hidden] bf16 in pool order (padding rows unread) -> ``out [tokens, hidden]``, and with ``grad_gate`` (f32 per
    pool row) also ``grad_topk_weights [tokens, topk]``, and with ``post_norm`` ``(out, l2, rstd)``, as that call
    returns them. ``num_tail_combine`` workgroups run it (0: one per CU), e.g. fewer to leave CUs to a kernel on
    another stream."""
    return gemm_combine_nt_gfx1250(
        l2,
        None,
        handle,
        topk_idx,
        grad_gate=grad_gate,
        post_norm=post_norm,
        num_tail_combine=num_tail_combine,
    )
