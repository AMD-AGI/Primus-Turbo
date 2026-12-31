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

"""Mega MoE fused dispatch + L1 GEMM for gfx1250: ``out[p] = x[token(p)] @ w1[e(p)].T``.

One launch, two roles, as in the gfx950 ``dispatch_grouped_gemm_bf16_kernel``: the first
``num_dispatch_cu`` workgroups push this rank's tokens into every destination rank's dispatch
token buffer and bump that rank's per-expert flag; every later workgroup is one
``tile_m x tile_n`` tile of the pool, which waits for its expert's flag and then runs
``nt_gemm_tile`` with A gathered from the dispatch token buffer by pool row.

The role split is a branch around the comm code only. The GEMM tile is reached by every
workgroup in straight-line code and masked off with ``live`` where it has nothing to do (comm
workgroups, pool blocks past this call's tile count): a dynamic branch over the TDM pipeline
is what the grouped kernel's ``dead_tile_exit`` found to fault intermittently.

Every workgroup is ``m_warp * n_warp`` wave32 waves; the comm role runs the shared
``dispatch_bf16_tile`` on that many threads (64-lane copy warps). ``DISPATCH_ONLY`` compiles the GEMM
role out: the comm workgroups and one workgroup that waits for every sender.
"""

from __future__ import annotations

import flydsl.compiler as flyc
import flydsl.expr as fx
import torch
from flydsl.expr import const_expr, rocdl
from flydsl.expr.typing import Constexpr, T

import primus_turbo.common.envs as envs
from primus_turbo.flydsl.deep_ep.common import lds_base
from primus_turbo.flydsl.grouped_gemm.grouped_gemm_bf16_kernel_gfx1250 import (
    _as_ptr,
    _i32_table,
    _require_gfx1250,
)
from primus_turbo.flydsl.mega.gfx1250.bf16.gemm_nt_tile import (
    EB,
    GATHER_LINE_BYTES,
    GFX1250_LDS_BYTES,
    NUM_BUFFERS,
    WAVE,
    check_gather_rows,
    nt_gemm_tile,
    resolve_lds_cosched,
    tile_geometry,
    xcd_band_tile,
)
from primus_turbo.flydsl.mega.gfx1250.dispatch_prologue_kernel import DispatchHandle
from primus_turbo.flydsl.mega.gfx1250.ep_intranode import (
    dispatch_bf16_tile,
    post_norm_bwd_rows,
    push_slot_weights,
    spin_until_flag_reaches,
    spin_until_ticket,
)
from primus_turbo.flydsl.mega.gfx1250.prims import (
    CPOL_DEVICE,
    CPOL_SYSTEM,
    _segments,
    atomic_add,
    cast,
    ld,
    memory_fence,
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

_DISPATCH_TDM = envs.PRIMUS_TURBO_MEGA_DISPATCH_TDM
# GEMM tiles each XCD takes per XCD round (the grouped GEMM's xcd_band).
_XCD_BAND = 16


def _addr(p):
    return fx.Int64(fx.ptrtoint(p))


@flyc.jit
def _launch_dispatch_gemm_nt(
    arg_out: fx.Pointer,
    arg_x: fx.Pointer,
    arg_x_scale: fx.Pointer,
    arg_w: fx.Pointer,
    arg_token_buffer: fx.Pointer,
    arg_row_idx: fx.Pointer,
    arg_tile_to_expert: fx.Pointer,
    arg_num_tile_blocks: fx.Pointer,
    arg_send_dst_rank: fx.Pointer,
    arg_send_count: fx.Pointer,
    arg_send_offset: fx.Pointer,
    arg_dispatched_token_idx: fx.Pointer,
    arg_chunk_counter: fx.Pointer,
    arg_parity: fx.Pointer,
    arg_expected: fx.Pointer,
    arg_epoch: fx.Pointer,
    arg_norm_l2: fx.Pointer,
    arg_norm_rstd: fx.Pointer,
    arg_norm_route_weight: fx.Pointer,
    arg_norm_weight: fx.Pointer,
    arg_norm_dl2: fx.Pointer,
    arg_norm_grad_gate: fx.Pointer,
    arg_norm_dw_partial: fx.Pointer,
    arg_norm_block_ready: fx.Pointer,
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
    # Balance push. Runtime, so a new heap address does not compile a new kernel. Unused when
    # BALANCE is false (the dispatch-only and backward launches).
    arg_w2: fx.Pointer,
    arg_is_first: fx.Int32,
    arg_push_seq: fx.Int64,
    arg_slot_expert: fx.Pointer,
    arg_w1_slots: fx.Pointer,
    arg_w2_slots: fx.Pointer,
    arg_w1_ready: fx.Pointer,
    arg_w2_ready: fx.Pointer,
    arg_chunk_cnt: fx.Pointer,
    arg_push_count: fx.Pointer,
    arg_timeouts: fx.Pointer,
    heap_sym,
    N: Constexpr[int],
    HIDDEN: Constexpr[int],
    N_BLOCKS_N: Constexpr[int],
    NUM_DISPATCH_CU: Constexpr[int],
    NUM_CHUNKS: Constexpr[int],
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
    group_m: Constexpr[int],
    idx_bits: Constexpr[int],
    DISPATCH_ONLY: Constexpr[bool],
    B_NN: Constexpr[bool],
    EXPERTS_PER_PUBLISH: Constexpr[int],
    issue_first: Constexpr[int],
    wmma_b2b: Constexpr[int],
    lds_cosched: Constexpr[int],
    MX: Constexpr[int],
    # 1 = one weight tensor; the segment arguments above are then never read.
    n_segs: Constexpr[int],
    BALANCE: Constexpr[bool],
    SLOTS: Constexpr[int],
    POST_NORM: Constexpr[bool] = False,
    HAS_DW: Constexpr[bool] = False,
    DISPATCH_TDM: Constexpr[bool] = False,
    XCD_BAND: Constexpr[int] = 0,
):
    block = m_warp * n_warp * WAVE
    if MX and not DISPATCH_ONLY:
        raise ValueError("MXFP8 tokens only go through the dispatch-only launch (the GEMM tile is bf16)")
    arena_bytes = tile_geometry(tile_m, tile_n, tile_k, B_NN)[3]
    if DISPATCH_TDM:
        # the comm workgroups' TDM row buffers, one token row per warp, at the start of the same arena
        arena_bytes = max(arena_bytes, block // WAVE * (HIDDEN + HIDDEN // 32 if MX else 2 * HIDDEN))
    if arena_bytes > GFX1250_LDS_BYTES:
        raise ValueError(f"LDS arena {arena_bytes} B exceeds {GFX1250_LDS_BYTES} B")
    num_experts_per_rank = NUM_EXPERTS // NUM_RANKS
    if POST_NORM and (DISPATCH_ONLY or MX or not B_NN):
        raise ValueError("the post norm's backward rides the bf16 NN dgrad launch")
    if DISPATCH_ONLY and num_experts_per_rank > block:
        raise ValueError(
            f"the dispatch-only wait gives each of {num_experts_per_rank} experts a lane of {block}"
        )

    @flyc.kernel(name="mega_gfx1250_dispatch_epoch_bump", known_block_size=[64, 1, 1])
    def epoch_bump(arg_parity: fx.Pointer, arg_expected: fx.Pointer, arg_epoch: fx.Pointer):
        """Flip the parity, raise the new bank's expected flag value by one per sender rank, and copy both into
        every workgroup's epoch slot."""
        tid = fx.Int32(fx.thread_idx.x)
        parity_addr, expected_addr = _addr(arg_parity), _addr(arg_expected)
        new_parity = ld(parity_addr, fx.Int32(0), dtype=fx.T.i64) ^ fx.Int64(1)
        bank = cast(new_parity, fx.T.i32)
        new_expected = ld(expected_addr, bank, dtype=fx.T.i64) + fx.Int64(NUM_RANKS)
        fx.gpu.barrier()  # every lane read the old epoch before lane 0 replaces it
        if tid == fx.Int32(0):
            st(parity_addr, fx.Int32(0), new_parity)
            st(expected_addr, bank, new_expected)
        slot = tid
        while slot < fx.Int32(EPOCH_SLOTS):
            st(_addr(arg_epoch), slot * fx.Int32(EPOCH_SLOT_WORDS), new_parity)
            st(_addr(arg_epoch), slot * fx.Int32(EPOCH_SLOT_WORDS) + fx.Int32(1), new_expected)
            slot = slot + fx.Int32(64)

    @flyc.kernel(name="dispatch_gemm_nt", known_block_size=[block, 1, 1])
    def dispatch_gemm_nt(
        arg_out: fx.Pointer,
        arg_x: fx.Pointer,
        arg_x_scale: fx.Pointer,
        arg_w: fx.Pointer,
        arg_token_buffer: fx.Pointer,
        arg_row_idx: fx.Pointer,
        arg_tile_to_expert: fx.Pointer,
        arg_num_tile_blocks: fx.Pointer,
        arg_send_dst_rank: fx.Pointer,
        arg_send_count: fx.Pointer,
        arg_send_offset: fx.Pointer,
        arg_dispatched_token_idx: fx.Pointer,
        arg_chunk_counter: fx.Pointer,
        arg_parity: fx.Pointer,
        arg_expected: fx.Pointer,
        arg_epoch: fx.Pointer,
        arg_norm_l2: fx.Pointer,
        arg_norm_rstd: fx.Pointer,
        arg_norm_route_weight: fx.Pointer,
        arg_norm_weight: fx.Pointer,
        arg_norm_dl2: fx.Pointer,
        arg_norm_grad_gate: fx.Pointer,
        arg_norm_dw_partial: fx.Pointer,
        arg_norm_block_ready: fx.Pointer,
        sym_buffer,
        seg_first1: fx.Int32,
        seg_first2: fx.Int32,
        seg_first3: fx.Int32,
        seg_delta1: fx.Int64,
        seg_delta2: fx.Int64,
        seg_delta3: fx.Int64,
        arg_w2: fx.Pointer,
        arg_is_first: fx.Int32,
        arg_push_seq: fx.Int64,
        arg_slot_expert: fx.Pointer,
        arg_w1_slots: fx.Pointer,
        arg_w2_slots: fx.Pointer,
        arg_w1_ready: fx.Pointer,
        arg_w2_ready: fx.Pointer,
        arg_chunk_cnt: fx.Pointer,
        arg_push_count: fx.Pointer,
        arg_timeouts: fx.Pointer,
        heap_sym,
    ):
        if const_expr(wmma_b2b):
            rocdl.disable_xdl_arb_stall()
        tid = fx.thread_idx.x
        bid = fx.Int32(fx.block_idx.x)

        # Workspace-derived addresses are hoisted above the branch (the rewriter can't carry it).
        workspace = Workspace(
            sym_buffer.get_base_ptr(),
            NUM_RANKS,
            NUM_EXPERTS,
            NUM_MAX_TOKENS_PER_RANK,
            NUM_TOPK,
            HIDDEN,
            token_dtype=TOKEN_DTYPE,
        )
        dispatch_flag_base = workspace.get_dispatch_flag_ptr()
        num_pool_blocks = int(workspace.num_max_pool_blocks)
        a_rows = fx.Int32(int(workspace.num_max_recv_tokens))
        # this launch's epoch, already bumped, from this workgroup's own slot: parity picks the flag bank,
        # expected is the target
        epoch_slot = _addr(arg_epoch) + fx.Int64(bid % fx.Int32(EPOCH_SLOTS)) * fx.Int64(EPOCH_SLOT_WORDS * 8)
        parity = cast(ld(epoch_slot, fx.Int32(0), dtype=fx.T.i64), fx.T.i32)
        expected = ld(epoch_slot, fx.Int32(1), dtype=fx.T.i64)

        # the GEMM tile's arena; the comm workgroups' TDM row buffers when DISPATCH_TDM
        arena = fx.SharedAllocator(static=False)
        arena.allocate(arena_bytes)

        if bid < fx.Int32(NUM_CHUNKS * NUM_RANKS):
            dispatch_bf16_tile(
                sym_buffer,
                workspace,
                thread_index=tid,
                block_index=bid,
                hidden_size=HIDDEN,
                input_res=create_buffer_resource_from_addr(_addr(arg_x)),
                expert_send_dst_rank_res=create_buffer_resource_from_addr(_addr(arg_send_dst_rank)),
                expert_send_count_res=create_buffer_resource_from_addr(_addr(arg_send_count)),
                expert_send_offset_res=create_buffer_resource_from_addr(_addr(arg_send_offset)),
                dispatched_token_idx_res=create_buffer_resource_from_addr(_addr(arg_dispatched_token_idx)),
                dispatch_parity=parity,
                dispatch_chunk_counter_ptr=_addr(arg_chunk_counter),
                num_chunks=NUM_CHUNKS,
                num_ranks=NUM_RANKS,
                num_experts_per_rank=num_experts_per_rank,
                rank=RANK,
                block_threads=block,
                experts_per_publish=EXPERTS_PER_PUBLISH,
                scale_res=create_buffer_resource_from_addr(_addr(arg_x_scale)) if const_expr(MX) else None,
                input_ptr=_addr(arg_x) if const_expr(DISPATCH_TDM) else None,
                row_lds=fx.arith.ArithValue(lds_base(), signed=True) if const_expr(DISPATCH_TDM) else None,
                scale_ptr=_addr(arg_x_scale) if const_expr(MX and DISPATCH_TDM) else None,
            )
            if const_expr(BALANCE):
                # The first micro-batch of a weight generation pushes. Later ones keep the slots.
                if arg_is_first == fx.Int32(1):
                    push_slot_weights(
                        heap_sym,
                        tid,
                        bid % fx.Int32(NUM_RANKS),
                        bid // fx.Int32(NUM_RANKS),
                        RANK,
                        NUM_CHUNKS,
                        SLOTS,
                        num_experts_per_rank - SLOTS,
                        block,
                        N,
                        HIDDEN * EB,
                        HIDDEN,
                        (N // 2) * EB,
                        _addr(arg_w),
                        _addr(arg_w2),
                        _addr(arg_slot_expert),
                        _addr(arg_w1_slots),
                        _addr(arg_w2_slots),
                        _addr(arg_w1_ready),
                        _addr(arg_w2_ready),
                        _addr(arg_chunk_cnt),
                        _addr(arg_push_count),
                        arg_push_seq,
                    )

        pid = bid - fx.Int32(NUM_DISPATCH_CU)
        if const_expr(DISPATCH_ONLY):
            # No GEMM tile waits on the expert flags, so the one workgroup past the comm ones
            # holds the launch open until every sender has pushed every expert of this rank: the
            # caller reads the token buffer next, and a peer's rows may still be in flight.
            if (pid == fx.Int32(0)) & (fx.Int32(tid) < fx.Int32(num_experts_per_rank)):
                spin_until_flag_reaches(
                    dispatch_flag_base,
                    parity * fx.Int32(num_pool_blocks) + fx.Int32(tid),
                    expected,
                    "sys",
                    RANK,
                    "dispatch_only",
                )
            return  # no GEMM role, and no LDS

        # ---- GEMM role: straight-line for every workgroup, masked by `live` ----
        real_tiles = rocdl.readfirstlane(T.i32, _i32_table(arg_num_tile_blocks)[fx.Int32(0)])
        live = (pid >= fx.Int32(0)) & (pid < real_tiles * fx.Int32(N_BLOCKS_N))
        pid = live.select(pid, fx.Int32(0))
        # the comm workgroups are a whole number of XCD rounds, so a tile's XCD is its pid's
        pid = xcd_band_tile(pid, real_tiles * fx.Int32(N_BLOCKS_N), XCD_BAND)
        num_pid_in_group = fx.Int32(group_m * N_BLOCKS_N)
        first_pid_m = (pid // num_pid_in_group) * fx.Int32(group_m)
        remaining_m = real_tiles - first_pid_m
        group_size_m = (remaining_m < fx.Int32(group_m)).select(remaining_m, fx.Int32(group_m))
        group_size_m = (group_size_m > fx.Int32(0)).select(group_size_m, fx.Int32(1))
        pid_in_group = pid % num_pid_in_group
        block_m = rocdl.readfirstlane(
            T.i32, live.select(first_pid_m + pid_in_group % group_size_m, fx.Int32(0))
        )
        block_n = rocdl.readfirstlane(T.i32, live.select(pid_in_group // group_size_m, fx.Int32(0)))
        expert = rocdl.readfirstlane(T.i32, _i32_table(arg_tile_to_expert)[block_m])
        expert = live.select(expert, fx.Int32(0))

        # every sender has pushed this expert (and, by push order, every lower one); a masked
        # tile waits for 0, which any flag already meets
        if fx.Int32(tid) == fx.Int32(0):
            spin_until_flag_reaches(
                dispatch_flag_base,
                parity * fx.Int32(num_pool_blocks) + expert,
                live.select(expected, fx.Int64(0)),
                "sys",
                RANK,
                "dispatch_gemm",
            )
            if const_expr(BALANCE):
                # A slot tile reads the replica after the tokens and the weight have both landed.
                owned = num_experts_per_rank - SLOTS
                is_slot = live & (expert >= fx.Int32(owned))
                spin_until_ticket(
                    _addr(arg_w1_ready),
                    fx.arith.select(is_slot, expert - fx.Int32(owned), fx.Int32(0)),
                    fx.arith.select(is_slot, arg_push_seq, fx.Int64(0)),
                    "sys",
                    RANK,
                    "w1_ready",
                    0,
                    _addr(arg_timeouts),
                )
        fx.gpu.barrier()

        blk_n = block_n * fx.Int32(tile_n)
        m_row = block_m * fx.Int32(tile_m)
        c_addr = _addr(fx.recast_iter(fx.Int8, arg_out)) + (
            fx.Int64(m_row) * fx.Int64(N) + fx.Int64(blk_n)
        ) * fx.Int64(EB)
        if const_expr(POST_NORM):
            # the norm's backward on this tile's slice of the pool block's rows (dl2, grad_gate, a dw partial),
            # then the block's other slices, so its whole dl2 is in memory for the A operand; a masked tile takes
            # no rows, adds nothing and waits for nothing
            rows_per_tile = (tile_m + N_BLOCKS_N - 1) // N_BLOCKS_N
            first = fx.Int32(rows_per_tile) * block_n
            left = fx.Int32(tile_m) - first
            count = (left < fx.Int32(rows_per_tile)).select(left, fx.Int32(rows_per_tile))
            count = (count < fx.Int32(0)).select(fx.Int32(0), count)
            count = live.select(count, fx.Int32(0))
            # the LDS scratch of the row sums: the tile's arena, which the GEMM fills only after the wait below
            post_norm_bwd_rows(
                tid,
                _addr(arena.base_ptr),
                block,
                m_row + first,
                count,
                block_m * fx.Int32(N_BLOCKS_N) + block_n,
                _addr(arg_token_buffer),
                int(workspace.num_max_recv_tokens),
                create_buffer_resource_from_addr(_addr(arg_row_idx)),
                _addr(arg_norm_l2),
                _addr(arg_norm_dl2),
                create_buffer_resource_from_addr(_addr(arg_norm_rstd)),
                create_buffer_resource_from_addr(_addr(arg_norm_route_weight)),
                create_buffer_resource_from_addr(_addr(arg_norm_weight), num_records_bytes=HIDDEN * EB),
                _addr(arg_norm_grad_gate),
                _addr(arg_norm_dw_partial),
                HIDDEN,
                HAS_DW,
                live,
            )
            block_ready = _addr(arg_norm_block_ready)
            # every wave's dl2 stores retire before the count; two rendezvous, which LLVM would fold
            wait_mem_all()
            fx.gpu.barrier()
            wait_mem_all()
            fx.gpu.barrier()
            if fx.Int32(tid) == fx.Int32(0):
                atomic_add(block_ready, block_m, live.select(fx.Int64(1), fx.Int64(0)))
                spin_until_flag_reaches(
                    block_ready,
                    block_m,
                    live.select(fx.Int64(N_BLOCKS_N), fx.Int64(0)),
                    "agent",
                    RANK,
                    "post_norm_slices",
                )
            fx.gpu.barrier()
            # the block's dl2 came from other CUs: drop stale cache lines before the tile reads it
            memory_fence(order="acquire", scope="agent")

        # Byte offset of the expert's weight slab from `arg_w`; the expert is workgroup-uniform, so
        # the segment pick stays scalar.
        w_slab = fx.Int64(expert) * fx.Int64(N * HIDDEN * EB)
        if const_expr(n_segs > 1):
            delta = (expert >= seg_first1).select(seg_delta1, fx.Int64(0))
            if const_expr(n_segs > 2):
                delta = (expert >= seg_first2).select(seg_delta2, delta)
            if const_expr(n_segs > 3):
                delta = (expert >= seg_first3).select(seg_delta3, delta)
            w_slab = w_slab + delta
        nt_gemm_tile(
            arena.base_ptr,
            gA_base=fx.recast_iter(fx.Int8, arg_norm_dl2 if POST_NORM else arg_token_buffer),
            lda=HIDDEN,
            a_row0=m_row,
            a_rows=fx.Int32(0) if POST_NORM else a_rows,
            row_idx_table=_i32_table(arg_row_idx),
            row_idx_base=m_row,
            gB_base=fx.recast_iter(fx.Int8, arg_w),
            ldb=N if B_NN else HIDDEN,
            b_slab=w_slab,
            blk_n=blk_n,
            c_addr=c_addr,
            ldc=N,
            m_rows=fx.Int32(tile_m),
            n_valid=fx.Int32(N) - blk_n,
            i32_k=fx.Int32(HIDDEN),
            live=live,
            tile_m=tile_m,
            tile_n=tile_n,
            tile_k=tile_k,
            m_warp=m_warp,
            n_warp=n_warp,
            # with the post norm A is the pool block's dl2 rows, dense in pool order
            gather=not POST_NORM,
            idx_bits=idx_bits,
            b_nn=B_NN,
            issue_first=bool(issue_first),
            lds_cosched=bool(lds_cosched),
            i32_n=fx.Int32(N),
            # a row edge sharing a line with a row the comm workgroups may still be writing is read
            # past this CU's caches: device scope sees the landed bytes, and with peer ranks, whose
            # comm workgroups write the neighbouring row from another GPU, system scope
            edge_a_cache_modifier=(
                (CPOL_SYSTEM if NUM_RANKS > 1 else CPOL_DEVICE)
                if (HIDDEN * EB) % GATHER_LINE_BYTES and not POST_NORM
                else 0
            ),
        )

    epoch_bump(arg_parity, arg_expected, arg_epoch).launch(grid=(1, 1, 1), block=(64, 1, 1), stream=stream)
    dispatch_gemm_nt(
        arg_out,
        arg_x,
        arg_x_scale,
        arg_w,
        arg_token_buffer,
        arg_row_idx,
        arg_tile_to_expert,
        arg_num_tile_blocks,
        arg_send_dst_rank,
        arg_send_count,
        arg_send_offset,
        arg_dispatched_token_idx,
        arg_chunk_counter,
        arg_parity,
        arg_expected,
        arg_epoch,
        arg_norm_l2,
        arg_norm_rstd,
        arg_norm_route_weight,
        arg_norm_weight,
        arg_norm_dl2,
        arg_norm_grad_gate,
        arg_norm_dw_partial,
        arg_norm_block_ready,
        sym_buffer,
        seg_first1,
        seg_first2,
        seg_first3,
        seg_delta1,
        seg_delta2,
        seg_delta3,
        arg_w2,
        arg_is_first,
        arg_push_seq,
        arg_slot_expert,
        arg_w1_slots,
        arg_w2_slots,
        arg_w1_ready,
        arg_w2_ready,
        arg_chunk_cnt,
        arg_push_count,
        arg_timeouts,
        heap_sym,
    ).launch(grid=(grid_size, 1, 1), block=(block, 1, 1), stream=stream)


_launch_dispatch_gemm_nt.compile_hints["llvm_options"] = {"amdgpu-expert-scheduling-mode": True}

_COMPILED: dict = {}
_CONSTEXPR0 = 45


def dispatch_gemm_nt_gfx1250(
    x: torch.Tensor,
    w1: torch.Tensor,
    handle: DispatchHandle,
    *,
    num_dispatch_cu: int = 64,
    tile_m: int = 256,
    tile_n: int = 256,
    tile_k: int = 0,
    m_warp: int = 4,
    n_warp: int = 2,
    group_m: int = 16,
    b_nn: bool = False,
    issue_first: int = 1,
    wmma_b2b: int = 0,
    lds_cosched: int = -1,
    balance=None,
) -> torch.Tensor:
    """Dispatch ``x`` by ``handle`` and return the L1 output over this rank's pool rows.

    ``handle`` comes from ``dispatch_prologue_flydsl_kernel`` on the active Mega symmetric
    buffer; the output is ``[pool rows, N]`` in pool order, padding rows undefined. ``w1`` is
    ``[experts, N, hidden]``, or ``[experts, hidden, N]`` with ``b_nn`` (``out = x @ w1[e]``), or a
    sequence of up to ``MAX_SEGMENTS`` such tensors holding consecutive experts (``_segments``), e.g.
    this rank's own experts and its replica slots.
    ``tile_k`` 0 is 128 when it divides hidden, else 64. ``issue_first`` issues each k-tile's prefetch
    at the top of the previous one, ``lds_cosched`` interleaves the fragment reads with the matrix ops
    (``nt_gemm_tile``; -1: wherever the tile and ``issue_first`` allow it) and ``wmma_b2b`` turns the
    WMMA arbitration stall off. ``balance`` with ``b_nn`` is the backward launch: its ``is_first`` is
    False and the slot tiles wait on W2's ticket instead of pushing."""
    return _run(
        x,
        w1,
        handle,
        dispatch_only=False,
        b_nn=b_nn,
        num_dispatch_cu=num_dispatch_cu,
        tile_m=tile_m,
        tile_n=tile_n,
        tile_k=tile_k,
        m_warp=m_warp,
        n_warp=n_warp,
        group_m=group_m,
        issue_first=issue_first,
        wmma_b2b=wmma_b2b,
        lds_cosched=resolve_lds_cosched(lds_cosched, issue_first, tile_m, tile_n, m_warp, n_warp),
        balance=balance,
    )


def dispatch_only_gfx1250(
    x: torch.Tensor,
    handle: DispatchHandle,
    *,
    num_dispatch_cu: int | None = None,
    x_scale: torch.Tensor | None = None,
) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
    """Dispatch ``x`` by ``handle`` and return the dispatch token buffer it lands in, in receive
    order (``handle.pool_row_to_recv_token`` maps pool rows to it). ``num_dispatch_cu`` defaults
    to every CU but the one the launch's waiting workgroup holds: no GEMM shares the launch.

    With ``x_scale`` the tokens are MXFP8: ``x`` E4M3 ``[T, hidden]`` and ``x_scale`` its raw E8M0
    ``[T, hidden / 32]`` (one byte each), landing in ``SymmBuffer.dispatch_fp8_views()``, whose
    ``(rows, scales)`` pair is returned instead (hidden % 512 == 0: whole 16-byte scale rows)."""
    if num_dispatch_cu is None:
        num_dispatch_cu = torch.cuda.get_device_properties(x.device).multi_processor_count - 1
    symm = get_symm_buffer_for_mega_moe()
    G = handle.expert_send_dst_rank.numel() // int(symm.num_ranks)
    # only the GEMM's shape is read: the launch holds the comm workgroups alone
    shape_only = x.new_empty(x.shape[1]).as_strided((G, 256, x.shape[1]), (0, 0, 1))
    _run(
        x,
        shape_only,
        handle,
        x_scale=x_scale,
        dispatch_only=True,
        b_nn=False,
        num_dispatch_cu=num_dispatch_cu,
        tile_m=256,
        tile_n=256,
        tile_k=0,
        m_warp=4,
        n_warp=2,
        group_m=16,
        # no GEMM tile runs, so the tile's scheduling options are moot
        issue_first=0,
        wmma_b2b=0,
        lds_cosched=0,
    )
    return symm.dispatch_token_buffer if x_scale is None else symm.dispatch_fp8_views()


def dispatch_post_norm_dgrad_fits(N: int, device, *, num_dispatch_cu: int = 64, group_m: int = 4) -> bool:
    """Whether :func:`dispatch_post_norm_dgrad_gfx1250` can run an L2 dgrad of ``N`` output columns on ``device``:
    a tile waits for the other tiles of its pool block, which sit within ``group_m * ceil(N / 256)`` workgroups of it
    in launch order, so that many tiles (one per CU) have to fit next to the comm workgroups."""
    num_cu = torch.cuda.get_device_properties(device).multi_processor_count
    return group_m * ((N + 255) // 256) <= num_cu - num_dispatch_cu


def dispatch_post_norm_dgrad_gfx1250(
    dy: torch.Tensor,
    handle: DispatchHandle,
    l2: torch.Tensor,
    rstd: torch.Tensor,
    route_weight: torch.Tensor,
    norm_weight: torch.Tensor,
    w2: torch.Tensor,
    need_norm_weight_grad: bool,
    *,
    num_dispatch_cu: int = 64,
    group_m: int = 4,
):
    """The post norm's L2 dgrad with the dy dispatch in the same launch, as :func:`dispatch_gemm_nt_gfx1250` with
    ``b_nn`` hides the dispatch behind the dgrad: each tile, once its expert's dy rows have landed, runs the norm's
    backward on its slice of its pool block's rows, then, once all the block's slices are done, the NN tile on the
    block's dl2. Returns ``(grad_act, dl2, grad_gate, d_norm_weight)``: ``dl2 @ w2[e]`` per pool block, dl2 (for
    dW2), the routing-weight gradient per pool row (f32) and the norm weight's gradient (None without
    ``need_norm_weight_grad``). See :func:`dispatch_post_norm_dgrad_fits` for the shapes it takes."""
    G, K, N = w2.shape
    tile_n, tile_m = 256, BLOCK_M
    n_blocks_n = (N + tile_n - 1) // tile_n
    assert dispatch_post_norm_dgrad_fits(N, dy.device, num_dispatch_cu=num_dispatch_cu, group_m=group_m), (
        f"a pool block's tiles ({group_m} x {n_blocks_n} in launch order) must be resident together next to "
        f"{num_dispatch_cu} comm workgroups"
    )
    assert (
        l2.dtype == norm_weight.dtype == torch.bfloat16 and rstd.dtype == route_weight.dtype == torch.float32
    )
    symm = get_symm_buffer_for_mega_moe()
    rows = l2.shape[0]
    worst_tiles = int(symm.num_max_pool_tokens) // tile_m
    dl2 = torch.empty_like(l2)
    grad_gate = torch.empty(rows, dtype=torch.float32, device=l2.device)
    # one f32 partial row per tile; tiles past the real blocks never write theirs
    dw_partial = (
        torch.zeros((worst_tiles * n_blocks_n, K), dtype=torch.float32, device=l2.device)
        if need_norm_weight_grad
        else grad_gate
    )
    post_norm = dict(
        l2=l2,
        rstd=rstd,
        route_weight=route_weight,
        weight=norm_weight.contiguous(),
        dl2=dl2,
        grad_gate=grad_gate,
        dw_partial=dw_partial,
        block_ready=torch.zeros(worst_tiles, dtype=torch.int64, device=l2.device),
        has_dw=need_norm_weight_grad,
    )
    grad_act = _run(
        dy,
        w2,
        handle,
        post_norm=post_norm,
        dispatch_only=False,
        b_nn=True,
        num_dispatch_cu=num_dispatch_cu,
        tile_m=tile_m,
        tile_n=tile_n,
        tile_k=0,
        m_warp=4,
        n_warp=2,
        group_m=group_m,
        issue_first=1,
        wmma_b2b=0,
        lds_cosched=resolve_lds_cosched(-1, 1, tile_m, tile_n, 4, 2),
    )
    d_norm_weight = dw_partial.sum(0).to(norm_weight.dtype) if need_norm_weight_grad else None
    return grad_act, dl2, grad_gate, d_norm_weight


def _run(
    x,
    w1,
    handle,
    *,
    x_scale=None,
    post_norm=None,
    dispatch_only,
    b_nn,
    num_dispatch_cu,
    tile_m,
    tile_n,
    tile_k,
    m_warp,
    n_warp,
    group_m,
    issue_first,
    wmma_b2b,
    lds_cosched,
    balance=None,
):
    _require_gfx1250(x.device)
    symm = get_symm_buffer_for_mega_moe()
    segs = [w1] if isinstance(w1, torch.Tensor) else list(w1)
    w1, G, seg_args, n_segs = _segments(w1, "dispatch_gemm_nt_gfx1250", "weight")
    _, N, K = w1.shape
    if b_nn:
        K, N = N, K
        assert N >= tile_n, "an NN block backs its B read off into the row, so N >= tile_n"
    tile_k = tile_k or (128 if K % 128 == 0 else 64)
    mx = x_scale is not None
    if mx:
        if not dispatch_only or x.dtype != torch.float8_e4m3fn:
            raise ValueError(f"MXFP8 tokens go through dispatch_only_gfx1250 as E4M3 rows, got {x.dtype}")
        if x.shape[1] % 512:
            raise ValueError(
                f"MXFP8 dispatch: hidden % 512 == 0 (whole 16-byte E8M0 scale rows), got {x.shape[1]}"
            )
        if (
            tuple(x_scale.shape) != (x.shape[0], x.shape[1] // 32)
            or x_scale.element_size() != 1
            or not x_scale.is_contiguous()
        ):
            raise ValueError(
                f"x_scale: contiguous raw E8M0 bytes [T, hidden / 32] = {(x.shape[0], x.shape[1] // 32)}, "
                f"got {tuple(x_scale.shape)} {x_scale.dtype}"
            )
    else:
        assert x.dtype == w1.dtype == torch.bfloat16
    assert x.is_contiguous() and (dispatch_only or all(s.is_contiguous() for s in segs))
    assert K == x.shape[1] == int(symm.hidden), "w1 K, x hidden and the symmetric buffer's hidden must agree"
    assert tile_m == BLOCK_M, "a GEMM tile is one Mega pool block"
    assert K % tile_k == 0 and K // tile_k >= NUM_BUFFERS, "K must be a whole number of >= 2 k-tiles"
    num_ranks = int(symm.num_ranks)
    num_comm = handle.expert_send_dst_rank.numel()
    assert num_comm % num_ranks == 0 and num_dispatch_cu >= num_ranks, "every dst rank needs a comm block"
    assert num_comm // num_ranks == G, "w1 holds this rank's experts"
    a_rows = int(symm.num_max_recv_tokens)
    check_gather_rows(a_rows, K, tile_m, tile_k)
    # the prologue marks padding rows with a_rows, out of range for the A gather
    idx_bits = 16 if a_rows < 0xFFFF else 32
    if balance is not None and (dispatch_only or (b_nn and balance.is_first)):
        raise ValueError("balance: only the forward NT launch pushes slot weights")
    if balance is None:
        bal_on, bal_slots, bal_first, bal_seq = False, 0, 0, 0
        bal_w2 = bal_slot = bal_w1s = bal_w2s = x
        bal_w1r = bal_w2r = bal_chunk = bal_count = bal_time = x
        bal_sym = symm.get_sym_buffer()
    else:
        owned_w2 = balance.w2
        if not b_nn:
            if not isinstance(owned_w2, torch.Tensor) or owned_w2.dim() != 3 or not owned_w2.is_contiguous():
                raise ValueError("balance: w2 must be this rank's own contiguous weight tensor")
            if owned_w2.shape[0] != segs[0].shape[0]:
                raise ValueError("balance: w2 must have this rank's own experts, not the slots")
            row_w1 = K * w1.element_size()
            row_w2 = owned_w2.shape[-1] * owned_w2.element_size()
            if row_w1 % 16 or row_w2 % 16:
                raise ValueError(
                    f"balance: weight rows must be multiples of 16 bytes, got {row_w1} and {row_w2}"
                )
            if owned_w2.shape[1] != K or owned_w2.shape[-1] * w1.element_size() != N:
                raise ValueError(
                    f"balance: w2 {tuple(owned_w2.shape)} does not match w1 hidden {K} and intermediate {N // 2}"
                )
        if segs[0].shape[0] + int(balance.slots) != G:
            raise ValueError("balance: replica slots must be the experts after this rank's own")
        views = balance.heap.views()
        bal_on, bal_slots = True, int(balance.slots)
        bal_first, bal_seq = (1 if balance.is_first else 0), int(balance.push_seq)
        bal_w2, bal_slot = (x if b_nn else owned_w2), views["slot_expert"]
        bal_w1s, bal_w2s = views["w1_slots"], views["w2_slots"]
        bal_w1r, bal_w2r = views["w1_ready"], views["w2_ready"]
        if b_nn:
            # the dgrad reads W2, so a slot tile waits on W2's ticket; no push runs (is_first is 0)
            bal_w1r = bal_w2r
        bal_chunk, bal_count, bal_time = views["chunk_cnt"], views["push_count"], views["timeouts"]
        bal_sym = balance.heap.get_sym_buffer()
    out = x.new_empty((0, N) if dispatch_only else (handle.pool_row_to_route.numel(), N))
    n_blocks_n = (N + tile_n - 1) // tile_n
    # without the post norm any device tensor fills its arguments
    norm = post_norm or {}
    norm_args = [
        _as_ptr(norm.get(name, handle.num_tile_blocks))
        for name in ("l2", "rstd", "route_weight", "weight", "dl2", "grad_gate", "dw_partial", "block_ready")
    ]
    args = (
        _as_ptr(out),
        _as_ptr(x),
        _as_ptr(x_scale if mx else x),
        _as_ptr(w1),
        _as_ptr(symm.dispatch_token_buffer),
        _as_ptr(handle.pool_row_to_recv_token),
        _as_ptr(handle.tile_to_expert),
        _as_ptr(handle.num_tile_blocks),
        _as_ptr(handle.expert_send_dst_rank),
        _as_ptr(handle.expert_send_count),
        _as_ptr(handle.expert_send_offset),
        _as_ptr(handle.dispatched_token_idx),
        _as_ptr(symm._dispatch_chunk_counter),
        _as_ptr(symm._dispatch_parity),
        _as_ptr(symm._dispatch_expected),
        _as_ptr(symm._dispatch_epoch),
        *norm_args,
        symm.get_sym_buffer(),
        torch.cuda.current_stream(),
        # the comm workgroups, then the GEMM tiles of this call's pool (the prologue's
        # num_tile_blocks), or dispatch-only's one waiter: masked worst-case tiles would drain last
        num_dispatch_cu + (1 if dispatch_only else handle.pool_row_to_route.numel() // BLOCK_M * n_blocks_n),
        *seg_args,
        _as_ptr(bal_w2),
        bal_first,
        bal_seq,
        _as_ptr(bal_slot),
        _as_ptr(bal_w1s),
        _as_ptr(bal_w2s),
        _as_ptr(bal_w1r),
        _as_ptr(bal_w2r),
        _as_ptr(bal_chunk),
        _as_ptr(bal_count),
        _as_ptr(bal_time),
        bal_sym,
        N,
        K,
        n_blocks_n,
        num_dispatch_cu,
        num_dispatch_cu // num_ranks,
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
        group_m,
        idx_bits,
        dispatch_only,
        b_nn,
        # GEMM tiles start on their expert's flag; with no tile to wait, a comm block publishes
        # once, sparing a remote store-retire round trip per expert
        G if dispatch_only else 1,
        issue_first,
        wmma_b2b,
        lds_cosched,
        int(mx),
        n_segs,
        bal_on,
        bal_slots,
        post_norm is not None,
        bool(norm.get("has_dw", False)),
        _DISPATCH_TDM,
        # XCD bands need whole rounds of comm workgroups ahead of the tiles; the post norm's tiles wait for their pool
        # block's other tiles, which must stay within a window of launch order
        _XCD_BAND if num_dispatch_cu % 8 == 0 and post_norm is None else 0,
    )
    key = args[_CONSTEXPR0:]
    fn = _COMPILED.get(key)
    if fn is None:
        fn = flyc.compile(_launch_dispatch_gemm_nt, *args)
        if fn is None:
            return out
        _COMPILED[key] = fn
    fn(*args)
    return out
