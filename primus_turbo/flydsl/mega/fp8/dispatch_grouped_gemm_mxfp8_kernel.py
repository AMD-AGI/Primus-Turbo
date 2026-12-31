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

"""Fused cross-rank dispatch PUSH (fp8) + grouped MXFP8 GEMM (NT), FlyDSL — 3-stage grid.

One kernel per rank; a block picks its role from its index, and all three overlap in the one grid:

  * COMM (first ``num_dispatch_cu`` blocks): pushes one comm task's PRE-QUANTIZED fp8 rows and RAW
    E8M0 scales into the peer's ``pool_fp8`` / ``pool_scale`` over XGMI, then signals its
    scoreboard. Quantizing once on the source keeps the push coalesced and XGMI-bound.
  * PRESHUFFLE (next ``num_preshuffle_cu``): waits for a pool-block, transposes its A-scale raw ->
    ScaleS2R broadcast into ``pool_scale_ps`` once, stamps a SENTINEL.
  * GEMM (the rest): one NT output tile each via ``gemm_mxfp8_nt_tile``, spinning on that SENTINEL.

Token quant and the weight B-scale preshuffle are host-side, before the launch. The sys-scope
scoreboard plus each role's own cache fence carry all visibility, so no host sync is needed.

NT only. Constraints: hidden % 1024 == 0 (fp8 warp push), N % BLOCK_N == 0,
num_max_pool_tokens % BLOCK_M == 0, K % 128 == 0 and K >= 256 (mxfp8 MMA).
"""

import functools
from typing import Optional, Tuple

import flydsl.compiler as flyc
import flydsl.expr as fx
import torch
from flydsl.expr import arith
from flydsl.expr.typing import AddressSpace, PointerType
from torch.distributed import ProcessGroup

from primus_turbo.flydsl.mega.fp8.dispatch_prologue import dispatch_prologue
from primus_turbo.flydsl.mega.fp8.gemm_helper import (
    emit_for,
    emit_if_then,
    make_value_attrs,
    run_compiled,
)
from primus_turbo.flydsl.mega.fp8.gemm_mxfp8_tile import (
    BLOCK_K,
    gemm_mxfp8_nt_tile,
)
from primus_turbo.flydsl.mega.fp8.lds_repack import _emit_lds_repack
from primus_turbo.flydsl.mega.fp8.prims import (
    _BLOCK_THREADS,
    _WARP,
    atomic_add,
    l2_invalidate,
    l2_writeback,
    ld,
    st,
)
from primus_turbo.flydsl.mega.fp8.quant import quantize_rowwise_mxfp8_flydsl
from primus_turbo.flydsl.mega.fp8.symm_buffer import (
    SymLayout,
    get_symm_buffer_for_mega_moe,
    sym_layout_key,
)
from primus_turbo.flydsl.utils.buffer_ops import (
    buffer_load,
    buffer_store,
    create_buffer_resource,
    create_buffer_resource_from_addr,
)
from primus_turbo.flydsl.utils.prims import (
    _readfirstlane_i32,
    cast,
    ceildiv,
    read_clock,
    spin_timed_out,
)

_H_NUM_TILE_BLOCKS = 11  # appended by this module: the per-call real-tile count
_H_ORIGIN_RANK = 12  # appended by this module: per-call pool row -> owning rank
_H_ORIGIN_SLOT = 13  # appended by this module: per-call pool row -> owning topk slot

_FUSED_COMPILED: dict = {}  # (shape key) -> compiled launch; see run_compiled


def extend_handle(prologue_handle, symm, pool_rows: Optional[int] = None) -> tuple:
    """Append this module's three per-call handle slots (indices 11-13) to a ``dispatch_prologue``
    handle. Every caller of ``dispatch_grouped_gemm_mxfp8`` must do this first; the plain prologue
    handle stops at index 10.

    All three are snapshots of shared symm scratch, so they belong to THIS call: the next prologue
    overwrites meta_scalars AND resets the whole origin_rank / origin_slot region, while the backward
    reuses this handle long after that. num_tile_blocks is the real-tile count; origin_rank /
    origin_slot map each pool row back to the rank and topk slot that sent it, which is what the
    L1-dgrad push needs to return the row to its owner. Stream-ordered D2D copies, no host sync.
    (bf16 does the same with pool_src_slot.)

    ``pool_rows`` (default: the whole pool) keeps only that prefix of the two row maps; it must
    cover this call's block_m-padded rows.
    """
    rows = symm.num_max_pool_tokens if pool_rows is None else int(pool_rows)
    return tuple(prologue_handle) + (
        symm.meta_scalars[1:2].clone(),
        symm.origin_rank[:rows].clone(),
        symm.origin_slot[:rows].clone(),
    )


def _make_fwd_shared_storage_coalesce(BLOCK_M, BLOCK_N, tile_ps):
    """fp8 8-buffer LDS ping-pong (A/B cur/next x0/1, gemm role) + a ps_tile int32 scratch for the
    preshuffle role's coalesced LDS transpose. flydsl allows only ONE SharedAllocator per kernel, so
    both regions share one struct; gemm & preshuffle are distinct blocks so never use both at once
    (extra ~14 KB @ K=7168 -> still 1 block/CU). Mirrors the bwd fork's coalesce storage."""
    LDS_BLOCK_M = BLOCK_M // 2
    LDS_BLOCK_N = BLOCK_N // 2
    a_lds = LDS_BLOCK_M * BLOCK_K
    b_lds = LDS_BLOCK_N * BLOCK_K

    @fx.struct
    class SharedStorageCoalesce:
        A_lds_cur_0: fx.Array[fx.Float8E4M3FN, a_lds, 16]
        A_lds_cur_1: fx.Array[fx.Float8E4M3FN, a_lds, 16]
        A_lds_next_0: fx.Array[fx.Float8E4M3FN, a_lds, 16]
        A_lds_next_1: fx.Array[fx.Float8E4M3FN, a_lds, 16]
        B_lds_cur_0: fx.Array[fx.Float8E4M3FN, b_lds, 16]
        B_lds_cur_1: fx.Array[fx.Float8E4M3FN, b_lds, 16]
        B_lds_next_0: fx.Array[fx.Float8E4M3FN, b_lds, 16]
        B_lds_next_1: fx.Array[fx.Float8E4M3FN, b_lds, 16]
        ps_tile: fx.Array[fx.Int32, tile_ps, 16]

    return SharedStorageCoalesce


@functools.lru_cache(maxsize=4)
def _make_epoch_bump(add_dispatch, add_ps):
    """Single-block device kernel: flip the dispatch flag parity, bump dispatch/preshuffle
    expected[new_parity]. Launched on the dispatch stream just before the main kernel so the
    comm->preshuffle (dispatch_flag) and preshuffle->gemm (preshuffle_flag) gates self-reset (no
    host synchronize()+barrier(), no cross-call reset race). Mirrors the bf16 dispatch epoch bump,
    plus a second (preshuffle) counter for the fp8-only preshuffle role."""

    @flyc.kernel(name="mega_fp8_dispatch_epoch_bump_kernel", known_block_size=[_BLOCK_THREADS, 1, 1])
    def epoch_bump_kernel(PARITY: fx.Tensor, DISP_EXP: fx.Tensor, PS_EXP: fx.Tensor):
        if fx.thread_idx.x == fx.Int32(0):
            parity_res = create_buffer_resource(PARITY, max_size=True)
            disp_res = create_buffer_resource(DISP_EXP, max_size=True)
            ps_res = create_buffer_resource(PS_EXP, max_size=True)
            new_parity = buffer_load(parity_res, fx.Int32(0), vec_width=1, dtype=fx.T.i64) ^ fx.Int64(1)
            buffer_store(new_parity, parity_res, fx.Int32(0))
            idx = cast(new_parity, fx.T.i32)
            new_disp = buffer_load(disp_res, idx, vec_width=1, dtype=fx.T.i64) + fx.Int64(add_dispatch)
            buffer_store(new_disp, disp_res, idx)
            new_ps = buffer_load(ps_res, idx, vec_width=1, dtype=fx.T.i64) + fx.Int64(add_ps)
            buffer_store(new_ps, ps_res, idx)

    return epoch_bump_kernel


# ── COMM role: the cross-rank fp8 token push ──────────────────────────────────────────────────
# Warp-per-token geometry; hidden % 1024 == 0 (fp8 b128 push) and % 128 (MXFP8). The combine's
# counterpart lives in its own kernel file the same way (``combine_copy_fp8_tile``).

_VEC_I32 = 4  # 4 x i32 = 16B / lane (b128 XGMI)


def _peer_addr(local_base, offsets_resource, dst_rank):
    return local_base + buffer_load(offsets_resource, dst_rank, vec_width=1, dtype=fx.T.i64)


def dispatch_fp8_copy_tile(
    *,
    thread_index,
    hidden_size,
    num_max_pool_tokens,
    xq_resource,  # pre-quant fp8 tokens int32 [T, hidden//4]
    xs_resource,  # raw E8M0 scales int32 [T, hidden//128]
    expert_send_dst_rank_resource,
    expert_send_dst_row_resource,
    expert_send_count_resource,
    expert_send_offset_resource,
    dispatched_token_idx_resource,
    pool_fp8_base,  # sym_layout.pool_fp8_ptr
    pool_scale_base,  # RAW: sym_layout.pool_scale_ptr ; BROADCAST: sym_layout.pool_scale_ps_ptr
    pool_offsets_resource,
    dispatch_flag_base,
    dispatch_flag_offsets_resource,
    bank,
    world_size,
):
    """Push one comm task's PRE-QUANTIZED fp8 rows (16B/lane b128) and RAW E8M0 scales into the
    peer's ``pool_fp8`` / ``pool_scale``, then release and signal its scoreboard.

    Tokens are quantized once on the source rather than in-push, which keeps both stores coalesced
    and the push XGMI-bound. Blocks take multiple tasks each so the preshuffle/gemm roles overlap;
    the raw scale is transposed to ScaleS2R on the destination by the preshuffle role."""
    assert hidden_size % 1024 == 0, f"fp8 token push needs hidden % 1024 == 0, got {hidden_size}"
    n_warps = _BLOCK_THREADS // _WARP
    hidden_i32 = hidden_size // 4  # fp8 row: hidden bytes -> i32 words
    cols_per_warp_i32 = _WARP * _VEC_I32  # 256
    chunk_count = hidden_i32 // cols_per_warp_i32  # = hidden // 1024
    scale_i32 = hidden_size // 128  # raw E8M0 row: hidden//32 bytes -> i32 words (=K128); 4 micro-blocks/word
    assert scale_i32 <= _WARP, f"raw scale row {scale_i32} i32 > warp {_WARP} (hidden > 8192 unsupported)"

    warp_id = thread_index // fx.Int32(_WARP)
    lane_id = thread_index % fx.Int32(_WARP)

    def _task_band(region_base, destination_rank, dest_row_start, token_count, row_bytes):
        # The peer pool can pass 4 GiB, past what one descriptor's 32-bit offset reaches, so each
        # task's descriptor starts at its own first row (64-bit) and spans only its rows, clipped
        # at the pool's end so rows past the capacity are still dropped by the hardware.
        base = _peer_addr(region_base, pool_offsets_resource, destination_rank)
        base = _readfirstlane_i32(base + cast(dest_row_start, fx.T.i64) * fx.Int64(row_bytes))
        rows_left = fx.Int32(num_max_pool_tokens) - dest_row_start
        rows = arith.select(token_count < rows_left, token_count, rows_left)
        rows = arith.select(rows > fx.Int32(0), rows, fx.Int32(0))
        nrec = _readfirstlane_i32(rows * fx.Int32(row_bytes))
        return create_buffer_resource_from_addr(base, num_records_bytes=nrec)

    def load_task(task_index):
        destination_rank = buffer_load(expert_send_dst_rank_resource, task_index, vec_width=1, dtype=fx.T.i32)
        dest_row_start = buffer_load(expert_send_dst_row_resource, task_index, vec_width=1, dtype=fx.T.i32)
        source_offset = buffer_load(expert_send_offset_resource, task_index, vec_width=1, dtype=fx.T.i32)
        token_count = buffer_load(expert_send_count_resource, task_index, vec_width=1, dtype=fx.T.i32)
        peer_pool = _task_band(pool_fp8_base, destination_rank, dest_row_start, token_count, hidden_size)
        peer_pscale = _task_band(
            pool_scale_base, destination_rank, dest_row_start, token_count, hidden_size // 32
        )
        return destination_rank, dest_row_start, source_offset, token_count, peer_pool, peer_pscale

    def copy_rows(source_offset, peer_pool, peer_pscale, token_count):
        # warp-strided over the task's rows: warp w takes rows w, w+n_warps, ...
        local_count = (token_count - warp_id + fx.Int32(n_warps - 1)) // fx.Int32(n_warps)

        def _row(i):
            row_index = warp_id + i * fx.Int32(n_warps)
            source_row = buffer_load(
                dispatched_token_idx_resource, source_offset + row_index, vec_width=1, dtype=fx.T.i32
            )
            vals = []
            for c in fx.range_constexpr(chunk_count):
                col = fx.Int32(c * cols_per_warp_i32) + lane_id * fx.Int32(_VEC_I32)
                vals.append(
                    buffer_load(
                        xq_resource,
                        source_row * fx.Int32(hidden_i32) + col,
                        vec_width=_VEC_I32,
                        dtype=fx.T.i32,
                    )
                )
            for c in fx.range_constexpr(chunk_count):
                col = fx.Int32(c * cols_per_warp_i32) + lane_id * fx.Int32(_VEC_I32)
                buffer_store(vals[c], peer_pool, row_index * fx.Int32(hidden_i32) + col)

            def _one_scale():
                sv = buffer_load(
                    xs_resource, source_row * fx.Int32(scale_i32) + lane_id, vec_width=1, dtype=fx.T.i32
                )
                buffer_store(sv, peer_pscale, row_index * fx.Int32(scale_i32) + lane_id)

            emit_if_then(lane_id < fx.Int32(scale_i32), _one_scale)

        emit_for(local_count, _row)

    def dispatch_tile(task_index):
        # A block owns whole tasks -- the caller rotates it over them -- so no task is split.
        dst_rank, dest_row_start, source_offset, token_count, peer_pool, peer_pscale = load_task(task_index)
        copy_rows(source_offset, peer_pool, peer_pscale, token_count)
        fx.rocdl.s_waitcnt(0)
        # Device-scope release before the flag: without it the peer can observe the signal ahead of
        # the rows it announces.
        l2_writeback()
        fx.gpu.barrier()

        def _signal():
            # One +1 to the peer's dispatch_flag[bank + local_expert]. The task table is dense
            # [local_expert][dst_rank], so each dst expert receives exactly num_ranks of them and
            # reaches the cumulative expected -- no host-reset scoreboard needed.
            df_address = _peer_addr(dispatch_flag_base, dispatch_flag_offsets_resource, dst_rank)
            local_expert = task_index // fx.Int32(world_size)
            atomic_add(df_address, bank + local_expert, fx.Int64(1), scope="sys")

        emit_if_then(thread_index == fx.Int32(0), _signal)

    return dispatch_tile


@functools.lru_cache(maxsize=64)
def _compile(
    out_features,
    hidden_size,
    num_max_pool_tokens,
    BLOCK_M,
    BLOCK_N,
    num_dispatch_cu,
    num_preshuffle_cu,
    num_comm,
    num_ranks,
    G,
    blgp=0,
    waves_per_eu=2,
    agpr_alloc=0,
    out_fp16=False,
    GROUP_M=4,
    num_gemm_cu=None,
):
    K = hidden_size
    N = out_features
    assert num_max_pool_tokens % BLOCK_M == 0, "num_max_pool_tokens must be a multiple of BLOCK_M"
    assert N % BLOCK_N == 0, "out_features must be a multiple of BLOCK_N"
    assert K % 128 == 0 and K >= 256, f"mxfp8 needs K % 128 == 0 and K >= 256, got K={K}"
    assert K % 1024 == 0, f"clean fp8 push needs hidden % 1024 == 0, got K={K}"
    K128 = K // 128
    # A role is dropped by asking for zero of its blocks, not by a flag: num_dispatch_cu=0 removes the
    # PUSH, num_preshuffle_cu=0 the transpose, num_gemm_cu=0 the tile compute. That is how a profile
    # run isolates one leg -- the same vocabulary the combine kernel uses, rather than a flag per
    # combination. Any of them makes the OUTPUT WRONG: they exist to time a leg, not to compute one.
    # Each also drops the gate that WAITS on the dropped role, since its flag would never arrive:
    # COMM -> dispatch_flag -> PRESHUFFLE -> preshuffle_flag -> GEMM is a one-way chain.
    assert num_dispatch_cu >= 0 and num_preshuffle_cu >= 0, "role sizes are counts, or 0 for off"
    assert num_gemm_cu in (None, 0), (
        f"num_gemm_cu={num_gemm_cu}: the GEMM role is one workgroup per tile, so its block count is "
        "derived from the routing; only 0 (drop the compute) is accepted"
    )
    _no_comm = num_dispatch_cu == 0
    _no_ps = num_preshuffle_cu == 0
    _no_gemm = num_gemm_cu == 0
    KT_PS = K128 if (K128 % 8 == 0 and 64 * K128 <= 16384) else 8
    assert (64 * KT_PS) % _BLOCK_THREADS == 0, f"PS tile {64 * KT_PS} not divisible by {_BLOCK_THREADS}"
    assert BLOCK_M % 64 == 0, "coalesced preshuffle needs BLOCK_M % 64 == 0"
    _n_ps_chunks = ceildiv(K128, KT_PS)
    _n_ps_groups = BLOCK_M // 64
    TILE_PS = 64 * KT_PS
    SharedStorage = _make_fwd_shared_storage_coalesce(BLOCK_M, BLOCK_N, TILE_PS)
    n_blocks = N // BLOCK_N
    worst_case_tiles = num_max_pool_tokens // BLOCK_M
    _comm_cu = num_dispatch_cu
    _gemm_base = _comm_cu + num_preshuffle_cu  # gemm tiles come after comm+ps
    _grid_size = _gemm_base + worst_case_tiles * n_blocks
    # ScaleS2R broadcast layout (pack=1): per 64-row group, K128 x 64 lanes x 4 dwords.
    _ps_bytes_per_row = K128 * 64 * 4 * 4 // 64
    _ps_rounds = 0 if _no_ps else (worst_case_tiles + num_preshuffle_cu - 1) // num_preshuffle_cu

    @flyc.kernel(name="dispatch_grouped_gemm_mxfp8_kernel", known_block_size=[_BLOCK_THREADS, 1, 1])
    def dispatch_grouped_gemm_mxfp8_kernel(
        XQ: fx.Tensor,  # fp8 tokens int32 view [T, K//4] flattened (comm reads)
        XS: fx.Tensor,  # raw E8M0 scales int32 view [T, K//128] (comm reads)
        EXPERT_SEND_DST_RANK: fx.Tensor,
        EXPERT_SEND_DST_ROW: fx.Tensor,
        EXPERT_SEND_COUNT: fx.Tensor,
        EXPERT_SEND_OFFSET: fx.Tensor,
        DISPATCHED_TOKEN_IDX: fx.Tensor,
        sym_layout: SymLayout,
        WEIGHTS: fx.Tensor,  # fp8 weights viewed int8 [G*N*K] flattened
        WEIGHT_SCALE_PS: fx.Tensor,  # host-preshuffled weight E8M0 (ScaleBComb b_sp, int32)
        POOL_SCALE_PS: fx.Tensor,  # local pool E8M0 in ScaleS2R broadcast layout a_sp (int32)
        OUTPUT: fx.Tensor,  # bf16 [rows, N], rows >= num_tile_blocks * BLOCK_M
        TILE_TO_GROUP: fx.Tensor,
        EXPECTED: fx.Tensor,  # (unused after epoch migration; kept for handle-plumbing stability)
        NUM_TILE_BLOCKS: fx.Tensor,
        DISP_PARITY: fx.Tensor,
        DISP_EXPECTED: fx.Tensor,
        PS_EXPECTED: fx.Tensor,
        c_n: fx.Int32,
    ):
        thread_index = fx.thread_idx.x
        block_index, _b, _c = fx.block_idx
        comm_block_count = fx.Int32(_comm_cu)
        gemm_base = fx.Int32(_gemm_base)
        lds = fx.SharedAllocator().allocate(SharedStorage).peek()

        # ---- epoch: parity picks the flag bank; expected[parity] is the cumulative spin target ----
        disp_parity_res = create_buffer_resource(DISP_PARITY, max_size=True)
        disp_expected_res = create_buffer_resource(DISP_EXPECTED, max_size=True)
        ps_expected_res = create_buffer_resource(PS_EXPECTED, max_size=True)
        disp_parity = cast(buffer_load(disp_parity_res, fx.Int32(0), vec_width=1, dtype=fx.T.i64), fx.T.i32)
        bank_offset = disp_parity * fx.Int32(worst_case_tiles)
        expected_dispatch = buffer_load(disp_expected_res, disp_parity, vec_width=1, dtype=fx.T.i64)
        expected_ps = buffer_load(ps_expected_res, disp_parity, vec_width=1, dtype=fx.T.i64)
        dispatch_flag_local = sym_layout.dispatch_flag_ptr
        preshuffle_flag_local = sym_layout.preshuffle_flag_ptr

        xq_res = create_buffer_resource(XQ, max_size=True)
        xs_res = create_buffer_resource(XS, max_size=True)
        esr = create_buffer_resource(EXPERT_SEND_DST_RANK, max_size=True)
        esrow = create_buffer_resource(EXPERT_SEND_DST_ROW, max_size=True)
        escnt = create_buffer_resource(EXPERT_SEND_COUNT, max_size=True)
        esoff = create_buffer_resource(EXPERT_SEND_OFFSET, max_size=True)
        dti = create_buffer_resource(DISPATCHED_TOKEN_IDX, max_size=True)
        group_resource = create_buffer_resource(TILE_TO_GROUP, max_size=True)
        num_tile_blocks_resource = create_buffer_resource(NUM_TILE_BLOCKS, max_size=True)

        dispatch_tile = dispatch_fp8_copy_tile(
            thread_index=thread_index,
            hidden_size=hidden_size,
            num_max_pool_tokens=num_max_pool_tokens,
            xq_resource=xq_res,
            xs_resource=xs_res,
            expert_send_dst_rank_resource=esr,
            expert_send_dst_row_resource=esrow,
            expert_send_count_resource=escnt,
            expert_send_offset_resource=esoff,
            dispatched_token_idx_resource=dti,
            pool_fp8_base=sym_layout.pool_fp8_ptr,
            pool_scale_base=sym_layout.pool_scale_ptr,  # RAW E8M0 region
            pool_offsets_resource=create_buffer_resource_from_addr(
                sym_layout.offsets_ptr, num_records_bytes=num_ranks * 8
            ),
            dispatch_flag_base=sym_layout.dispatch_flag_ptr,
            dispatch_flag_offsets_resource=create_buffer_resource_from_addr(
                sym_layout.signal_offsets_ptr, num_records_bytes=num_ranks * 8
            ),
            bank=bank_offset,
            world_size=num_ranks,
        )

        if block_index < comm_block_count:
            if not _no_comm:
                # ---- COMM role: this block owns tasks {comm_idx, comm_idx+comm_cu, ...} ----
                comm_idx = block_index
                local_task_count = ceildiv(fx.Int32(num_comm) - comm_idx, comm_block_count)
                for task_iteration in range(local_task_count):
                    dispatch_tile(comm_idx + task_iteration * comm_block_count)
        elif block_index < gemm_base:
            if not _no_ps:
                # ---- PRESHUFFLE role ----
                ps_index = block_index - comm_block_count
                real_tiles = buffer_load(num_tile_blocks_resource, fx.Int32(0), vec_width=1, dtype=fx.T.i32)
                for _r in range(_ps_rounds):
                    block_m_ps = ps_index + fx.Int32(_r * num_preshuffle_cu)
                    if block_m_ps < real_tiles:
                        # Both scale planes are addressed from this tile's first row in 64-bit,
                        # so the repack's 32-bit offsets only span one tile.
                        tile_row0 = cast(block_m_ps, fx.T.i64) * fx.Int64(BLOCK_M)
                        a_scale_raw_res = create_buffer_resource_from_addr(
                            _readfirstlane_i32(sym_layout.pool_scale_ptr + tile_row0 * fx.Int64(K // 32)),
                            num_records_bytes=BLOCK_M * (K // 32),
                        )
                        ps_res = create_buffer_resource_from_addr(
                            _readfirstlane_i32(
                                sym_layout.pool_scale_ps_ptr + tile_row0 * fx.Int64(_ps_bytes_per_row)
                            ),
                            num_records_bytes=BLOCK_M * _ps_bytes_per_row,
                        )
                        expert_ps = buffer_load(group_resource, block_m_ps, vec_width=1, dtype=fx.T.i32)
                        if (not _no_comm) and thread_index == fx.Int32(0):
                            spin_start = read_clock()
                            sig = ld(
                                dispatch_flag_local, bank_offset + expert_ps, scope="sys", dtype=fx.T.i64
                            )
                            while sig != expected_dispatch:
                                fx.rocdl.s_sleep(fx.Int32(2))
                                if spin_timed_out(spin_start):
                                    fx.printf(
                                        "MEGA mxfp8 preshuffle gate timeout: block={} expert={} sig={} exp={}\n",
                                        block_m_ps,
                                        expert_ps,
                                        sig,
                                        expected_dispatch,
                                    )
                                    spin_start = read_clock()
                                sig = ld(
                                    dispatch_flag_local,
                                    bank_offset + expert_ps,
                                    scope="sys",
                                    dtype=fx.T.i64,
                                )
                            # ACQUIRE for the peer-pushed raw pool_scale: rd_cm=1 (sc0) is group scope
                            # and still hits a stale line in this CU's vector L1, so one lane drops it
                            # here, as the GEMM role does below.
                            l2_invalidate()
                            fx.rocdl.s_waitcnt(fx.Int32(0))
                        fx.gpu.barrier()
                        # The transpose doubles as this role's release: st_cm=16 writes pool_scale_ps
                        # through, so no device-wide l2_writeback handoff is needed.
                        for _g in range(_n_ps_groups):
                            grp = fx.Int32(_g)
                            for _c in range(_n_ps_chunks):
                                _emit_lds_repack(
                                    True,
                                    grp,
                                    fx.Int32(_c * KT_PS),
                                    lds.ps_tile,
                                    a_scale_raw_res,
                                    ps_res,
                                    BLOCK_M,
                                    K128,
                                    KT_PS,
                                    thread_index,
                                    _BLOCK_THREADS,
                                    rd_cm=1,
                                    st_cm=16,
                                )
                                fx.gpu.barrier()
                        fx.rocdl.s_waitcnt(fx.Int32(0))
                        fx.gpu.barrier()
                        if thread_index == fx.Int32(0):
                            st(preshuffle_flag_local, bank_offset + block_m_ps, expected_ps, scope="sys")
        else:
            if not _no_gemm:
                # ---- GEMM role ----
                tile_index = block_index - gemm_base
                real_tiles = buffer_load(num_tile_blocks_resource, fx.Int32(0), vec_width=1, dtype=fx.T.i32)
                real_grid = real_tiles * fx.Int32(n_blocks)
                if tile_index < real_grid:
                    num_pid_in_group = fx.Int32(GROUP_M * n_blocks)
                    group_id = tile_index // num_pid_in_group
                    pid_in_group = tile_index % num_pid_in_group
                    first_pid_m = group_id * fx.Int32(GROUP_M)
                    remaining_m = real_tiles - first_pid_m
                    group_size_m = arith.select(
                        remaining_m < fx.Int32(GROUP_M), remaining_m, fx.Int32(GROUP_M)
                    )
                    block_m = first_pid_m + (pid_in_group % group_size_m)
                    block_n = pid_in_group // group_size_m
                    # OUTPUT may hold only the real rows, so bound by them, not by the pool.
                    c_m_real = real_tiles * fx.Int32(BLOCK_M)
                    if (not _no_ps) and thread_index == fx.Int32(0):
                        spin_start = read_clock()
                        signal = ld(preshuffle_flag_local, bank_offset + block_m, scope="sys", dtype=fx.T.i64)
                        while signal != expected_ps:
                            fx.rocdl.s_sleep(fx.Int32(2))
                            if spin_timed_out(spin_start):
                                fx.printf(
                                    "MEGA mxfp8 GEMM gate timeout: block={} signal={} exp={}\n",
                                    block_m,
                                    signal,
                                    expected_ps,
                                )
                                spin_start = read_clock()
                            signal = ld(
                                preshuffle_flag_local, bank_offset + block_m, scope="sys", dtype=fx.T.i64
                            )
                    fx.gpu.barrier()
                    # ACQUIRE for the peer-pushed pool rows / preshuffled A-scale. `buffer_inv sc1`
                    # invalidates the CU's vector L1 and the XCD's L2, both shared by the whole
                    # workgroup, so ONE lane covers every wave; the barrier then releases the rest.
                    # Per-wave instead costs 2.362 vs 2.169 ms (2.149 incoherent bound) -- the price
                    # is issue serialization on the L2 port, not eviction of the B weights.
                    if thread_index == fx.Int32(0):
                        l2_invalidate()
                        fx.rocdl.s_waitcnt(fx.Int32(0))
                    fx.gpu.barrier()

                    g_idx = buffer_load(group_resource, block_m, vec_width=1, dtype=fx.T.i32)
                    pool_ptr_ty = PointerType.get(
                        elem_ty=fx.T.i8, address_space=AddressSpace.Global, alignment=16
                    )
                    # Only the base address is read: the tile rebases A per tile in 64-bit, so the
                    # extent stays a placeholder rather than P * K, which int32 cannot hold.
                    pool_fp8 = fx.make_view(
                        fx.inttoptr(pool_ptr_ty, sym_layout.pool_fp8_ptr),
                        fx.make_layout(0x40000000, 1),
                    )
                    gemm_mxfp8_nt_tile(
                        pool_fp8,
                        POOL_SCALE_PS,
                        WEIGHTS,
                        WEIGHT_SCALE_PS,
                        OUTPUT,
                        c_m_real,
                        c_n,
                        lds,
                        block_m,
                        block_n,
                        K=K,
                        BLOCK_M=BLOCK_M,
                        BLOCK_N=BLOCK_N,
                        G=G,
                        group_idx=g_idx,
                        blgp=blgp,
                        out_fp16=out_fp16,
                    )

    @flyc.jit
    def launch(
        XQ,
        XS,
        EXPERT_SEND_DST_RANK,
        EXPERT_SEND_DST_ROW,
        EXPERT_SEND_COUNT,
        EXPERT_SEND_OFFSET,
        DISPATCHED_TOKEN_IDX,
        sym_layout,
        WEIGHTS,
        WEIGHT_SCALE_PS,
        POOL_SCALE_PS,
        OUTPUT,
        TILE_TO_GROUP,
        EXPECTED,
        NUM_TILE_BLOCKS,
        DISP_PARITY,
        DISP_EXPECTED,
        PS_EXPECTED,
        c_n: int,
        stream: fx.Stream,
    ):
        # Same-stream ordering is what makes the bumped parity/expected visible to the kernel.
        _make_epoch_bump(int(num_ranks), 1)(DISP_PARITY, DISP_EXPECTED, PS_EXPECTED).launch(
            grid=(1, 1, 1), block=(_BLOCK_THREADS, 1, 1), stream=stream
        )
        dispatch_grouped_gemm_mxfp8_kernel(
            XQ,
            XS,
            EXPERT_SEND_DST_RANK,
            EXPERT_SEND_DST_ROW,
            EXPERT_SEND_COUNT,
            EXPERT_SEND_OFFSET,
            DISPATCHED_TOKEN_IDX,
            sym_layout,
            WEIGHTS,
            WEIGHT_SCALE_PS,
            POOL_SCALE_PS,
            OUTPUT,
            TILE_TO_GROUP,
            EXPECTED,
            NUM_TILE_BLOCKS,
            DISP_PARITY,
            DISP_EXPECTED,
            PS_EXPECTED,
            fx.Int32(c_n),
            value_attrs=make_value_attrs(waves_per_eu, agpr_alloc, "512,512"),
        ).launch(grid=(_grid_size, 1, 1), block=(_BLOCK_THREADS, 1, 1), stream=stream)

    return launch


def dispatch_grouped_gemm_mxfp8(
    x: torch.Tensor,
    w1_fp8: tuple,
    handle,
    sym_layout,
    symm,
    *,
    num_dispatch_cu: int = 16,
    num_preshuffle_cu: int = 16,
    BM: int = 256,
    BN: int = 256,
    GROUP_M: int = 4,
    out_dtype: torch.dtype = torch.bfloat16,
    num_gemm_cu: Optional[int] = None,
    pool_rows: Optional[int] = None,
    x_fp8: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
) -> torch.Tensor:
    """Fused fp8 dispatch PUSH + grouped mxfp8 L1 GEMM (comm/preshuffle/gemm pipeline).

    Rowwise-quantizes the bf16 ``x`` [T, K] in one host-side launch (skipped when ``x_fp8``, that
    quant's ``(xq, xs)``, is given), then runs the comm|preshuffle|gemm overlap. The output holds
    ``pool_rows`` rows (default: the whole pool), which must cover the handle's real tiles. ``num_dispatch_cu`` / ``num_preshuffle_cu`` are used as given; each
    entry above passes its own measured pair. Nothing is searched here, and a first-call search is not
    worth reviving: the ranks are still compiling then, so candidates measured 0.8% apart against a ~5%
    steady-state gap and picked differently per run, which made fwd-only bimodal at 5.09-5.37 ms. The
    gates self-reset via the device epoch bump (``_make_epoch_bump``), whose tensors ride on ``symm``.

    The three role sizes are also how a profile run isolates one leg -- ``num_dispatch_cu=0`` drops the
    PUSH, ``num_preshuffle_cu=0`` the transpose, ``num_gemm_cu=0`` the tile compute -- so there is no
    flag per combination. Any of them makes the OUTPUT WRONG."""
    assert x.dtype == torch.bfloat16, f"activation must be bf16, got {x.dtype}"
    # All three come from prepare_dispatch_weight_fp8 at the op layer: this kernel derives no weight
    # state and caches none, so it cannot go stale behind an optimizer step.
    w1q, WEIGHTS, weight_scale_ps = w1_fp8
    (
        expert_send_dst_rank,
        expert_send_dst_row,
        expert_send_count,
        expert_send_offset,
        dispatched_token_idx,
        *_rest,
    ) = handle
    tile_to_expert = handle[7]
    expected_count = handle[8]

    G, N, K = w1q.shape
    T, Kx = x.shape
    assert Kx == K, f"token K={Kx} != weight K={K}"
    num_comm = int(expert_send_dst_rank.numel())
    num_ranks = int(sym_layout.num_ranks)
    num_max_pool_tokens = int(sym_layout.num_max_pool_tokens)
    blgp = 1 if w1q.dtype == torch.float8_e5m2 else 0
    out_fp16 = out_dtype == torch.float16
    c_n = N

    rows = num_max_pool_tokens if pool_rows is None else int(pool_rows)
    assert rows <= num_max_pool_tokens and rows % BM == 0, (
        f"pool_rows {rows} must be a multiple of BM={BM} within the pool ({num_max_pool_tokens})"
    )

    dev = x.device
    xq, xs = quantize_rowwise_mxfp8_flydsl(x) if x_fp8 is None else x_fp8
    xs = xs.view(torch.float8_e8m0fnu)
    xq_c = xq if xq.is_contiguous() else xq.contiguous()
    xs_c = xs if xs.is_contiguous() else xs.contiguous()
    if xs_c.dtype != torch.uint8:
        xs_c = xs_c.view(torch.uint8)
    XQ = xq_c.view(torch.int32)
    XS = xs_c.view(torch.int32)
    pool_scale_ps = symm.pool_scale_ps  # local broadcast a_sp (preshuffle role writes it)

    # The real-tile count must come off the handle, not the shared symm scratch the prologue wrote
    # it into: a call that reuses a handle (the backward) would otherwise pair its own tile table
    # with whatever count the most recent prologue left there.
    num_tile_blocks = handle[_H_NUM_TILE_BLOCKS]
    # Fresh per call, not shared scratch: l1 is the SwiGLU backward's input, so it must survive to
    # this layer's backward, and sharing lets the next layer's forward overwrite it first. Invisible
    # with one MoE layer -- 2 layers over 20 steps drifted 1.52 in loss against bf16 vs 0.07 for one.
    output = torch.empty((rows, N), dtype=out_dtype, device=dev)

    # _compile is lru_cached, so re-asking per candidate split costs one compile each, then nothing.
    def _make_raw(dc, pc):
        return _compile(
            N,
            K,
            num_max_pool_tokens,
            BM,
            BN,
            int(dc),
            int(pc),
            int(num_comm),
            int(num_ranks),
            int(G),
            blgp=blgp,
            out_fp16=out_fp16,
            GROUP_M=int(GROUP_M),
            num_gemm_cu=num_gemm_cu,
        )

    args = (
        XQ,
        XS,
        expert_send_dst_rank,
        expert_send_dst_row,
        expert_send_count,
        expert_send_offset,
        dispatched_token_idx,
        sym_layout,
        WEIGHTS,
        weight_scale_ps,
        pool_scale_ps,
        output,
        tile_to_expert,
        expected_count,
        num_tile_blocks,
        symm._disp_parity,
        symm._disp_expected,
        symm._ps_expected,
        c_n,
        torch.cuda.current_stream(),
    )

    def _run(dc, pc):
        ck = (
            N,
            K,
            num_max_pool_tokens,
            BM,
            BN,
            int(dc),
            int(pc),
            int(num_comm),
            int(num_ranks),
            int(G),
            blgp,
            out_fp16,
            int(GROUP_M),
            num_gemm_cu,
            sym_layout_key(sym_layout),
        )
        run_compiled(_FUSED_COMPILED, ck, _make_raw(dc, pc), *args)

    _run(num_dispatch_cu, num_preshuffle_cu)
    return output


_POOL_ROWS_HOST: dict = {}  # device -> pinned int32 [world] target of the pool-rows readback


def _start_pool_rows_readback(pool_rows_per_rank: torch.Tensor):
    """Queue the D2H of the prologue's per-rank pool rows -> ``(host, done_event)``."""
    host = _POOL_ROWS_HOST.get(pool_rows_per_rank.device)
    if host is None or host.numel() != pool_rows_per_rank.numel():
        host = torch.empty(pool_rows_per_rank.numel(), dtype=torch.int32, pin_memory=True)
        _POOL_ROWS_HOST[pool_rows_per_rank.device] = host
    host.copy_(pool_rows_per_rank, non_blocking=True)
    done = torch.cuda.Event()
    done.record()
    return host, done


def dispatch_l1_fwd_mxfp8_flydsl_kernel(
    x: torch.Tensor,
    w1_fp8: tuple,
    group: ProcessGroup,
    *,
    topk_idx: torch.Tensor,
    topk_weights: torch.Tensor,
    BM: int = 256,
    BN: int = 256,
    num_dispatch_cu: int = 16,
    num_preshuffle_cu: int = 16,
    num_gemm_cu: Optional[int] = None,
) -> Tuple[torch.Tensor, tuple, torch.Tensor, Tuple[torch.Tensor, torch.Tensor]]:
    """Forward L1: build the symm workspace from ``topk_idx``, dispatch-PUSH ``x``, and run the
    grouped mxfp8 NT fc1 GEMM -> ``l1``. Fp8 sibling of ``dispatch_grouped_gemm_bf16_flydsl_kernel``.

    ``w1_fp8`` is the fc1 3-tuple from ``prepare_dispatch_weight_fp8``. This direction OWNS the
    routing: it runs the prologue and returns the handle every later stage of the step rides on --
    SwiGLU, the L2, and both dgrads. See ``dispatch_l2_dgrad_mxfp8_flydsl_kernel`` for the backward,
    which is the same NT op over that handle.

    Returns ``(l1, handle, dispatch_weights, pool_x_fp8)``. ``dispatch_weights`` and ``pool_x_fp8``
    are LIVE views into the shared symm pool -- clone them before a later stage overwrites them.
    ``handle[_H_NUM_TILE_BLOCKS]`` is the device real-tile count, which bounds the SwiGLU
    epilogue's rows.

    The dispatched row counts are read back once after the prologue (a D2H, like DeepEP's notify;
    the token quant runs while the host waits), and ``l1``, the handle's row maps and both views are
    sized to this rank's block_m-padded rows. The row count of everything returned is
    ``l1.shape[0]``. The pool holds the worst-case routing (``symm_buffer._pool_capacity``); a rank
    receiving more than a smaller live pool holds raises a RuntimeError."""
    w1q = w1_fp8[0]
    G, world = w1q.shape[0], group.size()
    T, H = x.shape
    I = w1q.shape[1] // 2
    K = topk_idx.shape[-1]
    symm = get_symm_buffer_for_mega_moe(
        group,
        num_experts=G * world,
        num_max_tokens_per_rank=T,
        num_topk=K,
        hidden=H,
        intermediate_hidden=I,
        block_m=BM,
        block_n=BN,
        use_mxfp8=True,
    )
    sym_layout = symm.make_sym_layout()
    capacity = symm.num_max_pool_tokens
    pool_rows_per_rank = torch.empty(world, dtype=torch.int32, device=x.device)
    prologue_handle = dispatch_prologue(
        topk_idx,
        topk_weights,
        sym_layout=sym_layout,
        num_tokens=T,
        num_topk=K,
        num_experts=G * world,
        world_size=world,
        rank=symm.rank,
        experts_per_rank=G,
        block_m=BM,
        num_max_pool_tokens=capacity,
        pool_rows_per_rank=pool_rows_per_rank,
    )
    host, done = _start_pool_rows_readback(pool_rows_per_rank)
    x_fp8 = quantize_rowwise_mxfp8_flydsl(x)
    done.synchronize()
    rows_all = host.tolist()
    # Every rank read the same table, so every rank raises together instead of some hanging.
    if max(rows_all) > capacity:
        raise RuntimeError(
            f"mega MoE fp8 dispatch: rank {rows_all.index(max(rows_all))} receives {max(rows_all)} "
            f"block_m-padded rows, more than the pool capacity {capacity}"
        )
    # at least one block so no per-call grid is empty when a rank receives nothing
    rows = max(rows_all[symm.rank], BM)
    handle = extend_handle(prologue_handle, symm, rows)
    l1 = dispatch_grouped_gemm_mxfp8(
        x,
        w1_fp8,
        handle,
        sym_layout,
        symm,
        num_dispatch_cu=num_dispatch_cu,
        num_preshuffle_cu=num_preshuffle_cu,
        BM=BM,
        BN=BN,
        num_gemm_cu=num_gemm_cu,
        pool_rows=rows,
        x_fp8=x_fp8,
    )
    return l1, handle, symm.weight_recv_buf[:rows], (symm.pool_fp8[:rows], symm.pool_scale[:rows])


def dispatch_l2_dgrad_mxfp8_flydsl_kernel(
    dy: torch.Tensor,
    w2t_fp8: tuple,
    handle: tuple,
    *,
    BM: int = 256,
    BN: int = 256,
    num_dispatch_cu: int = 24,
    num_preshuffle_cu: int = 8,
    num_gemm_cu: Optional[int] = None,
    pool_rows: Optional[int] = None,
) -> Tuple[torch.Tensor, Tuple[torch.Tensor, torch.Tensor]]:
    """Backward L2 dgrad: dispatch-PUSH ``dy`` and run ``grad_swiglu = dy @ w2`` -- the same NT op the
    forward runs, only the input and weight differ.

    ``w2t_fp8`` is the ``w2^T`` 3-tuple from ``prepare_dispatch_weight_fp8``. Takes the FORWARD's
    ``handle`` and must, so dy retraces x's routing: this direction runs no prologue and derives no
    routing of its own. Its N=I carries half the forward's FLOPs against the same push bytes, which is
    why its COMM/PRESHUFFLE default hands more of the grid to comm than the forward's does.

    Returns ``(grad_swiglu, pool_dy_fp8)``. ``pool_dy_fp8`` is a LIVE view into the shared symm pool
    -- the rowwise-fp8 dy that dW2's ``a`` operand reads -- so clone it before a later stage
    overwrites it. Both span ``pool_rows`` rows (default: the whole pool); pass the forward's
    ``l1.shape[0]``."""
    symm = get_symm_buffer_for_mega_moe()  # live buffer the forward built
    sym_layout = symm.make_sym_layout()
    rows = symm.num_max_pool_tokens if pool_rows is None else int(pool_rows)
    grad_swiglu = dispatch_grouped_gemm_mxfp8(
        dy,
        w2t_fp8,
        handle,
        sym_layout,
        symm,
        num_dispatch_cu=num_dispatch_cu,
        num_preshuffle_cu=num_preshuffle_cu,
        BM=BM,
        BN=BN,
        num_gemm_cu=num_gemm_cu,
        pool_rows=rows,
    )
    return grad_swiglu, (symm.pool_fp8[:rows], symm.pool_scale[:rows])
