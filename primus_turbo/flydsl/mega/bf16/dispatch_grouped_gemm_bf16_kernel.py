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

import functools
from typing import Optional

import flydsl.compiler as flyc
import flydsl.expr as fx
import torch
from flydsl.compiler.ast_rewriter import ASTRewriter
from flydsl.expr import arith, const_expr
from flydsl.expr.typing import AddressSpace, PointerType

from primus_turbo.flydsl.mega.bf16.dispatch_prologue_kernel import (
    DispatchHandle,
    run_dispatch_prologue,
)
from primus_turbo.flydsl.mega.bf16.ep_intranode import (
    _BLOCK_THREADS,
    POST_NORM_BWD_LDS_FLOATS,
    dispatch_bf16_tile,
    post_norm_bwd_rows,
    spin_until_flag_reaches,
)
from primus_turbo.flydsl.mega.bf16.gemm_bf16_kernel import (
    _make_shared_storage,
    gemm_bf16_tile,
)
from primus_turbo.flydsl.mega.bf16.grouped_gemm_bf16_kernel import (
    NUM_LDS_ROW_IDX_ENTRIES,
    grouped_gemm_bf16_variable_k_tile,
)
from primus_turbo.flydsl.mega.bf16.symm_buffer import (
    TOKEN_DTYPE,
    SymBuffer,
    Workspace,
    get_symm_buffer_for_mega_moe,
)
from primus_turbo.flydsl.mega.tune_utils import (
    Config,
    autotune,
)
from primus_turbo.flydsl.utils.buffer_ops import (
    buffer_load,
    buffer_store,
    create_buffer_resource,
    extract_base_index,
)
from primus_turbo.flydsl.utils.gemm_helper import (
    make_bf16_fp16_tile_tensor,
    make_value_attrs,
    xcd_remap_pid,
)
from primus_turbo.flydsl.utils.prims import (
    _readfirstlane_i32,
    atomic_add,
    cast,
    ceildiv,
    ld,
    memory_fence,
)


@ASTRewriter.transform
def _wait_for_expert(thread_index, dispatch_flag_base, flag_idx, dispatch_expected, rank):
    """Block until every sender has pushed the expert at ``flag_idx`` and, by push order, all lower ones."""
    if thread_index == fx.Int32(0):
        spin_until_flag_reaches(dispatch_flag_base, flag_idx, dispatch_expected, "sys", rank, "dispatch")
    fx.gpu.barrier()


def _i64_base(tensor):
    return fx.arith.ArithValue(arith.index_cast(fx.T.i64, extract_base_index(tensor)), signed=True)


@ASTRewriter.transform
def _post_norm_dgrad_prologue(
    thread_index,
    lds,
    block_m,
    block_n,
    token_buffer_ptr,
    num_recv,
    POOL_ROW_TO_RECV_TOKEN,
    NORM_L2,
    NORM_RSTD,
    NORM_ROUTE_WEIGHT,
    NORM_WEIGHT,
    NORM_DL2,
    NORM_GRAD_GATE,
    NORM_DW_PARTIAL,
    NORM_BLOCK_READY,
    rank,
    *,
    BLOCK_M,
    hidden_size,
    n_blocks,
    has_dw,
):
    """A post-norm dgrad tile's prologue, once its expert's dy rows have landed: the norm's backward on this
    tile's slice of the pool block's rows (dl2, grad_gate, a dw partial), published to the block's count; then
    wait for the block's other slices, so the whole block's dl2 is in memory for the tile's A operand."""
    rows_per_tile = ceildiv(BLOCK_M, n_blocks)
    first = fx.Int32(rows_per_tile) * block_n
    left = fx.Int32(BLOCK_M) - first
    count = arith.select(left < fx.Int32(rows_per_tile), left, fx.Int32(rows_per_tile))
    count = arith.select(count < fx.Int32(0), fx.Int32(0), count)
    post_norm_bwd_rows(
        thread_index,
        lds.red,
        block_m * fx.Int32(BLOCK_M) + first,
        count,
        block_m * fx.Int32(n_blocks) + block_n,
        token_buffer_ptr,
        num_recv,
        create_buffer_resource(POOL_ROW_TO_RECV_TOKEN, max_size=True),
        _i64_base(NORM_L2),
        _i64_base(NORM_DL2),
        create_buffer_resource(NORM_RSTD, max_size=True),
        create_buffer_resource(NORM_ROUTE_WEIGHT, max_size=True),
        create_buffer_resource(NORM_WEIGHT, max_size=False, num_records_bytes=hidden_size * 2),
        _i64_base(NORM_GRAD_GATE),
        _i64_base(NORM_DW_PARTIAL),
        hidden_size,
        has_dw,
    )
    # publish the slice once its dl2 stores retired, then wait for the block's other slices
    block_ready_base = _i64_base(NORM_BLOCK_READY)
    fx.rocdl.s_waitcnt(0)
    fx.gpu.barrier()
    fx.rocdl.s_waitcnt(0)
    fx.gpu.barrier()
    if thread_index == fx.Int32(0):
        atomic_add(block_ready_base, block_m, fx.Int64(1))
        spin_until_flag_reaches(
            block_ready_base, block_m, fx.Int64(n_blocks), "agent", rank, "post_norm_slices"
        )
    fx.rocdl.s_waitcnt(0)
    fx.gpu.barrier()
    # the block's dl2 came from other CUs (other XCDs too): drop stale L1 / L2 lines before the tile reads it
    memory_fence(order="acquire", scope="agent")


@functools.lru_cache(maxsize=256)
def _make_kernel(
    out_features,
    hidden_size,
    num_max_pool_tokens,
    BLOCK_M,
    BLOCK_N,
    num_dispatch_cu,
    num_comm,
    nt_vmcnt=3,
    out_fp16=False,
    GROUP_M=1,
    layout="nt",
    trans_c=False,
    G=0,
    num_xcd=8,
    num_ranks=8,
    rank=0,
    num_experts=0,
    num_max_tokens_per_rank=0,
    num_topk=0,
    has_dw=False,
):
    K = hidden_size
    is_tn = layout == "tn"
    # "nn_pn": the post norm's L2 dgrad; each tile first runs the norm's backward on its slice of the pool
    # block's rows (dl2, grad_gate, a dw partial), then, once the block's slices are done, dl2 @ w2[e]
    is_nn_pn = layout == "nn_pn"
    # "dispatch": the comm blocks and one block that waits for every sender; no GEMM role
    is_dispatch_only = layout == "dispatch"
    num_experts_per_rank = num_experts // num_ranks
    assert num_comm % num_ranks == 0 and num_dispatch_cu >= num_ranks, "every dst rank needs a comm block"
    num_chunks = num_dispatch_cu // num_ranks
    # The variable-K tile reads a padded LDS frame; the dense tiles read the unpadded one.
    lds_chunk_stride = 1152 if is_tn else 1024
    SharedStorage = _make_shared_storage(
        BLOCK_M,
        BLOCK_N,
        chunk_stride=lds_chunk_stride,
        num_lds_row_idx_entries=NUM_LDS_ROW_IDX_ENTRIES if is_tn else 0,
        num_red_floats=POST_NORM_BWD_LDS_FLOATS if is_nn_pn else 0,
    )
    assert num_max_pool_tokens % BLOCK_M == 0, "num_max_pool_tokens must be a multiple of BLOCK_M"
    if is_tn:
        OUT_M, OUT_N = hidden_size, out_features
        OUT_M_g, OUT_N_g = (OUT_N, OUT_M) if trans_c else (OUT_M, OUT_N)
        # the variable-K tile masks a ragged OUT_M / OUT_N itself
        N_BLOCKS_M = ceildiv(OUT_M_g, BLOCK_M)
        N_BLOCKS_N = ceildiv(OUT_N_g, BLOCK_N)
        TILES_PER_GROUP = N_BLOCKS_M * N_BLOCKS_N
        TOTAL = G * TILES_PER_GROUP
    elif is_dispatch_only:
        n_blocks = worst_case_tiles = 0
    else:
        gemm_tile = functools.partial(gemm_bf16_tile, "nn" if is_nn_pn else layout, pair_n=not out_fp16)
        # the tile takes a 64- or 128-column tail (n_tail below); other remainders have no feed variant
        assert out_features % BLOCK_N in (0, 64, 128), (
            f"out_features % BLOCK_N must be 0, 64 or 128, got {out_features % BLOCK_N}"
        )
        n_blocks = ceildiv(out_features, BLOCK_N)
        worst_case_tiles = num_max_pool_tokens // BLOCK_M
    num_pool_blocks = num_max_pool_tokens // BLOCK_M
    row_idx_ptr_ty = PointerType.get(elem_ty=fx.T.i32, address_space=AddressSpace.Global, alignment=4)

    @flyc.kernel(name="dispatch_grouped_gemm_kernel", known_block_size=[_BLOCK_THREADS, 1, 1])
    def dispatch_grouped_gemm_kernel(
        INPUT_TOKENS: fx.Tensor,
        EXPERT_SEND_DST_RANK: fx.Tensor,
        EXPERT_SEND_COUNT: fx.Tensor,
        EXPERT_SEND_OFFSET: fx.Tensor,
        DISPATCHED_TOKEN_IDX: fx.Tensor,
        sym_buffer: SymBuffer,
        WEIGHTS: fx.Tensor,
        OUTPUT: fx.Tensor,
        TILE_TO_EXPERT: fx.Tensor,
        NUM_TILE_BLOCKS: fx.Tensor,
        NUM_TOKENS_PER_EXPERT_PREFIX: fx.Tensor,
        NUM_TOKENS_PER_EXPERT: fx.Tensor,
        POOL_ROW_TO_RECV_TOKEN: fx.Tensor,
        DISPATCH_CHUNK_COUNTER: fx.Tensor,
        c_n: fx.Int32,
        out_m_rt: fx.Int32,
        out_n_rt: fx.Int32,
        num_row_idx_entries: fx.Int32,
        DISPATCH_PARITY: fx.Tensor,
        DISPATCH_EXPECTED: fx.Tensor,
        NORM_L2: fx.Tensor,
        NORM_RSTD: fx.Tensor,
        NORM_ROUTE_WEIGHT: fx.Tensor,
        NORM_WEIGHT: fx.Tensor,
        NORM_DL2: fx.Tensor,
        NORM_GRAD_GATE: fx.Tensor,
        NORM_DW_PARTIAL: fx.Tensor,
        NORM_BLOCK_READY: fx.Tensor,
    ):
        thread_index = fx.thread_idx.x
        block_index, _b, _c = fx.block_idx
        comm_block_count = fx.Int32(num_dispatch_cu)
        lds = fx.SharedAllocator().allocate(SharedStorage).peek()
        # build the layout from explicit dims (bf16 path -> TOKEN_DTYPE), then hoist region
        # pointers before dynamic branches (rewriter can't carry SymBuffer/Workspace)
        workspace = Workspace(
            sym_buffer.get_base_ptr(),
            num_ranks,
            num_experts,
            num_max_tokens_per_rank,
            num_topk,
            hidden_size,
            token_dtype=TOKEN_DTYPE,
        )
        dispatch_flag_base = workspace.get_dispatch_flag_ptr()
        token_buffer_ptr = workspace.get_dispatch_token_buffer_ptr()
        dispatch_token_buffer = make_bf16_fp16_tile_tensor(
            workspace.get_dispatch_token_buffer_ptr(), fx.Int64(0), workspace.num_max_recv_tokens * K
        )
        dispatch_chunk_counter_ptr = extract_base_index(DISPATCH_CHUNK_COUNTER, address_space=1)
        # read epoch (already bumped by the bump kernel): parity -> bank, expected -> spin target
        dispatch_parity_resource = create_buffer_resource(DISPATCH_PARITY, max_size=True)
        dispatch_expected_resource = create_buffer_resource(DISPATCH_EXPECTED, max_size=True)
        dispatch_parity = cast(
            buffer_load(dispatch_parity_resource, fx.Int32(0), vec_width=1, dtype=fx.T.i64), fx.T.i32
        )
        dispatch_bank_offset = dispatch_parity * fx.Int32(num_pool_blocks)
        dispatch_expected = buffer_load(
            dispatch_expected_resource, dispatch_parity, vec_width=1, dtype=fx.T.i64
        )

        input_resource = create_buffer_resource(INPUT_TOKENS, max_size=True)
        expert_send_dst_rank_resource = create_buffer_resource(EXPERT_SEND_DST_RANK, max_size=True)
        expert_send_count_resource = create_buffer_resource(EXPERT_SEND_COUNT, max_size=True)
        expert_send_offset_resource = create_buffer_resource(EXPERT_SEND_OFFSET, max_size=True)
        dispatched_token_idx_resource = create_buffer_resource(DISPATCHED_TOKEN_IDX, max_size=True)
        if const_expr(is_tn):
            num_tokens_per_expert_prefix_ptr = _i64_base(NUM_TOKENS_PER_EXPERT_PREFIX)
            num_tokens_per_expert_ptr = _i64_base(NUM_TOKENS_PER_EXPERT)
        else:
            tile_to_expert_resource = create_buffer_resource(TILE_TO_EXPERT, max_size=True)
            num_tile_blocks_resource = create_buffer_resource(NUM_TILE_BLOCKS, max_size=True)
            pool_row_to_recv_token_base = _i64_base(POOL_ROW_TO_RECV_TOKEN)

        if block_index < comm_block_count:
            # comm blocks past the last full set of chunks stay idle, so each dst rank gets num_chunks
            if block_index < fx.Int32(num_chunks * num_ranks):
                dispatch_bf16_tile(
                    sym_buffer,
                    workspace,
                    thread_index=thread_index,
                    block_index=block_index,
                    hidden_size=hidden_size,
                    input_res=input_resource,
                    expert_send_dst_rank_res=expert_send_dst_rank_resource,
                    expert_send_count_res=expert_send_count_resource,
                    expert_send_offset_res=expert_send_offset_resource,
                    dispatched_token_idx_res=dispatched_token_idx_resource,
                    dispatch_parity=dispatch_parity,
                    dispatch_chunk_counter_ptr=dispatch_chunk_counter_ptr,
                    num_chunks=num_chunks,
                    num_ranks=num_ranks,
                    num_experts_per_rank=num_comm // num_ranks,
                    rank=rank,
                )
        elif const_expr(is_dispatch_only):
            # no GEMM tile waits on the expert flags, so this block holds the launch open until every
            # sender has pushed every expert of this rank: the caller reads the token buffer next
            if block_index == comm_block_count:
                expert = thread_index
                while expert < fx.Int32(num_experts_per_rank):
                    spin_until_flag_reaches(
                        dispatch_flag_base,
                        dispatch_bank_offset + expert,
                        dispatch_expected,
                        "sys",
                        rank,
                        "dispatch_only",
                    )
                    expert = expert + fx.Int32(_BLOCK_THREADS)
        elif const_expr(is_tn):
            tile_index = block_index - comm_block_count
            if tile_index < fx.Int32(TOTAL):
                group_idx = tile_index // fx.Int32(TILES_PER_GROUP)
                local_raw = tile_index % fx.Int32(TILES_PER_GROUP)
                local = xcd_remap_pid(local_raw, TILES_PER_GROUP, num_xcd)
                if const_expr(trans_c):
                    block_n = local // fx.Int32(N_BLOCKS_M)
                    block_m = local % fx.Int32(N_BLOCKS_M)
                else:
                    block_m = local // fx.Int32(N_BLOCKS_N)
                    block_n = local % fx.Int32(N_BLOCKS_N)
                m_start = cast(ld(num_tokens_per_expert_prefix_ptr, group_idx, dtype=fx.T.i64), fx.T.i32)
                num_tokens = cast(ld(num_tokens_per_expert_ptr, group_idx, dtype=fx.T.i64), fx.T.i32)
                # An empty expert has nothing to wait for; the tile itself stores zeros.
                if num_tokens > fx.Int32(0):
                    _wait_for_expert(
                        thread_index,
                        dispatch_flag_base,
                        dispatch_bank_offset + group_idx,
                        dispatch_expected,
                        rank,
                    )
                # the pool is the gathered operand: B for dW1 (trans_c), A otherwise
                if const_expr(trans_c):
                    gemm_a, gemm_b, gemm_out_m, gemm_out_n = (
                        WEIGHTS,
                        dispatch_token_buffer,
                        out_n_rt,
                        out_m_rt,
                    )
                    row_idx_kwargs = {"b_row_idx": POOL_ROW_TO_RECV_TOKEN}
                else:
                    gemm_a, gemm_b, gemm_out_m, gemm_out_n = (
                        dispatch_token_buffer,
                        WEIGHTS,
                        out_m_rt,
                        out_n_rt,
                    )
                    row_idx_kwargs = {"a_row_idx": POOL_ROW_TO_RECV_TOKEN}
                grouped_gemm_bf16_variable_k_tile(
                    gemm_a,
                    gemm_b,
                    OUTPUT,
                    group_idx,
                    block_m,
                    block_n,
                    m_start,
                    m_start + num_tokens,
                    lds,
                    gemm_out_m,
                    gemm_out_n,
                    G=G,
                    OUT_M=OUT_M_g,
                    OUT_N=OUT_N_g,
                    BLOCK_M=BLOCK_M,
                    BLOCK_N=BLOCK_N,
                    out_fp16=out_fp16,
                    lds_chunk_stride=lds_chunk_stride,
                    # the handle's trimmed table, not the heap's: the K loop prefetches row
                    # indices chunks past the last expert, which must read 0, not unmapped memory
                    num_row_idx_entries=num_row_idx_entries,
                    num_gathered_rows=fx.Int32(workspace.num_max_recv_tokens),
                    **row_idx_kwargs,
                )
        else:
            tile_index = block_index - comm_block_count
            real_tiles = buffer_load(num_tile_blocks_resource, fx.Int32(0), vec_width=1, dtype=fx.T.i32)
            real_grid = real_tiles * fx.Int32(n_blocks)
            if tile_index < real_grid:
                num_pid_in_group = fx.Int32(GROUP_M * n_blocks)
                group_id = tile_index // num_pid_in_group
                pid_in_group = tile_index % num_pid_in_group
                first_pid_m = group_id * fx.Int32(GROUP_M)
                remaining_m = real_tiles - first_pid_m
                group_size_m = arith.select(remaining_m < fx.Int32(GROUP_M), remaining_m, fx.Int32(GROUP_M))
                block_m = first_pid_m + (pid_in_group % group_size_m)
                block_n = pid_in_group // group_size_m
                local_expert_idx = buffer_load(tile_to_expert_resource, block_m, vec_width=1, dtype=fx.T.i32)
                _wait_for_expert(
                    thread_index,
                    dispatch_flag_base,
                    dispatch_bank_offset + local_expert_idx,
                    dispatch_expected,
                    rank,
                )

                # A = the whole dispatch token buffer, gathered by row; B/C base = WEIGHTS/OUTPUT tensors.
                out_base = _i64_base(OUTPUT)
                w_base = _i64_base(WEIGHTS)
                # Rebase per-tile B/C/row-index bases in int64; C bounds via HW num_records 0x40000000.
                b_off = cast(local_expert_idx, fx.T.i64) * fx.Int64(K * out_features * 2)
                c_off = cast(block_m, fx.T.i64) * fx.Int64(BLOCK_M * 2) * cast(c_n, fx.T.i64)
                B_tile = make_bf16_fp16_tile_tensor(w_base, b_off, K * out_features)
                C_tile = make_bf16_fp16_tile_tensor(out_base, c_off, 0x40000000)
                row_idx_byte_offset = cast(block_m, fx.T.i64) * fx.Int64(BLOCK_M * 4)
                row_idx_ptr = fx.inttoptr(
                    row_idx_ptr_ty, _readfirstlane_i32(pool_row_to_recv_token_base + row_idx_byte_offset)
                )
                if const_expr(is_nn_pn):
                    _post_norm_dgrad_prologue(
                        thread_index,
                        lds,
                        block_m,
                        block_n,
                        token_buffer_ptr,
                        int(workspace.num_max_recv_tokens),
                        POOL_ROW_TO_RECV_TOKEN,
                        NORM_L2,
                        NORM_RSTD,
                        NORM_ROUTE_WEIGHT,
                        NORM_WEIGHT,
                        NORM_DL2,
                        NORM_GRAD_GATE,
                        NORM_DW_PARTIAL,
                        NORM_BLOCK_READY,
                        rank,
                        BLOCK_M=BLOCK_M,
                        hidden_size=hidden_size,
                        n_blocks=n_blocks,
                        has_dw=has_dw,
                    )
                    # A = the pool block's dl2 rows (dense, in pool order)
                    gemm_tile(
                        make_bf16_fp16_tile_tensor(
                            _i64_base(NORM_DL2),
                            cast(block_m, fx.T.i64) * fx.Int64(BLOCK_M * K * 2),
                            BLOCK_M * K,
                        ),
                        B_tile,
                        C_tile,
                        fx.Int32(BLOCK_M),
                        c_n,
                        lds,
                        fx.Int32(0),
                        block_n,
                        K=K,
                        BLOCK_M=BLOCK_M,
                        BLOCK_N=BLOCK_N,
                        out_fp16=out_fp16,
                        nt_vmcnt=nt_vmcnt,
                        n_tail=out_features % BLOCK_N,
                    )
                else:
                    gemm_tile(
                        dispatch_token_buffer,
                        B_tile,
                        C_tile,
                        fx.Int32(BLOCK_M),
                        c_n,
                        lds,
                        fx.Int32(0),
                        block_n,
                        K=K,
                        BLOCK_M=BLOCK_M,
                        BLOCK_N=BLOCK_N,
                        out_fp16=out_fp16,
                        nt_vmcnt=nt_vmcnt,
                        n_tail=out_features % BLOCK_N,
                        a_row_idx=fx.Tensor(fx.make_view(row_idx_ptr, fx.make_layout(BLOCK_M, 1))),
                    )

    grid_size = num_dispatch_cu + (TOTAL if is_tn else 1 if is_dispatch_only else worst_case_tiles * n_blocks)
    return dispatch_grouped_gemm_kernel, grid_size


@functools.lru_cache(maxsize=4)
def _make_epoch_bump(addend):
    """Single-block kernel: flip parity, bump the new bank's expected by addend."""

    @flyc.kernel(name="mega_bf16_dispatch_epoch_bump_kernel", known_block_size=[_BLOCK_THREADS, 1, 1])
    def epoch_bump_kernel(PARITY: fx.Tensor, EXPECTED: fx.Tensor):
        if fx.thread_idx.x == fx.Int32(0):
            parity_res = create_buffer_resource(PARITY, max_size=True)
            expected_res = create_buffer_resource(EXPECTED, max_size=True)
            new_parity = buffer_load(parity_res, fx.Int32(0), vec_width=1, dtype=fx.T.i64) ^ fx.Int64(1)
            buffer_store(new_parity, parity_res, fx.Int32(0))
            idx = cast(new_parity, fx.T.i32)
            new_exp = buffer_load(expected_res, idx, vec_width=1, dtype=fx.T.i64) + fx.Int64(addend)
            buffer_store(new_exp, expected_res, idx)

    return epoch_bump_kernel


@autotune(
    configs=[Config(num_dispatch_cu=cu, nt_vmcnt=3) for cu in (16, 32, 64)],
    key=[
        "out_features",
        "hidden_size",
        "num_max_pool_tokens",
        "BLOCK_M",
        "BLOCK_N",
        "num_comm",
        "GROUP_M",
        "layout_code",
        "trans_c",
        "G",
        "num_ranks",
    ],
    rep=5,
)
@flyc.jit
def _compiled_dispatch_grouped_gemm(
    INPUT_TOKENS,
    EXPERT_SEND_DST_RANK,
    EXPERT_SEND_COUNT,
    EXPERT_SEND_OFFSET,
    DISPATCHED_TOKEN_IDX,
    sym_buffer,
    WEIGHTS,
    OUTPUT,
    TILE_TO_EXPERT,
    NUM_TILE_BLOCKS,
    NUM_TOKENS_PER_EXPERT_PREFIX,
    NUM_TOKENS_PER_EXPERT,
    POOL_ROW_TO_RECV_TOKEN,
    DISPATCH_CHUNK_COUNTER,
    c_n: int,
    out_m_rt: int,
    out_n_rt: int,
    num_row_idx_entries: int,
    DISPATCH_PARITY,
    DISPATCH_EXPECTED,
    out_features: fx.Constexpr[int],
    hidden_size: fx.Constexpr[int],
    num_max_pool_tokens: fx.Constexpr[int],
    BLOCK_M: fx.Constexpr[int],
    BLOCK_N: fx.Constexpr[int],
    num_comm: fx.Constexpr[int],
    GROUP_M: fx.Constexpr[int],
    layout_code: fx.Constexpr[int],
    trans_c: fx.Constexpr[bool],
    G: fx.Constexpr[int],
    out_fp16: fx.Constexpr[bool],
    num_ranks: fx.Constexpr[int],
    rank: fx.Constexpr[int],
    num_dispatch_cu: fx.Constexpr[int],
    nt_vmcnt: fx.Constexpr[int],
    num_experts: fx.Constexpr[int],
    num_max_tokens_per_rank: fx.Constexpr[int],
    num_topk: fx.Constexpr[int],
    stream: fx.Stream,
    NORM_L2=None,
    NORM_RSTD=None,
    NORM_ROUTE_WEIGHT=None,
    NORM_WEIGHT=None,
    NORM_DL2=None,
    NORM_GRAD_GATE=None,
    NORM_DW_PARTIAL=None,
    NORM_BLOCK_READY=None,
    has_dw: fx.Constexpr[bool] = False,
):
    # layout_code: 0=nt, 1=nn, 2=tn, 3=dispatch only, 4=nn with the post norm's backward; tn uses 2 XCDs, others 8
    layout = ("nt", "nn", "tn", "dispatch", "nn_pn")[int(layout_code)]
    num_xcd = 2 if layout == "tn" else 8
    # bump epoch on device (expected += num_ranks) before the GEMM; same-stream makes it visible
    _make_epoch_bump(int(num_ranks))(DISPATCH_PARITY, DISPATCH_EXPECTED).launch(
        grid=(1, 1, 1), block=(_BLOCK_THREADS, 1, 1), stream=stream
    )
    kernel, grid_size = _make_kernel(
        out_features,
        hidden_size,
        num_max_pool_tokens,
        BLOCK_M,
        BLOCK_N,
        int(num_dispatch_cu),
        int(num_comm),
        nt_vmcnt=int(nt_vmcnt),
        out_fp16=bool(out_fp16),
        GROUP_M=int(GROUP_M),
        layout=layout,
        trans_c=bool(trans_c),
        G=int(G),
        num_xcd=num_xcd,
        num_ranks=int(num_ranks),
        rank=int(rank),
        num_experts=int(num_experts),
        num_max_tokens_per_rank=int(num_max_tokens_per_rank),
        num_topk=int(num_topk),
        has_dw=bool(has_dw),
    )
    kernel(
        INPUT_TOKENS,
        EXPERT_SEND_DST_RANK,
        EXPERT_SEND_COUNT,
        EXPERT_SEND_OFFSET,
        DISPATCHED_TOKEN_IDX,
        sym_buffer,
        WEIGHTS,
        OUTPUT,
        TILE_TO_EXPERT,
        NUM_TILE_BLOCKS,
        NUM_TOKENS_PER_EXPERT_PREFIX,
        NUM_TOKENS_PER_EXPERT,
        POOL_ROW_TO_RECV_TOKEN,
        DISPATCH_CHUNK_COUNTER,
        c_n,
        out_m_rt,
        out_n_rt,
        num_row_idx_entries,
        DISPATCH_PARITY,
        DISPATCH_EXPECTED,
        # layouts without the post norm: any device tensor fills its arguments
        *(DISPATCH_PARITY if t is None else t for t in (NORM_L2, NORM_RSTD, NORM_ROUTE_WEIGHT, NORM_WEIGHT)),
        *(DISPATCH_PARITY if t is None else t for t in (NORM_DL2, NORM_GRAD_GATE, NORM_DW_PARTIAL)),
        DISPATCH_PARITY if NORM_BLOCK_READY is None else NORM_BLOCK_READY,
        value_attrs=make_value_attrs(2, 0, "512,512"),
    ).launch(grid=(grid_size, 1, 1), block=(_BLOCK_THREADS, 1, 1), stream=stream)


_NORM_ARGS = ("L2", "RSTD", "ROUTE_WEIGHT", "WEIGHT", "DL2", "GRAD_GATE", "DW_PARTIAL", "BLOCK_READY")


def _no_post_norm(handle: DispatchHandle) -> dict:
    """The post-norm arguments of a launch without the post norm: any device tensor fills them."""
    return {**{f"NORM_{name}": handle.num_tile_blocks for name in _NORM_ARGS}, "has_dw": False}


def dispatch_grouped_gemm_bf16_flydsl_kernel(
    x: torch.Tensor,
    l1_weights: torch.Tensor,
    group: torch.distributed.group,
    handle: Optional[DispatchHandle] = None,
    topk_idx: Optional[torch.Tensor] = None,
    topk_weights: Optional[torch.Tensor] = None,
    layout: str = "nt",
    BM=256,
    BN=256,
    GROUP_M=4,
    trans_c: bool = False,
    out_dtype: torch.dtype = torch.bfloat16,
):
    """Return ``(output, dispatch_token_buffer, handle)``; the buffer feeds the gathered dW2.

    The nt / nn ``output`` spans the block_m-padded rows dispatched to this rank, which the
    prologue read back and trimmed the handle's row maps to."""
    if handle is None:
        assert layout == "nt" and topk_idx is not None, "handle=None runs the prologue, forward (nt) only"
        handle, _ = run_dispatch_prologue(x, l1_weights, group, topk_idx, topk_weights)
    symm = get_symm_buffer_for_mega_moe()
    num_ranks = symm.num_ranks
    assert x.dtype == torch.bfloat16 and l1_weights.dtype == torch.bfloat16
    hidden_size = x.size(1)
    assert hidden_size == int(symm.hidden), f"x hidden {hidden_size} != SymmBuffer hidden {int(symm.hidden)}"
    num_max_pool_tokens = int(symm.num_max_pool_tokens)
    # Gathered rows address the whole dispatch token buffer with one 32-bit offset.
    buffer_bytes = (symm.num_max_recv_tokens + 1) * hidden_size * 2
    assert buffer_bytes <= 2**31 - 1, "dispatch token buffer exceeds 2 GiB"
    x_i32 = x.contiguous().view(torch.int32)

    assert layout in ("nt", "nn", "tn"), f"unsupported layout {layout}"
    out_fp16 = out_dtype == torch.float16
    layout_code = {"nt": 0, "nn": 1, "tn": 2}[layout]

    # per-layout operand/output prep; all three share one launch below.
    if layout == "tn":
        # tn wgrad: WEIGHTS=rhs activation, contract against the token pool; C is per-group.
        rhs = l1_weights
        OUT_M, OUT_N = (
            hidden_size,
            rhs.size(1),
        )  # _make_kernel wants (out_features, hidden_size)=(OUT_N, OUT_M)
        G = handle.num_tokens_per_expert_prefix.numel() - 1
        out_shape = (G, OUT_N, OUT_M) if trans_c else (G, OUT_M, OUT_N)
        output = torch.empty(out_shape, device=x.device, dtype=out_dtype)
        weight_arg, output_arg = rhs.contiguous(), flyc.from_torch_tensor(output)
        c_n, out_m_rt, out_n_rt = 0, int(OUT_M), int(OUT_N)
        out_features_ce, hidden_size_ce = OUT_N, OUT_M
    else:
        if layout == "nt":
            G, N, K = l1_weights.shape
            weight_flat = l1_weights.reshape(G * N, K).contiguous()
        else:
            G, K, N = l1_weights.shape
            weight_flat = l1_weights.reshape(G * K, N).contiguous()
        assert K == hidden_size, f"weight K={K} != activation K={hidden_size}"
        # the rows dispatched to this rank, which the handle's row maps already span
        output = torch.empty((handle.pool_row_to_route.numel(), N), dtype=x.dtype, device=x.device)
        weight_arg, output_arg = flyc.from_torch_tensor(weight_flat), output
        c_n, out_m_rt, out_n_rt = N, 0, 0
        out_features_ce, hidden_size_ce = N, hidden_size
        G, trans_c = 0, False  # nt/nn grid uses worst_case_tiles; C never transposed

    # epoch tensors are bumped by _make_epoch_bump inside _compiled; just pass them through
    _compiled_dispatch_grouped_gemm(
        x_i32,
        handle.expert_send_dst_rank,
        handle.expert_send_count,
        handle.expert_send_offset,
        handle.dispatched_token_idx,
        symm.get_sym_buffer(),
        weight_arg,
        output_arg,
        handle.tile_to_expert,
        handle.num_tile_blocks,
        handle.num_tokens_per_expert_prefix,
        handle.num_tokens_per_expert,
        handle.pool_row_to_recv_token,
        symm._dispatch_chunk_counter,
        c_n,
        out_m_rt,
        out_n_rt,
        handle.pool_row_to_recv_token.numel(),
        DISPATCH_PARITY=symm._dispatch_parity,
        DISPATCH_EXPECTED=symm._dispatch_expected,
        out_features=int(out_features_ce),
        hidden_size=int(hidden_size_ce),
        num_max_pool_tokens=int(num_max_pool_tokens),
        BLOCK_M=int(BM),
        BLOCK_N=int(BN),
        num_comm=int(handle.expert_send_dst_rank.numel()),
        GROUP_M=int(GROUP_M),
        layout_code=int(layout_code),
        trans_c=bool(trans_c),
        G=int(G),
        out_fp16=bool(out_fp16),
        num_ranks=int(num_ranks),
        rank=int(symm.rank),
        num_experts=int(symm.num_experts),
        num_max_tokens_per_rank=int(symm.num_max_tokens_per_rank),
        num_topk=int(symm.num_topk),
        stream=torch.cuda.current_stream(),
        **_no_post_norm(handle),
    )
    return output, symm.dispatch_token_buffer, handle


# comm blocks of the dispatch-only launch: nothing else runs in it, so the largest of the tuned counts
_NUM_DISPATCH_CU_DISPATCH_ONLY = 64


def dispatch_only_bf16_flydsl_kernel(x: torch.Tensor, handle: DispatchHandle) -> torch.Tensor:
    """Dispatch ``x`` by ``handle`` and return the dispatch token buffer it lands in, in receive order
    (``handle.pool_row_to_recv_token`` maps pool rows to it), once every sender's rows have landed: the
    comm blocks of ``dispatch_grouped_gemm_bf16_flydsl_kernel`` without its GEMM."""
    symm = get_symm_buffer_for_mega_moe()
    assert x.dtype == torch.bfloat16
    hidden_size = x.size(1)
    assert hidden_size == int(symm.hidden), f"x hidden {hidden_size} != SymmBuffer hidden {int(symm.hidden)}"
    buffer_bytes = (symm.num_max_recv_tokens + 1) * hidden_size * 2
    assert buffer_bytes <= 2**31 - 1, "dispatch token buffer exceeds 2 GiB"
    num_experts_per_rank = int(symm.num_experts) // int(symm.num_ranks)
    # no GEMM runs: any device tensor fills the weight and output arguments
    placeholder = handle.num_tile_blocks
    # not autotuned: a rank on the post norm's skewed path calls this while the others run the fused launch, and
    # its trial launches would wait for rows the peers send once
    _compiled_dispatch_grouped_gemm.fn(
        x.contiguous().view(torch.int32),
        handle.expert_send_dst_rank,
        handle.expert_send_count,
        handle.expert_send_offset,
        handle.dispatched_token_idx,
        symm.get_sym_buffer(),
        placeholder,
        placeholder,
        handle.tile_to_expert,
        handle.num_tile_blocks,
        handle.num_tokens_per_expert_prefix,
        handle.num_tokens_per_expert,
        handle.pool_row_to_recv_token,
        symm._dispatch_chunk_counter,
        0,
        0,
        0,
        handle.pool_row_to_recv_token.numel(),
        DISPATCH_PARITY=symm._dispatch_parity,
        DISPATCH_EXPECTED=symm._dispatch_expected,
        out_features=int(hidden_size),
        hidden_size=int(hidden_size),
        num_max_pool_tokens=int(symm.num_max_pool_tokens),
        BLOCK_M=256,
        BLOCK_N=256,
        num_comm=int(handle.expert_send_dst_rank.numel()),
        GROUP_M=4,
        layout_code=3,
        trans_c=False,
        G=num_experts_per_rank,
        out_fp16=False,
        num_ranks=int(symm.num_ranks),
        rank=int(symm.rank),
        num_dispatch_cu=_NUM_DISPATCH_CU_DISPATCH_ONLY,
        nt_vmcnt=3,
        num_experts=int(symm.num_experts),
        num_max_tokens_per_rank=int(symm.num_max_tokens_per_rank),
        num_topk=int(symm.num_topk),
        stream=torch.cuda.current_stream(),
        **_no_post_norm(handle),
    )
    return symm.dispatch_token_buffer


# comm blocks of the dispatch + post-norm dgrad launch (not autotuned: its per-block counters are per call)
_NUM_DISPATCH_CU_POST_NORM_DGRAD = 32


def dispatch_post_norm_dgrad_bf16_flydsl_kernel(
    dy: torch.Tensor,
    handle: DispatchHandle,
    l2: torch.Tensor,
    rstd: torch.Tensor,
    dispatch_weights: torch.Tensor,
    norm_weight: torch.Tensor,
    w2: torch.Tensor,
    need_norm_weight_grad: bool,
):
    """The post norm's L2 dgrad with the dy dispatch in the same launch, as the standard path's dispatch + dgrad:
    each dgrad tile first runs the norm's backward on its slice of its pool block's rows (dl2, the routing-weight
    gradient and a dw partial), then, once all the block's slices are done, the plain NN tile on the block's dl2. Returns ``(grad_act, dl2, grad_gate, d_norm_weight)``:
    ``dl2 @ w2[e]`` per pool block, dl2 (for dW2), the routing-weight gradient per pool row (f32) and the norm
    weight's gradient (None without ``need_norm_weight_grad``)."""
    symm = get_symm_buffer_for_mega_moe()
    assert dy.dtype == torch.bfloat16 and l2.dtype == torch.bfloat16 and w2.dtype == torch.bfloat16
    hidden_size = dy.size(1)
    assert hidden_size == int(symm.hidden), f"dy hidden {hidden_size} != SymmBuffer hidden {int(symm.hidden)}"
    buffer_bytes = (symm.num_max_recv_tokens + 1) * hidden_size * 2
    assert buffer_bytes <= 2**31 - 1, "dispatch token buffer exceeds 2 GiB"
    G, K, N = w2.shape
    assert K == hidden_size, f"w2 hidden {K} != dy hidden {hidden_size}"
    BM, BN = 256, 256
    rows = l2.shape[0]
    n_blocks = (N + BN - 1) // BN
    worst_tiles = int(symm.num_max_pool_tokens) // BM
    grad_act = torch.empty((rows, N), dtype=torch.bfloat16, device=l2.device)
    dl2 = torch.empty_like(l2)
    grad_gate = torch.empty(rows, dtype=torch.float32, device=l2.device)
    # one f32 partial row per tile; tiles past the real blocks never write theirs
    dw_partial = (
        torch.zeros((worst_tiles * n_blocks, hidden_size), dtype=torch.float32, device=l2.device)
        if need_norm_weight_grad
        else grad_gate
    )
    block_ready = torch.zeros(worst_tiles, dtype=torch.int64, device=l2.device)
    _compiled_dispatch_grouped_gemm.fn(
        dy.contiguous().view(torch.int32),
        handle.expert_send_dst_rank,
        handle.expert_send_count,
        handle.expert_send_offset,
        handle.dispatched_token_idx,
        symm.get_sym_buffer(),
        flyc.from_torch_tensor(w2.reshape(G * K, N).contiguous()),
        grad_act,
        handle.tile_to_expert,
        handle.num_tile_blocks,
        handle.num_tokens_per_expert_prefix,
        handle.num_tokens_per_expert,
        handle.pool_row_to_recv_token,
        symm._dispatch_chunk_counter,
        N,
        0,
        0,
        handle.pool_row_to_recv_token.numel(),
        DISPATCH_PARITY=symm._dispatch_parity,
        DISPATCH_EXPECTED=symm._dispatch_expected,
        out_features=int(N),
        hidden_size=int(hidden_size),
        num_max_pool_tokens=int(symm.num_max_pool_tokens),
        BLOCK_M=BM,
        BLOCK_N=BN,
        num_comm=int(handle.expert_send_dst_rank.numel()),
        GROUP_M=4,
        layout_code=4,
        trans_c=False,
        G=0,
        out_fp16=False,
        num_ranks=int(symm.num_ranks),
        rank=int(symm.rank),
        num_dispatch_cu=_NUM_DISPATCH_CU_POST_NORM_DGRAD,
        nt_vmcnt=3,
        num_experts=int(symm.num_experts),
        num_max_tokens_per_rank=int(symm.num_max_tokens_per_rank),
        num_topk=int(symm.num_topk),
        stream=torch.cuda.current_stream(),
        NORM_L2=l2,
        NORM_RSTD=rstd,
        NORM_ROUTE_WEIGHT=dispatch_weights,
        NORM_WEIGHT=norm_weight.contiguous(),
        NORM_DL2=dl2,
        NORM_GRAD_GATE=grad_gate,
        NORM_DW_PARTIAL=dw_partial,
        NORM_BLOCK_READY=block_ready,
        has_dw=bool(need_norm_weight_grad),
    )
    d_norm_weight = dw_partial.sum(0).to(norm_weight.dtype) if need_norm_weight_grad else None
    return grad_act, dl2, grad_gate, d_norm_weight
