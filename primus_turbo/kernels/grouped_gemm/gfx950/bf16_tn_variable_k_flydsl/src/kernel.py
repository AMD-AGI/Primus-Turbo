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

"""The device code: the tile with its software pipeline, the kernel that gives every workgroup its tile, and the
launch.

One workgroup is 8 waves, 2 along m by 4 along n, and computes one tile of 256 x 256 of one group's output. How
many K steps it runs is the length of the group, read on the GPU. Each operand half has two LDS stages:
while the MFMAs of step k read one, the copy of step k + 2 goes into the one that step k - 1 left. Loads past the end
of the group give zeros, so the loop runs whole chunks of ``CHUNK`` steps.
"""

import flydsl.compiler as flyc
import flydsl.expr as fx
import torch
from flydsl.expr import arith, const_expr, range_constexpr, rocdl
from flydsl.expr.primitive import get_iter, ptrtoint
from flydsl.expr.typing import Vector as Vec

from primus_turbo.common.flydsl.prims.prims import _i64

from .helpers import (
    GlobalToLds,
    LdsColumnsToRegs,
    Mfma,
    StoreC,
    column_offsets,
    emit_for,
    emit_if_then,
    group_of_rank,
    load_offset,
    open_rows,
    rank_by_length,
    tile_block_mn,
    wait_barrier,
    xcd_band_remap,
)

BLOCK_K = 64  # K of one step
BLOCK_M = BLOCK_N = 256
HALF = 128
CHUNK = 4  # K steps; even, so that the LDS stages are back in their places after a chunk
NUM_XCD, XCD_BAND = 8, 32  # see xcd_band_remap
GROUP_M = 4  # row blocks of a band, see tile_block_mn
TILES_A, TILES_B = 4, 2  # tiles of 16 x 16 a wave computes in one quadrant
ROUNDS = HALF // 64


def make_storage():
    size = 8 * ROUNDS * GlobalToLds.CHUNK // 2  # elements of one half

    @fx.struct
    class SharedStorage:
        A_lds_cur_0: fx.Array[fx.BFloat16, size, 16]
        A_lds_cur_1: fx.Array[fx.BFloat16, size, 16]
        A_lds_next_0: fx.Array[fx.BFloat16, size, 16]
        A_lds_next_1: fx.Array[fx.BFloat16, size, 16]
        B_lds_cur_0: fx.Array[fx.BFloat16, size, 16]
        B_lds_cur_1: fx.Array[fx.BFloat16, size, 16]
        B_lds_next_0: fx.Array[fx.BFloat16, size, 16]
        B_lds_next_1: fx.Array[fx.BFloat16, size, 16]

    return SharedStorage


def compute_tile(
    A, B, C, group, block_m, block_n, first_k, end_k, lds, m, n, G, M, N, elem_ty, trans_c, persistent
):
    """Tile (``block_m``, ``block_n``) of ``group``, whose rows of ``A`` and ``B`` are [first_k, end_k). ``m`` and ``n`` are ``M`` and
    ``N`` as arguments of the kernel."""
    lane_id = fx.thread_idx.x % 64
    wave_id = fx.thread_idx.x // 64
    wave_m = wave_id // 4
    wave_n = wave_id % 4
    length = end_k - first_k
    # 64-bit: where the rows start in the operands, and their size, in bytes
    a_first, b_first = _i64(first_k) * fx.Int64(M * 2), _i64(first_k) * fx.Int64(N * 2)
    a_size = _i64(length) * _i64(m) * fx.Int64(2)
    b_size = _i64(length) * _i64(n) * fx.Int64(2)
    a_div = fx.logical_divide(open_rows(A, a_first, a_size), fx.make_layout(1, 1))
    b_div = fx.logical_divide(open_rows(B, b_first, b_size), fx.make_layout(1, 1))
    a_offsets = column_offsets(lane_id, wave_id, M, ROUNDS)
    b_offsets = column_offsets(lane_id, wave_id, N, ROUNDS)
    a_off = (block_m * BLOCK_M, block_m * BLOCK_M + HALF)
    b_off = (block_n * BLOCK_N, block_n * BLOCK_N + HALF)
    a_step = fx.Int32(BLOCK_K) * m
    b_step = fx.Int32(BLOCK_K) * n

    mfma = Mfma(TILES_A, TILES_B, elem_ty)
    a_s2r, b_s2r = LdsColumnsToRegs(wave_m, TILES_A), LdsColumnsToRegs(wave_n, TILES_B)
    a_g2s = GlobalToLds(a_div, a_offsets, ROUNDS, wave_id)
    b_g2s = GlobalToLds(b_div, b_offsets, ROUNDS, wave_id)
    store_c = StoreC(C, G, M, N, elem_ty)
    if trans_c:
        store_c.open_transposed()

    # Memory carries the accumulators over the dynamic loop: the compiler turns it into registers.
    layout = fx.make_layout(4, 1)
    acc = [[fx.make_rmem_tensor(layout, fx.Float32) for _ in range(TILES_A * TILES_B)] for _ in range(4)]
    for quadrant in acc:
        for reg in quadrant:
            fx.memref_store_vec(mfma.zero_value, reg)

    # (row half, column half) of a quadrant -> whether the wave has output there; None for always
    row, col = block_m * BLOCK_M + wave_m * 64, block_n * BLOCK_N + wave_n * 32
    mask_m, mask_n = M % BLOCK_M != 0, N % BLOCK_N != 0
    live_m = (row < M, row + HALF < M) if mask_m else (None, None)
    live_n = (col < N, col + HALF < N) if mask_n else (None, None)
    live = []
    for q in range(4):
        parts = [p for p in (live_m[q // 2], live_n[q % 2]) if p is not None]
        live.append(arith.andi(*parts) if len(parts) == 2 else parts[0] if parts else None)

    def mma(q, a, b, live):
        def then():
            values = mfma.call(a, b, [Vec(fx.memref_load_vec(reg)) for reg in acc[q]])
            for value, reg in zip(values, acc[q]):
                fx.memref_store_vec(value, reg)

        if live[q] is None:
            then()
        else:
            emit_if_then(live[q], then)

    cur = (lds.A_lds_cur_0, lds.A_lds_cur_1, lds.B_lds_cur_0, lds.B_lds_cur_1)
    nxt = (lds.A_lds_next_0, lds.A_lds_next_1, lds.B_lds_next_0, lds.B_lds_next_1)

    def fill():
        """Steps 0 and 1; the last copy of step 1 is the first of the K loop."""
        a0, a1, b0, b1 = cur
        wait_barrier(0)
        b_g2s.load(b0, b_off[0] + 0 * b_step)
        a_g2s.load(a0, a_off[0] + 0 * a_step)
        b_g2s.load(b1, b_off[1] + 0 * b_step)
        a_g2s.load(a1, a_off[1] + 0 * a_step)
        # The waves of the lower rows wait once more here, and the others run one barrier ahead of them. A
        # workgroup with another tile after this one cannot: its next loads would overwrite LDS still being read.
        if persistent:
            rocdl.s_barrier()
        else:
            emit_if_then(wave_m == 1, rocdl.s_barrier)
        wait_barrier(2 * ROUNDS)
        a0, a1, b0, b1 = nxt
        b_g2s.load(b0, b_off[0] + 1 * b_step)
        a_g2s.load(a0, a_off[0] + 1 * a_step)
        b_g2s.load(b1, b_off[1] + 1 * b_step)
        wait_barrier(3 * ROUNDS)

    def chunk(index, live):
        """``CHUNK`` steps, with the MFMAs of the quadrants that are ``live``."""
        (a_cur0, a_cur1, b_cur0, b_cur1), (a_next0, a_next1, b_next0, b_next1) = cur, nxt
        for j in range_constexpr(CHUNK):
            k = index * CHUNK + j
            b0 = b_s2r.load(b_cur0)
            a0 = a_s2r.load(a_cur0)
            a_g2s.load(a_next1, a_off[1] + (k + 1) * a_step)
            rocdl.s_barrier()
            rocdl.sched_barrier(0)
            mma(0, a0, b0, live)
            rocdl.sched_barrier(0)
            rocdl.s_barrier()
            b1 = b_s2r.load(b_cur1)
            b_g2s.load(b_cur0, b_off[0] + (k + 2) * b_step)
            rocdl.s_barrier()
            rocdl.sched_barrier(0)
            mma(1, a0, b1, live)
            rocdl.sched_barrier(0)
            rocdl.s_barrier()
            a1 = a_s2r.load(a_cur1)
            rocdl.s_barrier()
            rocdl.sched_barrier(0)
            mma(2, a1, b0, live)
            rocdl.sched_barrier(0)
            rocdl.s_barrier()
            # both copies of step k + 2 here, the one needed first first: earlier they would only wait
            a_g2s.load(a_cur0, a_off[0] + (k + 2) * a_step)
            b_g2s.load(b_cur1, b_off[1] + (k + 2) * b_step)
            wait_barrier(3 * ROUNDS)
            rocdl.sched_barrier(0)
            mma(3, a1, b1, live)
            rocdl.sched_barrier(0)
            rocdl.s_barrier()
            a_cur0, a_next0 = a_next0, a_cur0
            a_cur1, a_next1 = a_next1, a_cur1
            b_cur0, b_next0 = b_next0, b_cur0
            b_cur1, b_next1 = b_next1, b_cur1

    emit_if_then(length > 0, fill)  # a group without rows only stores zeros
    steps = (length + (BLOCK_K - 1)) // BLOCK_K
    chunks = (steps + (CHUNK - 1)) // CHUNK

    # Only the tiles on the edge of the output test per quadrant. All waves take the same way: the barriers match.
    inside, edge = None, None
    if mask_m:
        inside = (block_m + 1) * BLOCK_M <= fx.Int32(M)
        edge = (block_m + 1) * BLOCK_M > fx.Int32(M)
    if mask_n:
        inside_n = (block_n + 1) * BLOCK_N <= fx.Int32(N)
        edge_n = (block_n + 1) * BLOCK_N > fx.Int32(N)
        inside = inside_n if inside is None else arith.andi(inside, inside_n)
        edge = edge_n if edge is None else arith.ori(edge, edge_n)
    always = [None] * 4
    if inside is None:
        emit_for(chunks, lambda index: chunk(index, always))
    else:
        emit_if_then(inside, lambda: emit_for(chunks, lambda index: chunk(index, always)))
        emit_if_then(edge, lambda: emit_for(chunks, lambda index: chunk(index, live)))

    frags = [[Vec(fx.memref_load_vec(reg)) for reg in quadrant] for quadrant in acc]
    if trans_c:
        row, col = block_m * BLOCK_M + wave_m * 64, block_n * BLOCK_N + wave_n * 32
        corners = ((row, col), (row, col + HALF), (row + HALF, col), (row + HALF, col + HALF))
        for frag, (r, c) in zip(frags, corners):
            for i in range(TILES_A):
                for j in range(TILES_B):
                    acc = frag[i * TILES_B + j]
                    store_c.store_transposed(acc, group, r + i * 16, c + j * 16, mask_m)
    else:
        row, end = group * M + block_m * BLOCK_M + wave_m * 64, (group + 1) * M
        col = block_n * BLOCK_N + wave_n * 32
        for half, at in ((frags[:2], row), (frags[2:], row + HALF)):
            store_c.store(half, at, end, col, TILES_A, TILES_B, mask_n)


def build_launch(M, N, G, elem_ty, trans_c, cap_cu):
    """The launcher. ``cap_cu`` > 0 launches that many workgroups, which take every ``cap_cu``-th tile each, and leaves the
    other CUs free; 0 launches one workgroup per tile."""
    persistent = cap_cu > 0
    blocks_m, blocks_n = -(-M // BLOCK_M), -(-N // BLOCK_N)
    tiles_pg = blocks_m * blocks_n
    tiles = G * tiles_pg
    Storage = make_storage()

    @flyc.kernel(name="kernel_grouped_bf16_variable_k", known_block_size=[512, 1, 1])
    def kernel_grouped(
        A: fx.Tensor,
        B: fx.Tensor,
        C: fx.Tensor,
        group_offs: fx.Tensor,
        group_lens: fx.Tensor,
        m: fx.Int32,
        n: fx.Int32,
    ):
        _ = str(fx.thread_idx.x)
        offs_base = fx.Int64(ptrtoint(get_iter(group_offs)))
        lens_base = fx.Int64(ptrtoint(get_iter(group_lens)))
        lds = fx.SharedAllocator().allocate(Storage).peek()
        rank = rank_by_length(lens_base, G)

        # A function, not the body of the loop: the rewrite of a dynamic loop would take the loaders made
        # in it for loop state.
        def _do_tile(pid):
            tile = xcd_band_remap(pid, tiles, NUM_XCD, XCD_BAND)
            group = group_of_rank(rank, tile // tiles_pg)
            local = tile % tiles_pg
            # bands along the rows of the memory of out
            if const_expr(trans_c):
                block_n, block_m = tile_block_mn(local, blocks_n, blocks_m, GROUP_M)
            else:
                block_m, block_n = tile_block_mn(local, blocks_m, blocks_n, GROUP_M)
            first_k = load_offset(offs_base, group)
            end_k = first_k + load_offset(lens_base, group)
            compute_tile(
                *(A, B, C, group, block_m, block_n, first_k, end_k, lds, m, n),
                *(G, M, N, elem_ty, trans_c, persistent),
            )

        if const_expr(persistent):
            for t in range(fx.block_idx.x, tiles, fx.grid_dim.x):
                _do_tile(t)
        else:
            _do_tile(fx.block_idx.x)

    @flyc.jit
    def launch(
        A: fx.Tensor,
        B: fx.Tensor,
        C: fx.Tensor,
        group_offs: fx.Tensor,
        group_lens: fx.Tensor,
        m: fx.Int32,
        n: fx.Int32,
        stream: fx.Stream,
    ):
        grid = tiles
        if cap_cu > 0:
            cus = torch.cuda.get_device_properties(torch.cuda.current_device()).multi_processor_count
            grid = min(tiles, cap_cu, cus)
        attrs = {"rocdl.waves_per_eu": 2, "rocdl.flat_work_group_size": "512,512"}
        kernel_grouped(A, B, C, group_offs, group_lens, m, n, value_attrs=attrs).launch(
            grid=(fx.Int32(grid), 1, 1), block=(512, 1, 1), stream=stream
        )

    return launch
