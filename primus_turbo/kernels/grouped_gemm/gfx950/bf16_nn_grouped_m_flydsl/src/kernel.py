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

One workgroup is 8 waves, 2 along m by 4 along n, and computes one tile of 256 x 256 of one group's output. The
rows of a tile come from a table (``entry.tile_table``) that cuts the groups on the GPU, so no tile holds rows of two
groups. Each operand half has two LDS stages: while the MFMAs of step k read one, the copy of step k + 2
goes into the one that step k - 1 left.
"""

import flydsl.compiler as flyc
import flydsl.expr as fx
import torch
from flydsl.expr import const_expr, range_constexpr, rocdl
from flydsl.expr.primitive import get_iter, ptrtoint
from flydsl.expr.typing import Vector as Vec

from primus_turbo.common.flydsl.prims.prims import _i64, _lds_barrier, _readfirstlane_i32

from .helpers import (
    GlobalToLds,
    LdsColumnsToRegs,
    LdsToRegs,
    Mfma,
    StoreC,
    column_offsets,
    emit_if_then,
    load_i32,
    row_offsets,
    tile_block_mn,
    tile_view,
    wait_barrier,
    wait_loads,
    xcd_band_remap,
)

BLOCK_K = 64  # K of one step
BLOCK_M = BLOCK_N = 256
HALF = 128
NUM_XCD, XCD_BAND = 8, 32  # see xcd_band_remap


class LdsStages:
    """The two stages of the four operand halves in LDS."""

    SIZE = 128 * BLOCK_K  # elements of one half

    def __init__(self):
        size = self.SIZE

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

        self.lds = fx.SharedAllocator().allocate(SharedStorage).peek()

    def stages(self):
        s = self.lds
        cur = [s.A_lds_cur_0, s.A_lds_cur_1, s.B_lds_cur_0, s.B_lds_cur_1]
        return cur, [s.A_lds_next_0, s.A_lds_next_1, s.B_lds_next_0, s.B_lds_next_1]


def run_pipeline(
    stages,
    a_g2s,
    b_g2s,
    a_s2r,
    b_s2r,
    mfma,
    store_half,
    a_off,
    b_off,
    b_step,
    wave_m,
    K,
    half_n,
    persistent,
    live,
):
    """The K loop of a tile. ``a_off`` / ``b_off``: element offsets of the two halves of each operand, ``b_step``: of one
    K step of ``b``. ``store_half(i, left, right)`` stores rows half i: quadrants [i, 0] and [i, 1].
    ``half_n``: the tile's right half is past the last column, so nothing of it is loaded or computed.
    ``live``: whether the wave has columns inside the output, for the left and for the right half; None for always."""
    steps = K // BLOCK_K
    (a_cur0, a_cur1, b_cur0, b_cur1), (a_next0, a_next1, b_next0, b_next1) = stages.stages()
    rounds_a, rounds_b = a_g2s.n_rounds, b_g2s.n_rounds
    count = mfma.n_tiles_a * mfma.n_tiles_b
    if live is None:
        acc = [[mfma.zero_value] * count for _ in range(4)]
    else:
        # in memory, for the compiler to promote: values that leave a dynamic if cost a register each
        layout = fx.make_layout(4, 1)
        acc = [[fx.make_rmem_tensor(layout, fx.Float32) for _ in range(count)] for _ in range(4)]
        for quadrant in acc:
            for reg in quadrant:
                fx.memref_store_vec(mfma.zero_value, reg)

    def read(q):
        return acc[q] if live is None else [Vec(fx.memref_load_vec(reg)) for reg in acc[q]]

    def accumulate(q, a, b):
        def then():
            for value, reg in zip(mfma.call(a, b, read(q)), acc[q]):
                fx.memref_store_vec(value, reg)

        if live is None:
            acc[q] = mfma.call(a, b, acc[q])
        else:
            emit_if_then(live[q % 2], then)

    def mma(q, a, b):
        rocdl.sched_barrier(0)
        accumulate(q, a, b)
        rocdl.sched_barrier(0)

    b1_rounds = 0 if half_n else rounds_b
    b_g2s.load(b_cur0, b_off[0])
    a_g2s.load(a_cur0, a_off[0])
    if not half_n:
        b_g2s.load(b_cur1, b_off[1])
    a_g2s.load(a_cur1, a_off[1])
    # The waves of the lower rows wait once more here, and the others run one barrier ahead of them. A
    # workgroup with another tile after this one cannot: its next loads would overwrite LDS still being read.
    if persistent:
        rocdl.s_barrier()
    else:
        emit_if_then(wave_m == 1, rocdl.s_barrier)
    wait_barrier(rounds_a + b1_rounds)
    b_g2s.load(b_next0, b_off[0] + b_step)
    a_g2s.load(a_next0, a_off[0] + BLOCK_K)
    if not half_n:
        b_g2s.load(b_next1, b_off[1] + b_step)
    # with 2 steps no loop follows, and nothing else waits for b_next0 before the last step reads it
    wait_barrier(b1_rounds if steps == 2 else rounds_a + rounds_b + b1_rounds)

    for k in range_constexpr(steps - 2):
        b0 = b_s2r.load(b_cur0)
        a0 = a_s2r.load(a_cur0)
        a_g2s.load(a_next1, a_off[1] + (k + 1) * BLOCK_K)
        # The waves one barrier ahead refill b_cur0 right after their next one, which is this one here, and
        # s_barrier waits for no counter: the reads of b0 must be done.
        if persistent:
            rocdl.s_barrier()
        else:
            _lds_barrier()
        mma(0, a0, b0)
        rocdl.s_barrier()
        if not half_n:
            b1 = b_s2r.load(b_cur1)
        b_g2s.load(b_cur0, b_off[0] + (k + 2) * b_step)
        if not half_n:
            rocdl.s_barrier()
            mma(1, a0, b1)
            rocdl.s_barrier()
        a1 = a_s2r.load(a_cur1)
        a_g2s.load(a_cur0, a_off[0] + (k + 2) * BLOCK_K)
        rocdl.s_barrier()
        mma(2, a1, b0)
        if half_n:
            wait_barrier(rounds_a + rounds_b)
            wait_loads(rounds_a)
        else:
            rocdl.s_barrier()
            b_g2s.load(b_cur1, b_off[1] + (k + 2) * b_step)
            wait_barrier(2 * rounds_a + rounds_b)
            mma(3, a1, b1)
            rocdl.s_barrier()
            wait_loads(3)
        a_cur0, a_next0 = a_next0, a_cur0
        a_cur1, a_next1 = a_next1, a_cur1
        b_cur0, b_next0 = b_next0, b_cur0
        b_cur1, b_next1 = b_next1, b_cur1

    # the last but one
    b0 = b_s2r.load(b_cur0)
    a0 = a_s2r.load(a_cur0)
    rocdl.s_barrier()
    mma(0, a0, b0)
    rocdl.s_barrier()
    if not half_n:
        b1 = b_s2r.load(b_cur1)
        rocdl.s_barrier()
        mma(1, a0, b1)
        rocdl.s_barrier()
    a1 = a_s2r.load(a_cur1)
    rocdl.s_barrier()
    mma(2, a1, b0)
    rocdl.s_barrier()
    b0 = b_s2r.load(b_next0)
    a_g2s.load(a_next1, a_off[1] + (steps - 1) * BLOCK_K)
    if not half_n:
        rocdl.s_barrier()
        mma(3, a1, b1)
        rocdl.s_barrier()

    # the last
    wait_barrier(0)
    a0 = a_s2r.load(a_next0)
    mma(0, a0, b0)
    rocdl.s_barrier()
    if not half_n:
        b1 = b_s2r.load(b_next1)
        rocdl.s_barrier()
        mma(1, a0, b1)
        rocdl.s_barrier()
    # the upper rows are done: their stores overlap with the MFMAs of the lower ones
    store_half(0, read(0), None if half_n else read(1))
    a1 = a_s2r.load(a_next1)
    rocdl.s_barrier()
    rocdl.sched_barrier(0)
    accumulate(2, a1, b0)
    if not half_n:
        accumulate(3, a1, b1)
    rocdl.sched_barrier(0)
    rocdl.s_barrier()
    store_half(1, read(2), None if half_n else read(3))


def compute_tile(A, B, C, c_m, c_n, stages, block_n, K, N, elem_ty, persistent):
    """The tile of ``A``'s and ``C``'s first 256 rows and the 256 columns of block ``block_n``."""
    lane_id = fx.thread_idx.x % 64
    wave_id = fx.thread_idx.x // 64
    wave_m = wave_id // 4
    wave_n = wave_id % 4
    narrow_waves = wave_id // 2, wave_id % 2
    rounds = HALF // 64
    n_tail = N % BLOCK_N
    b_off = (block_n * BLOCK_N, block_n * BLOCK_N + HALF)
    b_step = BLOCK_K * c_n

    a_div = fx.logical_divide(fx.rocdl.make_buffer_tensor(A, max_size=False), fx.make_layout(1, 1))
    b_div = fx.logical_divide(fx.rocdl.make_buffer_tensor(B, max_size=False), fx.make_layout(1, 1))
    a_offsets = row_offsets(lane_id, wave_id, K, rounds)
    b_offsets = column_offsets(lane_id, wave_id, c_n, rounds)
    a_g2s = GlobalToLds(a_div, a_offsets, rounds, wave_id)
    store_c = StoreC(C, c_m, c_n, elem_ty)

    def body(half_n, narrow=False, mask=False, live=None):
        """``narrow``, for at most 64 columns: the waves are 4 x 2 with 2 x 2 tiles of 16 x 16 each, not 2 x 4 with 4 x 2."""
        w_m, w_n, tiles_a = (*narrow_waves, 2) if narrow else (wave_m, wave_n, 4)
        b_g2s = GlobalToLds(b_div, b_offsets, 1 if narrow else rounds, wave_id)

        def store_half(i, left, right):
            row, col = w_m * (tiles_a * 16) + i * HALF, block_n * BLOCK_N + w_n * 32
            store_c.store((left,) if half_n else (left, right), row, col, tiles_a, 2, mask)

        a_s2r, b_s2r = LdsToRegs(w_m, tiles_a), LdsColumnsToRegs(w_n, 2)
        run_pipeline(
            *(stages, a_g2s, b_g2s, a_s2r, b_s2r, Mfma(tiles_a, 2, elem_ty), store_half),
            *((0, HALF * K), b_off, b_step, wave_m, K, half_n, persistent, live),
        )

    if n_tail == 0:
        body(False)
        return
    # The last column block has a body of its own, which leaves out what is past the last column.
    first = block_n * BLOCK_N + wave_n * 32
    live = (first < c_n, first + HALF < c_n)
    half_n = n_tail <= HALF
    if (n_tail + 31) // 32 == 2:
        last = dict(narrow=True, mask=n_tail % 32 != 0)
    else:
        last = dict(mask=True, live=live)
    emit_if_then((block_n + 1) * BLOCK_N <= c_n, lambda: body(False))
    emit_if_then((block_n + 1) * BLOCK_N > c_n, lambda: body(half_n, **last))


def build_launch(m_tiles, N, K, G, group_m, elem_ty, cap_cu):
    """The launcher for ``m_tiles`` row blocks in all groups. ``cap_cu`` > 0 launches that many workgroups, which
    take every ``cap_cu``-th tile each, and leaves the other CUs free; 0 launches one workgroup per tile."""
    persistent = cap_cu > 0
    blocks_n = (N + BLOCK_N - 1) // BLOCK_N
    tiles = m_tiles * blocks_n
    slab = N * K  # elements of one group's b

    @flyc.kernel(name="kernel_grouped_bf16_nn", known_block_size=[512, 1, 1])
    def kernel_grouped(A: fx.Tensor, B: fx.Tensor, C: fx.Tensor, table: fx.Tensor, c_n: fx.Int32):
        table_base = fx.Int64(ptrtoint(get_iter(table)))
        lds = LdsStages()

        # A function, not the body of the loop: the rewrite of a dynamic loop would take the loaders made
        # in it for loop state.
        def _do_tile(pid):
            tile = xcd_band_remap(pid, tiles, NUM_XCD, XCD_BAND)
            block_m, block_n = tile_block_mn(tile, m_tiles, blocks_n, group_m)
            entry = block_m * fx.Int32(3)
            group = load_i32(table_base, entry)
            row = load_i32(table_base, entry + fx.Int32(1))
            rows = _readfirstlane_i32(load_i32(table_base, entry + fx.Int32(2)))
            a_base = fx.Int64(ptrtoint(get_iter(A)))
            b_base = fx.Int64(ptrtoint(get_iter(B)))
            c_base = fx.Int64(ptrtoint(get_iter(C)))
            # bounded by the tile's own rows: the last tile of a group is short
            a_tile = tile_view(a_base, _i64(row) * fx.Int64(K * 2), rows * fx.Int32(K))
            b_tile = tile_view(b_base, _i64(group) * fx.Int64(slab * 2), slab)
            c_tile = tile_view(c_base, _i64(row) * fx.Int64(2) * _i64(c_n), rows * fx.Int32(N))
            compute_tile(a_tile, b_tile, c_tile, rows, c_n, lds, block_n, K, N, elem_ty, persistent)

        if const_expr(persistent):
            for t in range(fx.block_idx.x, tiles, fx.grid_dim.x):
                _do_tile(t)
        else:
            _do_tile(fx.block_idx.x)

    @flyc.jit
    def launch(A: fx.Tensor, B: fx.Tensor, C: fx.Tensor, table: fx.Tensor, c_n: fx.Int32, stream: fx.Stream):
        grid = tiles
        if cap_cu > 0:
            cus = torch.cuda.get_device_properties(torch.cuda.current_device()).multi_processor_count
            grid = min(tiles, cap_cu, cus)
        attrs = {"rocdl.waves_per_eu": 2, "rocdl.flat_work_group_size": "512,512"}
        kernel_grouped(A, B, C, table, c_n, value_attrs=attrs).launch(
            grid=(grid, 1, 1), block=(512, 1, 1), stream=stream
        )

    return launch
