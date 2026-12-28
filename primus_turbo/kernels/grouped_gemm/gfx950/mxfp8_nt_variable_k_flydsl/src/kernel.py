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

"""The device code: the repack of the scales, the tile with its software pipeline, and the launch of both.

One workgroup is 8 waves, 2 along m by 4 along n, and computes one tile of ``BLOCK_M`` x 256 of one group's
output. How many K steps it runs is the length of the group, read on the GPU. Each operand half has two LDS
stages: while the MFMAs of step k read one, the copy of step k + 2 goes into the one that step k - 1 left. The
K loop runs in chunks of ``CHUNK`` steps with the accumulators in registers from one MFMA to the next, and the
rest step by step.
"""

import flydsl.compiler as flyc
import flydsl.expr as fx
from flydsl.expr import arith, const_expr, range_constexpr, rocdl
from flydsl.expr.typing import T
from flydsl.expr.typing import Vector as Vec

from primus_turbo.common.flydsl.buffer_ops import buffer_ops as _buffer_ops
from primus_turbo.common.flydsl.prims.prims import ceildiv

from .helpers import (
    REPACK_KT,
    GlobalToLds,
    LdsToRegs,
    ScaledMfma,
    ScalesA,
    ScalesB,
    StoreC,
    lane_offsets,
    load_offset,
    make_fp8_buffer,
    repack_scales,
    tile_block_mn,
    wait_barrier,
    xcd_remap,
)

BLOCK_K = 128  # K of one step
BLOCK_N = 256
REPACK_BLOCK = 256  # threads of a workgroup of the repack
CHUNK = 8  # K steps; even, so that the LDS stages are back in their places after a chunk

# RegAllocGreedy's ForceGlobal heuristic takes the MFMA accumulators out of place where the SlotIndex
# spans are inflated by dead indexes (LLVM of FlyDSL 0.5.5; fixed by llvm/llvm-project#224031 and #235806):
# they then reach the 256-VGPR limit and spill inside the K loop. Reversing the local assignment order
# avoids that path, with bitwise identical results.
LLVM_OPTIONS = {"greedy-reverse-local-assignment": True}


def build_repack(M, N):
    """The repack of all scales in one launch, the slabs of ``a`` first."""
    a_ngrp = ceildiv(M, 64)
    b_ngrp = ceildiv(N, 256) * 4

    @fx.struct
    class Smem:
        tile: fx.Array[fx.Int32, 64 * REPACK_KT, 16]

    @flyc.kernel(name="mxfp8_grouped_wgrad_scale_preshuffle", known_block_size=[REPACK_BLOCK, 1, 1])
    def kern(
        a_raw: fx.Tensor,
        b_raw: fx.Tensor,
        a_sp: fx.Tensor,
        b_sp: fx.Tensor,
        k128: fx.Int32,  # K steps of all groups
        n_kt: fx.Int32,  # ceildiv(k128, REPACK_KT)
        a_blocks: fx.Int32,  # a_ngrp * n_kt
    ):
        bid = fx.block_idx.x
        tid = fx.thread_idx.x
        tile = fx.SharedAllocator().allocate(Smem).peek().tile

        def scales(tensor, rows, width):
            nbytes = fx.Int32(rows) * k128 * width
            return _buffer_ops.create_buffer_resource(tensor, max_size=False, num_records_bytes=nbytes)

        rin_a = scales(a_raw, M, 4)
        rin_b = scales(b_raw, N, 4)
        rout_a = scales(a_sp, a_ngrp, 256 * 4)
        rout_b = scales(b_sp, b_ngrp, 256 * 4)
        if bid < a_blocks:
            slab, k0 = bid // n_kt, (bid % n_kt) * REPACK_KT
            repack_scales(True, slab, k0, tile, rin_a, rout_a, fx.Int32(M), k128, tid, REPACK_BLOCK)
        if bid >= a_blocks:
            bb = bid - a_blocks
            slab, k0 = bb // n_kt, (bb % n_kt) * REPACK_KT
            repack_scales(False, slab, k0, tile, rin_b, rout_b, fx.Int32(N), k128, tid, REPACK_BLOCK)

    return kern


class _Pipeline:
    """The K steps of one tile. Quadrant ``acc[i][j]`` is half i of the tile's rows by half j of its columns; ``cur`` and
    ``nxt`` are the LDS stages (a0, a1, b0, b1) of the running step and of the one after it."""

    def __init__(self, lds, a_g2s, b_g2s, a_s2r, b_s2r, sa_s2r, sb_s2r, mfma, half_a, half_b, bases, k_base):
        self.cur = [lds.A_lds_cur_0, lds.A_lds_cur_1, lds.B_lds_cur_0, lds.B_lds_cur_1]
        self.nxt = [lds.A_lds_next_0, lds.A_lds_next_1, lds.B_lds_next_0, lds.B_lds_next_1]
        self.a_g2s, self.b_g2s, self.a_s2r, self.b_s2r = a_g2s, b_g2s, a_s2r, b_s2r
        self.sa_s2r, self.sb_s2r, self.mfma = sa_s2r, sb_s2r, mfma
        self.half_a, self.half_b = half_a, half_b  # offset of the second half of a tile in a and b
        self.sa_base0, self.sa_base1, self.sb_base = bases  # first row of the scales of a0, a1 and b
        self.k_base = k_base  # first K step of the group in the scales

    def swap(self):
        self.cur, self.nxt = self.nxt, self.cur

    def init_accumulators(self, count):
        # Memory carries them over the dynamic loop: the compiler turns it into registers.
        acc = [
            [fx.make_rmem_tensor(fx.make_layout(4, 1), fx.Float32) for _ in range_constexpr(count)]
            for _ in range_constexpr(4)
        ]
        self.acc = [acc[:2], acc[2:]]
        for quadrant in acc:
            for reg in quadrant:
                fx.memref_store_vec(self.mfma.zero_value, reg)

    def read(self, i, j):
        return [Vec(fx.memref_load_vec(reg)) for reg in self.acc[i][j]]

    def write(self, i, j, values):
        for value, reg in zip(values, self.acc[i][j]):
            fx.memref_store_vec(value, reg)

    def fill(self):
        """Steps 0 and 1; the last copy of step 1 is the first of the K loop."""
        a_g2s, b_g2s = self.a_g2s, self.b_g2s
        a0, a1, b0, b1 = self.cur
        b_g2s.load(b0, 0)
        a_g2s.load(a0, 0)
        b_g2s.load(b1, self.half_b)
        a_g2s.load(a1, self.half_a)
        yield  # one barrier of the waves of the second half, so that the first half runs one ahead
        wait_barrier(a_g2s.n_rounds + b_g2s.n_rounds)
        a0, a1, b0, b1 = self.nxt
        b_g2s.load(b0, BLOCK_K)
        a_g2s.load(a0, BLOCK_K)
        b_g2s.load(b1, self.half_b + BLOCK_K)
        wait_barrier(a_g2s.n_rounds + 2 * b_g2s.n_rounds)

    def _mma(self, a, b, c, sa, sb):
        rocdl.s_setprio(1)
        c = self.mfma.call(a, b, c, sa, sb)
        rocdl.s_setprio(0)
        rocdl.s_barrier()
        return c

    def chunk(self, base_k):
        """``CHUNK`` steps from step ``base_k`` on. The scales of a step are loaded during the one before."""
        a_g2s, b_g2s, a_s2r, b_s2r = self.a_g2s, self.b_g2s, self.a_s2r, self.b_s2r
        c00, c01, c10, c11 = self.read(0, 0), self.read(0, 1), self.read(1, 0), self.read(1, 1)
        sa0 = self.sa_s2r.load(self.sa_base0, self.k_base + base_k)
        sa1 = self.sa_s2r.load(self.sa_base1, self.k_base + base_k)
        sb = self.sb_s2r.load(self.sb_base, self.k_base + base_k)
        for j in range_constexpr(CHUNK):
            k = base_k + j
            k1 = k + 1
            k2 = k + 2
            a_cur0, a_cur1, b_cur0, b_cur1 = self.cur
            sa0_next = self.sa_s2r.load(self.sa_base0, self.k_base + k1)
            b0 = b_s2r.load(b_cur0)
            a0 = a_s2r.load(a_cur0)
            a_g2s.load(self.nxt[1], self.half_a + k1 * BLOCK_K)
            rocdl.s_barrier()
            c00 = self._mma(a0, b0, c00, sa0, sb[0:2])
            b1 = b_s2r.load(b_cur1)
            b_g2s.load(b_cur0, 0 + k2 * BLOCK_K)
            sb_next = self.sb_s2r.load(self.sb_base, self.k_base + k1)
            rocdl.s_barrier()
            c01 = self._mma(a0, b1, c01, sa0, sb[2:4])
            a1 = a_s2r.load(a_cur1)
            a_g2s.load(a_cur0, 0 + k2 * BLOCK_K)
            sa1_next = self.sa_s2r.load(self.sa_base1, self.k_base + k1)
            rocdl.s_barrier()
            c10 = self._mma(a1, b0, c10, sa1, sb[0:2])
            b_g2s.load(b_cur1, self.half_b + k2 * BLOCK_K)
            wait_barrier(2 * a_g2s.n_rounds + b_g2s.n_rounds)
            c11 = self._mma(a1, b1, c11, sa1, sb[2:4])
            self.swap()
            sa0, sa1, sb = sa0_next, sa1_next, sb_next
        for n in range_constexpr(len(c00)):
            fx.memref_store_vec(c00[n], self.acc[0][0][n])
            fx.memref_store_vec(c01[n], self.acc[0][1][n])
            fx.memref_store_vec(c10[n], self.acc[1][0][n])
            fx.memref_store_vec(c11[n], self.acc[1][1][n])

    def _accumulate(self, i, j, a, b, sa, sb):
        rocdl.s_setprio(1)
        self.write(i, j, self.mfma.call(a, b, self.read(i, j), sa, sb))
        rocdl.s_setprio(0)
        rocdl.s_barrier()

    def step(self, k):
        """Step ``k`` alone, with its own scales. The caller swaps."""
        a_g2s, b_g2s, a_s2r, b_s2r = self.a_g2s, self.b_g2s, self.a_s2r, self.b_s2r
        a_cur0, a_cur1, b_cur0, b_cur1 = self.cur
        k1 = k + 1
        k2 = k + 2
        sa0 = self.sa_s2r.load(self.sa_base0, self.k_base + k)
        sa1 = self.sa_s2r.load(self.sa_base1, self.k_base + k)
        sb = self.sb_s2r.load(self.sb_base, self.k_base + k)
        b0 = b_s2r.load(b_cur0)
        a0 = a_s2r.load(a_cur0)
        a_g2s.load(self.nxt[1], self.half_a + k1 * BLOCK_K)
        rocdl.s_barrier()
        self._accumulate(0, 0, a0, b0, sa0, sb[0:2])
        b1 = b_s2r.load(b_cur1)
        b_g2s.load(b_cur0, 0 + k2 * BLOCK_K)
        rocdl.s_barrier()
        self._accumulate(0, 1, a0, b1, sa0, sb[2:4])
        a1 = a_s2r.load(a_cur1)
        a_g2s.load(a_cur0, 0 + k2 * BLOCK_K)
        rocdl.s_barrier()
        self._accumulate(1, 0, a1, b0, sa1, sb[0:2])
        b_g2s.load(b_cur1, self.half_b + k2 * BLOCK_K)
        wait_barrier(2 * a_g2s.n_rounds + b_g2s.n_rounds)
        self._accumulate(1, 1, a1, b1, sa1, sb[2:4])


def build_tiles(M, N, G, BLOCK_M, group_m, num_xcd, cbsz, blgp, out_ty, accumulate):
    """The kernel of the tiles, ``(kernel, tiles)``. ``accumulate``: the product is added to ``C``."""
    N_TILES_A = BLOCK_M // 64
    N_TILES_B = BLOCK_N // 128
    HALF_M = BLOCK_M // 2
    HALF_N = BLOCK_N // 2
    ROUNDS_A = HALF_M // 64
    ROUNDS_B = HALF_N // 64
    ROUNDS = max(ROUNDS_A, ROUNDS_B)
    a_lds_size = HALF_M * BLOCK_K
    b_lds_size = HALF_N * BLOCK_K
    BLOCKS_M = ceildiv(M, BLOCK_M)
    BLOCKS_N = ceildiv(N, BLOCK_N)
    TILES_PER_GROUP = BLOCKS_M * BLOCKS_N
    TOTAL = G * TILES_PER_GROUP

    @fx.struct
    class SharedStorage:
        A_lds_cur_0: fx.Array[fx.Float8E4M3FN, a_lds_size, 16]
        A_lds_cur_1: fx.Array[fx.Float8E4M3FN, a_lds_size, 16]
        A_lds_next_0: fx.Array[fx.Float8E4M3FN, a_lds_size, 16]
        A_lds_next_1: fx.Array[fx.Float8E4M3FN, a_lds_size, 16]
        B_lds_cur_0: fx.Array[fx.Float8E4M3FN, b_lds_size, 16]
        B_lds_cur_1: fx.Array[fx.Float8E4M3FN, b_lds_size, 16]
        B_lds_next_0: fx.Array[fx.Float8E4M3FN, b_lds_size, 16]
        B_lds_next_1: fx.Array[fx.Float8E4M3FN, b_lds_size, 16]

    @flyc.kernel(name="kernel_grouped_mxfp8_wgrad", known_block_size=[512, 1, 1])
    def kernel_grouped_mxfp8_wgrad(
        A: fx.Tensor,  # [M, K] fp8
        B: fx.Tensor,  # [N, K] fp8
        C: fx.Tensor,  # [G, M, N]
        A_scale: fx.Tensor,  # repacked, see ScalesA
        B_scale: fx.Tensor,  # repacked, see ScalesB
        group_offs: fx.Tensor,  # int32 view of the int64 [G + 1]
        m_total: fx.Int32,  # K, the columns of all groups
    ):
        F8_IR_t = fx.Float8E4M3FN.ir_type
        go = fx.rocdl.make_buffer_tensor(group_offs, max_size=False, num_records_bytes=(G + 1) * 8)
        go_div = fx.logical_divide(go, fx.make_layout(1, 1))
        lds = fx.SharedAllocator().allocate(SharedStorage).peek()
        pid = fx.block_idx.x

        def _tile(group_idx, block_m, block_n, m_start, k_iters, ks0):
            lane_id = fx.thread_idx.x % 64
            wave_id = fx.thread_idx.x // 64
            wave_m = wave_id // 4
            wave_n = wave_id % 4

            # Descriptors that start at the tile's first row and the group's first column
            mt_i = arith.index_cast(T.index, m_total)
            a_row = block_m * BLOCK_M
            b_row = block_n * BLOCK_N
            ms_i = arith.index_cast(T.index, m_start)
            a_base = arith.index_cast(T.index, a_row) * mt_i + ms_i
            b_base = arith.index_cast(T.index, b_row) * mt_i + ms_i
            a_nrec = arith.index_cast(T.index, fx.Int32(M)) * mt_i - a_base
            b_nrec = arith.index_cast(T.index, fx.Int32(N)) * mt_i - b_base
            gA = make_fp8_buffer(A, F8_IR_t, a_base, a_nrec)
            gB = make_fp8_buffer(B, F8_IR_t, b_base, b_nrec)
            a_div = fx.logical_divide(gA, fx.make_layout(1, 1))
            b_div = fx.logical_divide(gB, fx.make_layout(1, 1))
            gl_off_a = lane_offsets(lane_id, wave_id, m_total, ROUNDS)
            gl_off_b = lane_offsets(lane_id, wave_id, m_total, ROUNDS)
            half_a = HALF_M * m_total
            half_b = HALF_N * m_total

            mfma = ScaledMfma(N_TILES_A, N_TILES_B, cbsz=cbsz, blgp=blgp)
            a_g2s = GlobalToLds(a_div, gl_off_a, ROUNDS_A, F8_IR_t, wave_id)
            b_g2s = GlobalToLds(b_div, gl_off_b, ROUNDS_B, F8_IR_t, wave_id)
            a_s2r = LdsToRegs(wave_m, N_TILES_A)
            b_s2r = LdsToRegs(wave_n, N_TILES_B)
            sa_s2r = ScalesA(A_scale, M, m_total, N_TILES_A)
            sb_s2r = ScalesB(B_scale, N, m_total)
            store_c = StoreC(C, (group_idx + 1) * M, N, mfma.idx, N_TILES_A, N_TILES_B, out_ty, accumulate)

            wave_m_offset = wave_m * (N_TILES_A * 16)
            wave_n_offset = wave_n * (N_TILES_B * 16)
            sa_base0 = a_row + wave_m_offset
            sa_base1 = sa_base0 + fx.Int32(HALF_M)
            sb_base0 = b_row + wave_n_offset
            bases = (sa_base0, sa_base1, sb_base0)
            pipe = _Pipeline(
                *(lds, a_g2s, b_g2s, a_s2r, b_s2r, sa_s2r, sb_s2r, mfma, half_a, half_b, bases, ks0)
            )

            filling = pipe.fill()
            next(filling)
            if wave_m == 1:
                rocdl.s_barrier()
            next(filling, None)
            base_row = group_idx * M + a_row + wave_m_offset
            base_col = b_row + wave_n_offset
            pipe.init_accumulators(N_TILES_A * N_TILES_B)

            # (the rewrite of a dynamic loop takes an object whose attribute it sees for loop state)
            run_chunk, run_step, swap = pipe.chunk, pipe.step, pipe.swap
            chunks = k_iters // CHUNK
            for c in range(chunks):
                run_chunk(c * CHUNK)
            done = chunks * CHUNK
            for j in range_constexpr(CHUNK):
                k = done + j
                if k < k_iters:
                    run_step(k)
                swap()

            c00, c01, c10, c11 = pipe.read(0, 0), pipe.read(0, 1), pipe.read(1, 0), pipe.read(1, 1)
            store_c.store_quadrants(
                (
                    (c00, base_row + 0, base_col + 0),
                    (c01, base_row + 0, base_col + HALF_N),
                    (c10, base_row + HALF_M, base_col + 0),
                    (c11, base_row + HALF_M, base_col + HALF_N),
                )
            )

        tile = xcd_remap(pid, TOTAL, num_xcd)
        group_idx, block_m, block_n = tile_block_mn(tile, TILES_PER_GROUP, BLOCKS_M, BLOCKS_N, group_m)
        m_start = load_offset(go_div, group_idx)
        m_end = load_offset(go_div, group_idx + 1)
        k_iters = (m_end - m_start) // BLOCK_K
        ks0 = m_start // BLOCK_K
        if const_expr(accumulate):
            # A group without columns adds nothing: leave its part of C alone.
            if k_iters > fx.Int32(0):
                _tile(group_idx, block_m, block_n, m_start, k_iters, ks0)
        else:
            _tile(group_idx, block_m, block_n, m_start, k_iters, ks0)

    return kernel_grouped_mxfp8_wgrad, TOTAL


def build_launch(M, N, G, block_m, group_m, num_xcd, cbsz, blgp, out_ty, accumulate):
    """The launcher of one configuration: the repack, then the tiles. K is an argument of the launch."""
    pre_kern = build_repack(M, N)
    gemm_kern, tiles = build_tiles(M, N, G, block_m, group_m, num_xcd, cbsz, blgp, out_ty, accumulate)
    attrs = {"rocdl.waves_per_eu": 2, "rocdl.flat_work_group_size": "512,512"}

    @flyc.jit
    def launch(
        a8: fx.Tensor,
        b8: fx.Tensor,
        C: fx.Tensor,
        a_raw: fx.Tensor,
        b_raw: fx.Tensor,
        a_sp: fx.Tensor,
        b_sp: fx.Tensor,
        group_offs: fx.Tensor,
        m_total: fx.Int32,
        k128: fx.Int32,
        n_kt: fx.Int32,
        a_blocks: fx.Int32,
        pre_grid: fx.Int32,
        stream: fx.Stream,
    ):
        pre_kern(a_raw, b_raw, a_sp, b_sp, k128, n_kt, a_blocks).launch(
            grid=(pre_grid, 1, 1), block=(REPACK_BLOCK, 1, 1), stream=stream
        )
        gemm_kern(a8, b8, C, a_sp, b_sp, group_offs, m_total, value_attrs=attrs).launch(
            grid=(tiles, 1, 1), block=(512, 1, 1), stream=stream
        )

    launch.compile_hints["llvm_options"] = {**launch.compile_hints.get("llvm_options", {}), **LLVM_OPTIONS}
    return launch
