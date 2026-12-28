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
output. Each operand half has two LDS stages: while the MFMAs of step k read one, the copy of step k + 2
goes into the one that step k - 1 left. Which tile a workgroup computes comes from the offsets of the groups, read on the
GPU: nothing about their lengths is known to the host.
"""

import flydsl.compiler as flyc
import flydsl.expr as fx
import torch
from flydsl._mlir.dialects import llvm as _llvm
from flydsl.expr import arith, const_expr, range_constexpr, rocdl
from flydsl.expr.typing import T

from primus_turbo.common.flydsl.buffer_ops import buffer_ops as _buffer_ops
from primus_turbo.common.flydsl.prims.prims import _lds_barrier, _readfirstlane_i32, ceildiv

from .helpers import (
    REPACK_KT,
    SCALE_PACK,
    GlobalToLds,
    LdsToRegs,
    ScaledMfma,
    ScalesA,
    ScalesB,
    StoreC,
    emit_for,
    emit_if_then,
    group_block_mn,
    lane_offsets,
    load_offset,
    make_fp8_buffer,
    repack_scales,
    wait_barrier,
    xcd_remap,
)

BLOCK_K = 128  # K of one step
BLOCK_N = 256
REPACK_BLOCK = 256  # threads of a workgroup of the repack

# RegAllocGreedy's ForceGlobal heuristic takes the MFMA accumulators out of place where the SlotIndex
# spans are inflated by dead indexes (LLVM of FlyDSL 0.5.5; fixed by llvm/llvm-project#224031 and #235806):
# they then reach the 256-VGPR limit and spill inside the K loop. Reversing the local assignment order
# avoids that path, with bitwise identical results.
LLVM_OPTIONS = {"greedy-reverse-local-assignment": True}


def build_repack(K128, G, N):
    """The repack of all scales in one launch, the slabs of ``a`` first: ``(kernel, workgroups per group of
    b)``. Every group gets slabs of its own for ``a``, so its first row needs no alignment to 64."""
    KT, BLK = REPACK_KT, REPACK_BLOCK
    n_kt = ceildiv(K128, KT)
    K128p = ceildiv(K128, SCALE_PACK)
    _a_slab_i32 = K128p * 256  # dwords per slab of a
    b_ngrp_pg = ceildiv(N, 256) * 4
    b_blocks_pg = b_ngrp_pg * n_kt
    _b_slab_i32 = b_ngrp_pg * K128p * 256  # and per group of b

    @fx.struct
    class Smem:
        tile: fx.Array[fx.Int32, 64 * KT, 16]

    @flyc.kernel(name="mxfp8_grouped_nt_scale_preshuffle", known_block_size=[BLK, 1, 1])
    def kern(
        a_raw: fx.Tensor,
        b_raw: fx.Tensor,
        a_sp: fx.Tensor,
        b_sp: fx.Tensor,
        group_offs: fx.Tensor,  # padded read offsets (int32 view of int64 [G+1])
        m_pad: fx.Int32,
        a_blocks: fx.Int32,
        a_ngrp: fx.Int32,
    ):
        bid = fx.block_idx.x
        tid = fx.thread_idx.x
        tile = fx.SharedAllocator().allocate(Smem).peek().tile
        rin_a = _buffer_ops.create_buffer_resource(a_raw, max_size=False, num_records_bytes=m_pad * K128 * 4)
        rin_b = _buffer_ops.create_buffer_resource(b_raw, max_size=False, num_records_bytes=G * N * K128 * 4)
        rout_a = _buffer_ops.create_buffer_resource(
            a_sp, max_size=False, num_records_bytes=a_ngrp * K128p * 256 * 4
        )
        rout_b = _buffer_ops.create_buffer_resource(
            b_sp, max_size=False, num_records_bytes=G * _b_slab_i32 * 4
        )
        go_pad = fx.rocdl.make_buffer_tensor(group_offs, max_size=False, num_records_bytes=(G + 1) * 8)
        go_pad_div = fx.logical_divide(go_pad, fx.make_layout(1, 1))
        if bid < a_blocks:
            slab_g = bid // n_kt
            k0 = (bid % n_kt) * KT
            # O(G) scan: locate the group owning global slab ``slab_g`` and capture
            # (go_pre[g], go_pad[g], M_g_pad, within-group slab j).
            acc = fx.Int32(0)
            pre_g = fx.Int32(0)
            base_row = fx.Int32(0)
            mgpad = fx.Int32(0)
            jj = fx.Int32(0)
            valid = fx.Int32(0)
            pp = load_offset(go_pad_div, 0)
            for g in range_constexpr(G):
                pn = load_offset(go_pad_div, g + 1)
                ns = ceildiv(pn - pp, 64)
                inq = (slab_g >= acc) & (slab_g < acc + ns)
                pre_g = arith.select(inq, acc, pre_g)
                base_row = arith.select(inq, pp, base_row)
                mgpad = arith.select(inq, pn - pp, mgpad)
                jj = arith.select(inq, slab_g - acc, jj)
                valid = arith.select(inq, fx.Int32(1), valid)
                acc = acc + ns
                pp = pn
            if valid > fx.Int32(0):
                rd_base, wr_base = base_row * K128, pre_g * _a_slab_i32
                repack_scales(True, jj, k0, tile, rin_a, rout_a, mgpad, K128, tid, BLK, rd_base, wr_base)
        if bid >= a_blocks:
            bb = bid - a_blocks
            g = bb // b_blocks_pg
            loc = bb % b_blocks_pg
            grp = loc // n_kt
            k0 = (loc % n_kt) * KT
            rd_base, wr_base = g * (N * K128), g * _b_slab_i32
            repack_scales(False, grp, k0, tile, rin_b, rout_b, fx.Int32(N), K128, tid, BLK, rd_base, wr_base)

    return kern, b_blocks_pg


def build_tiles(K, G, N, BLOCK_M, group_m, num_xcd, cbsz, blgp, out_fp16, persistent, b_kblk):
    """The kernel of the tiles. ``persistent``: a workgroup takes every ``grid``-th tile until none is left,
    instead of one. ``b_kblk``: each group's ``b`` is stored [K / 128, N, 128], so one K step of
    a tile is a single contiguous run instead of 128 bytes from each of its rows."""
    # B row pitch within one K step, and the B offset of one K step.
    B_ROW = BLOCK_K if b_kblk else K
    B_KSTEP = N * BLOCK_K if b_kblk else BLOCK_K
    K_ITERS = K // BLOCK_K

    N_TILES_A = BLOCK_M // 64
    N_TILES_B = BLOCK_N // 128
    N_ACCUMS = N_TILES_A * N_TILES_B
    LDS_BLOCK_M = BLOCK_M // 2
    LDS_BLOCK_N = BLOCK_N // 2
    N_LDS_STEPS_A = LDS_BLOCK_M // 64
    N_LDS_STEPS_B = LDS_BLOCK_N // 64
    N_LDS_ROUNDS = max(N_LDS_STEPS_A, N_LDS_STEPS_B)
    a_lds_size = LDS_BLOCK_M * BLOCK_K
    b_lds_size = LDS_BLOCK_N * BLOCK_K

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

    def _emit(A, B_T, C, A_scale, B_scale, group_offs, group_offs_out, c_scale_rows, c_n):
        """The tile body."""
        F8_IR_t = fx.Float8E4M3FN.ir_type
        _out_ty = fx.Float16 if out_fp16 else fx.BFloat16
        n_blocks = ceildiv(c_n, BLOCK_N)

        go_pad = fx.rocdl.make_buffer_tensor(group_offs, max_size=False, num_records_bytes=(G + 1) * 8)
        go_pad_div = fx.logical_divide(go_pad, fx.make_layout(1, 1))
        go_out = fx.rocdl.make_buffer_tensor(group_offs_out, max_size=False, num_records_bytes=(G + 1) * 8)
        go_out_div = fx.logical_divide(go_out, fx.make_layout(1, 1))

        # total_tiles on-device (O(G) scan over TIGHT sizes; no host read).
        total_tiles = fx.Int32(0)
        prev = load_offset(go_out_div, 0)
        for g in range_constexpr(G):
            nxt = load_offset(go_out_div, g + 1)
            total_tiles = total_tiles + ceildiv(nxt - prev, BLOCK_M) * n_blocks
            prev = nxt

        lds = fx.SharedAllocator().allocate(SharedStorage).peek()
        pid = fx.block_idx.x
        nsms = fx.grid_dim.x

        if const_expr(not persistent):
            total_tiles = _readfirstlane_i32(total_tiles)
            _llvm.inline_asm(
                None,
                [pid.ir_value(), arith._to_raw(total_tiles)],
                "s_cmp_lt_u32 $0, $1\n\ts_cbranch_scc1 1f\n\ts_endpgm\n\t1:",
                "s,s,~{scc},~{memory}",
                has_side_effects=True,
            )

        def _do_tile(t):
            tt = xcd_remap(t, total_tiles, num_xcd)
            # tt -> (group_idx, tile_start); the scan also accumulates the group's
            # 64-row A-scale slab base sa_pre = go_pre[group_idx].
            cum = fx.Int32(0)
            group_idx = fx.Int32(0)
            tile_start = fx.Int32(0)
            sa_pre = fx.Int32(0)
            sacc = fx.Int32(0)
            p2 = load_offset(go_out_div, 0)
            sp = load_offset(go_pad_div, 0)
            for g in range_constexpr(G):
                nx = load_offset(go_out_div, g + 1)
                tg = ceildiv(nx - p2, BLOCK_M) * n_blocks
                nc = cum + tg
                inq = (tt >= cum) & (tt < nc)
                group_idx = arith.select(inq, fx.Int32(g), group_idx)
                tile_start = arith.select(inq, cum, tile_start)
                sa_pre = arith.select(inq, sacc, sa_pre)
                sn = load_offset(go_pad_div, g + 1)
                sacc = sacc + ceildiv(sn - sp, 64)
                cum = nc
                p2 = nx
                sp = sn

            m_start = load_offset(go_out_div, group_idx)  # tight C base
            m_end = load_offset(go_out_div, group_idx + 1)  # tight C end (store bound)
            m_start_pad = load_offset(go_pad_div, group_idx)  # padded A DATA base (32-aligned)
            m_total_pad = load_offset(go_pad_div, G)
            local = tt - tile_start
            local_block_m, block_n = group_block_mn(local, m_start, m_end, n_blocks, BLOCK_M, group_m)

            a_cur0 = lds.A_lds_cur_0
            a_cur1 = lds.A_lds_cur_1
            a_next0 = lds.A_lds_next_0
            a_next1 = lds.A_lds_next_1
            b_cur0 = lds.B_lds_cur_0
            b_cur1 = lds.B_lds_cur_1
            b_next0 = lds.B_lds_next_0
            b_next1 = lds.B_lds_next_1

            lane_id = fx.thread_idx.x % 64
            wave_id = fx.thread_idx.x // 64
            wave_m = wave_id // 4
            wave_n = wave_id % 4

            m_row_c = m_start + local_block_m * BLOCK_M
            m_row_a = m_start_pad + local_block_m * BLOCK_M

            cn_i = arith.index_cast(T.index, c_n)
            a_base = arith.index_cast(T.index, m_row_a) * arith.index(K)
            b_base = arith.index_cast(T.index, group_idx) * cn_i * arith.index(K) + arith.index_cast(
                T.index, block_n * BLOCK_N
            ) * arith.index(B_ROW)
            a_nrec = (
                arith.index_cast(T.index, m_total_pad) - arith.index_cast(T.index, m_row_a)
            ) * arith.index(K)
            b_nrec = arith.index(G) * cn_i * arith.index(K) - b_base
            A0_gl_offset = 0
            A1_gl_offset = LDS_BLOCK_M * K
            B0_gl_offset = 0
            B1_gl_offset = LDS_BLOCK_N * B_ROW

            gA = make_fp8_buffer(A, F8_IR_t, a_base, a_nrec)
            gB = make_fp8_buffer(B_T, F8_IR_t, b_base, b_nrec)
            a_div = fx.logical_divide(gA, fx.make_layout(1, 1))
            b_div = fx.logical_divide(gB, fx.make_layout(1, 1))

            gl_off_a = lane_offsets(lane_id, wave_id, K, N_LDS_ROUNDS)
            gl_off_b = lane_offsets(lane_id, wave_id, B_ROW, N_LDS_ROUNDS)

            mfma = ScaledMfma(N_TILES_A, N_TILES_B, cbsz=cbsz, blgp=blgp)

            a_g2s = GlobalToLds(a_div, gl_off_a, N_LDS_STEPS_A, F8_IR_t, wave_id)
            b_g2s = GlobalToLds(b_div, gl_off_b, N_LDS_STEPS_B, F8_IR_t, wave_id)
            a_s2r = LdsToRegs(wave_m, N_TILES_A)
            b_s2r = LdsToRegs(wave_n, N_TILES_B)

            sa_s2r = ScalesA(A_scale, c_scale_rows, K, N_TILES_A)
            sb_s2r = ScalesB(B_scale, c_n, K, G)
            store_c = StoreC(C, m_end, c_n, mfma.idx, N_TILES_A, N_TILES_B, _out_ty)

            wave_m_offset = wave_m * (N_TILES_A * 16)
            wave_n_offset = wave_n * (N_TILES_B * 16)
            # A-scale slab base = go_pre[g]*64 (per-group 64-aligned), NOT the data row
            # base m_row_a (32-aligned): the two are decoupled (see go_pre scan above).
            sa_row_base = sa_pre * fx.Int32(64) + local_block_m * BLOCK_M
            sa_base0 = sa_row_base + wave_m_offset
            sa_base1 = sa_base0 + fx.Int32(LDS_BLOCK_M)
            sb_base0 = block_n * BLOCK_N + wave_n_offset

            c00_frag = [mfma.zero_value] * N_ACCUMS
            c01_frag = [mfma.zero_value] * N_ACCUMS
            c10_frag = [mfma.zero_value] * N_ACCUMS
            c11_frag = [mfma.zero_value] * N_ACCUMS

            b_g2s.load(b_cur0, B0_gl_offset + 0 * B_KSTEP)
            a_g2s.load(a_cur0, A0_gl_offset + 0 * BLOCK_K)
            b_g2s.load(b_cur1, B1_gl_offset + 0 * B_KSTEP)
            a_g2s.load(a_cur1, A1_gl_offset + 0 * BLOCK_K)
            if const_expr(persistent):
                rocdl.s_barrier()
            else:
                # ``_emit`` is a plain function, so the body-only AST rewrite does not reach
                # it and a dynamic ``if`` has to be emitted through the rewrite's primitive.
                emit_if_then(wave_m == 1, rocdl.s_barrier)
            wait_barrier(N_LDS_STEPS_A + N_LDS_STEPS_B)
            b_g2s.load(b_next0, B0_gl_offset + 1 * B_KSTEP)
            a_g2s.load(a_next0, A0_gl_offset + 1 * BLOCK_K)
            b_g2s.load(b_next1, B1_gl_offset + 1 * B_KSTEP)
            # K_ITERS == 2 skips the main loop, so nothing drains k=1's b_next0/a_next0 before
            # the tails read them.
            wait_barrier(N_LDS_STEPS_B if K_ITERS == 2 else N_LDS_STEPS_A + 2 * N_LDS_STEPS_B)

            sa0 = sa_s2r.load(sa_base0, 0)
            sa1 = sa_s2r.load(sa_base1, 0)
            sb_all = sb_s2r.load(sb_base0, 0, group_idx)
            sb0, sb1 = sb_all[0:2], sb_all[2:4]

            for k in range_constexpr(K_ITERS - 2):
                mfma.opsel = k % SCALE_PACK
                sa0n = sa_s2r.load(sa_base0, k + 1)
                b0_frag = b_s2r.load(b_cur0)
                a0_frag = a_s2r.load(a_cur0)
                a_g2s.load(a_next1, A1_gl_offset + (k + 1) * BLOCK_K)
                # Non-persistent, wave_m 0 runs one barrier ahead and refills b_cur0 right after this barrier;
                # s_barrier waits on no counter, so wave_m 1's b0 reads must retire (lgkmcnt(0)) before it.
                # Persistent, every wave runs the prologue barrier and no group runs ahead.
                if const_expr(persistent):
                    rocdl.s_barrier()
                else:
                    _lds_barrier()
                rocdl.s_setprio(1)
                c00_frag = mfma.call(a0_frag, b0_frag, c00_frag, sa0, sb0)
                rocdl.s_setprio(0)
                rocdl.s_barrier()
                b1_frag = b_s2r.load(b_cur1)
                b_g2s.load(b_cur0, B0_gl_offset + (k + 2) * B_KSTEP)
                sb_alln = sb_s2r.load(sb_base0, k + 1, group_idx)
                rocdl.s_barrier()
                rocdl.s_setprio(1)
                c01_frag = mfma.call(a0_frag, b1_frag, c01_frag, sa0, sb1)
                rocdl.s_setprio(0)
                rocdl.s_barrier()
                a1_frag = a_s2r.load(a_cur1)
                a_g2s.load(a_cur0, A0_gl_offset + (k + 2) * BLOCK_K)
                sa1n = sa_s2r.load(sa_base1, k + 1)
                rocdl.s_barrier()
                rocdl.s_setprio(1)
                c10_frag = mfma.call(a1_frag, b0_frag, c10_frag, sa1, sb0)
                rocdl.s_setprio(0)
                rocdl.s_barrier()
                b_g2s.load(b_cur1, B1_gl_offset + (k + 2) * B_KSTEP)
                wait_barrier(2 * N_LDS_STEPS_A + N_LDS_STEPS_B)
                rocdl.s_setprio(1)
                c11_frag = mfma.call(a1_frag, b1_frag, c11_frag, sa1, sb1)
                rocdl.s_setprio(0)
                rocdl.s_barrier()
                a_cur0, a_next0 = a_next0, a_cur0
                a_cur1, a_next1 = a_next1, a_cur1
                b_cur0, b_next0 = b_next0, b_cur0
                b_cur1, b_next1 = b_next1, b_cur1
                sa0, sa1 = sa0n, sa1n
                sb_all = sb_alln
                sb0, sb1 = sb_all[0:2], sb_all[2:4]

            # Step K_ITERS-2 (prefetch last iter's scales).
            mfma.opsel = (K_ITERS - 2) % SCALE_PACK
            sa0n = sa_s2r.load(sa_base0, K_ITERS - 1)
            sa1n = sa_s2r.load(sa_base1, K_ITERS - 1)
            sb_alln = sb_s2r.load(sb_base0, K_ITERS - 1, group_idx)
            b0_frag = b_s2r.load(b_cur0)
            a0_frag = a_s2r.load(a_cur0)
            rocdl.s_barrier()
            rocdl.s_setprio(1)
            c00_frag = mfma.call(a0_frag, b0_frag, c00_frag, sa0, sb0)
            rocdl.s_setprio(0)
            rocdl.s_barrier()
            b1_frag = b_s2r.load(b_cur1)
            rocdl.s_barrier()
            rocdl.s_setprio(1)
            c01_frag = mfma.call(a0_frag, b1_frag, c01_frag, sa0, sb1)
            rocdl.s_setprio(0)
            rocdl.s_barrier()
            a1_frag = a_s2r.load(a_cur1)
            a_g2s.load(a_next1, A1_gl_offset + (K_ITERS - 1) * BLOCK_K)
            # b_next0 and the last step's a_cur0 hold the final refill, which other waves also
            # read: drain it here, the last barrier every wave crosses before both reads. Only
            # b_cur1's refill and a_next1 may stay in flight (LDS-DMA retires in issue order);
            # the sched_barrier keeps a_next1 issued before the wait.
            rocdl.sched_barrier(0)
            wait_barrier(N_LDS_STEPS_A + N_LDS_STEPS_B)
            rocdl.s_setprio(1)
            c10_frag = mfma.call(a1_frag, b0_frag, c10_frag, sa1, sb0)
            rocdl.s_setprio(0)
            rocdl.s_barrier()
            b0_frag = b_s2r.load(b_next0)
            rocdl.s_barrier()
            rocdl.s_setprio(1)
            c11_frag = mfma.call(a1_frag, b1_frag, c11_frag, sa1, sb1)
            rocdl.s_setprio(0)
            rocdl.s_barrier()
            a_cur0, a_next0 = a_next0, a_cur0
            a_cur1, a_next1 = a_next1, a_cur1
            b_cur0, b_next0 = b_next0, b_cur0
            b_cur1, b_next1 = b_next1, b_cur1
            sa0, sa1 = sa0n, sa1n
            sb_all = sb_alln
            sb0, sb1 = sb_all[0:2], sb_all[2:4]

            # Step K_ITERS-1.
            mfma.opsel = (K_ITERS - 1) % SCALE_PACK
            a0_frag = a_s2r.load(a_cur0)
            wait_barrier(0)
            rocdl.s_setprio(1)
            c00_frag = mfma.call(a0_frag, b0_frag, c00_frag, sa0, sb0)
            rocdl.s_setprio(0)
            rocdl.s_barrier()
            b1_frag = b_s2r.load(b_cur1)
            rocdl.s_barrier()
            rocdl.s_setprio(1)
            c01_frag = mfma.call(a0_frag, b1_frag, c01_frag, sa0, sb1)
            rocdl.s_setprio(0)
            rocdl.s_barrier()
            a1_frag = a_s2r.load(a_cur1)
            rocdl.s_barrier()
            rocdl.s_setprio(1)
            c10_frag = mfma.call(a1_frag, b0_frag, c10_frag, sa1, sb0)
            c11_frag = mfma.call(a1_frag, b1_frag, c11_frag, sa1, sb1)
            rocdl.s_setprio(0)
            rocdl.s_barrier()

            base_row = m_row_c + wave_m_offset
            base_col = block_n * BLOCK_N + wave_n_offset
            store_c.store(c00_frag, base_row + 0, base_col + 0)
            store_c.store(c01_frag, base_row + 0, base_col + LDS_BLOCK_N)
            store_c.store(c10_frag, base_row + LDS_BLOCK_M, base_col + 0)
            store_c.store(c11_frag, base_row + LDS_BLOCK_M, base_col + LDS_BLOCK_N)

        if const_expr(persistent):
            # Dynamic bounds, and ``_emit`` is outside the body-only AST rewrite, so the
            # loop goes out through the rewrite's own primitive (see the barrier above).
            emit_for(total_tiles, _do_tile, start=pid, step=nsms)
        else:
            _do_tile(pid)

    @flyc.kernel(name="kernel_grouped_mxfp8_nt", known_block_size=[512, 1, 1])
    def kernel_grouped_mxfp8_nt(
        A: fx.Tensor,
        B_T: fx.Tensor,
        C: fx.Tensor,
        A_scale: fx.Tensor,
        B_scale: fx.Tensor,
        group_offs: fx.Tensor,  # padded read offsets (int32 view of int64 [G+1])
        group_offs_out: fx.Tensor,  # tight write offsets (int32 view of int64 [G+1])
        c_scale_rows: fx.Int32,  # A-scale slab rows = a_ngrp_ub*64, the size of its buffer
        c_n: fx.Int32,
    ):
        _emit(A, B_T, C, A_scale, B_scale, group_offs, group_offs_out, c_scale_rows, c_n)

    return kernel_grouped_mxfp8_nt


def build_launch(K, G, N, block_m, group_m, num_xcd, cbsz, blgp, out_fp16, persistent, b_kblk):
    """The launcher of one configuration: the repack, then the tiles. ``m`` is an argument of the launch."""
    pre_kern, b_blocks_pg = build_repack(K // 128, G, N)
    gemm_kern = build_tiles(K, G, N, block_m, group_m, num_xcd, cbsz, blgp, out_fp16, persistent, b_kblk)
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
        group_offs_out: fx.Tensor,
        c_m_pad: fx.Int32,  # padded A rows (M_pad), the bound of the raw scales
        c_scale_rows: fx.Int32,  # a_ngrp_ub*64, the rows of its scale slabs
        c_n: fx.Int32,
        a_blocks: fx.Int32,
        a_ngrp: fx.Int32,
        grid_upper: fx.Int32,
        stream: fx.Stream,
    ):
        pre_kern(a_raw, b_raw, a_sp, b_sp, group_offs, c_m_pad, a_blocks, a_ngrp).launch(
            grid=(a_blocks + G * b_blocks_pg, 1, 1), block=(REPACK_BLOCK, 1, 1), stream=stream
        )
        if const_expr(persistent):
            ncus = torch.cuda.get_device_properties(torch.cuda.current_device()).multi_processor_count
            grid_x = arith.select(grid_upper < fx.Int32(ncus), grid_upper, fx.Int32(ncus))
        else:
            grid_x = grid_upper
        gemm_kern(
            a8,
            b8,
            C,
            a_sp,
            b_sp,
            group_offs,
            group_offs_out,
            c_scale_rows,
            c_n,
            value_attrs=attrs,
        ).launch(grid=(grid_x, 1, 1), block=(512, 1, 1), stream=stream)

    launch.compile_hints["llvm_options"] = {
        **launch.compile_hints.get("llvm_options", {}),
        **LLVM_OPTIONS,
    }
    return launch
