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

"""FlyDSL MXFP8 (per-1x32 E8M0 block-scaled) grouped GEMM for gfx950 (NT fwd/dgrad)."""

import torch

# isort: off
import flydsl.compiler as flyc
import flydsl.expr as fx
from flydsl.expr import arith, const_expr, range_constexpr, rocdl
from flydsl._mlir.dialects import llvm as _llvm
from flydsl.expr.typing import T
from flydsl.expr.typing import Vector as Vec

from primus_turbo.flydsl.utils.gemm_helper import (
    compute_global_swizzle,
    _emit_lds_repack,
    emit_for,
    emit_if_then,
    G2SLoader,
    make_fp8_buffer_tensor_rebased,
    make_value_attrs,
    MfmaScale16x16x128,
    _PRESHUF_KT,
    resolve_accum_out,
    S2RLoader,
    scale_opsel,
    ScaleBComb,
    ScaleS2R,
    _store_quadrants,
    StoreCPerTensor,
    wait_barrier,
    xcd_remap_pid,
)
from primus_turbo.flydsl.autotune import Op, Race, Refine, staged
from primus_turbo.flydsl.autotune.engine import Entry
from primus_turbo.flydsl.autotune.policies import MatchBase, Point, RealArgs, Synthetic
from primus_turbo.flydsl.utils.prims import (
    _lds_barrier,
    ceildiv,
    _readfirstlane_i32,
)
from primus_turbo.flydsl.grouped_gemm.grouped_gemm_fp8_kernel import (
    _grouped_block_mn,
    _load_go,
    _wgrad_block_mn,
)

import primus_turbo.flydsl.utils.buffer_ops as _buffer_ops

# isort: on


_BLOCK_N = 256
_PRESHUF_BLK = 256

# E8M0 scale packing factor for the fwd/dgrad NT path (grouped-only opt-in; the
# shared gemm_helper defaults to unpacked). wgrad stays unpacked (pack=1).
_GG_SCALE_PACK = 4


def _wgrad_mx_accum(mfma, a_frags, b_frags, acc_regs, sa, sb):
    """One quadrant's scaled MMA accumulate into the rmem accumulators (in place)."""
    c = [Vec(fx.memref_load_vec(r)) for r in acc_regs]
    c = mfma.call(a_frags, b_frags, c, sa, sb)
    for idx in range_constexpr(len(acc_regs)):
        fx.memref_store_vec(c[idx], acc_regs[idx])


def _wgrad_mx_body_4buf(
    k,
    ks0,
    BLOCK_K,
    A1off,
    B1off,
    a_g2s,
    b_g2s,
    a_s2r,
    b_s2r,
    sa_s2r,
    sb_s2r,
    mfma,
    a_cur0,
    a_cur1,
    b_cur0,
    b_cur1,
    a_next0,
    a_next1,
    b_next0,
    b_next1,
    acc00,
    acc01,
    acc10,
    acc11,
    sa_base0,
    sa_base1,
    sb_base0,
    NA,
    NB,
):
    """One K-tile of the wgrad distance-2 4-buffer pipeline (scales loaded inline)."""
    k1 = k + 1
    k2 = k + 2
    sa0 = sa_s2r.load(sa_base0, ks0 + k)
    sa1 = sa_s2r.load(sa_base1, ks0 + k)
    sb_all = sb_s2r.load(sb_base0, ks0 + k)
    sb0, sb1 = sb_all[0:2], sb_all[2:4]

    b0 = b_s2r.load(b_cur0)
    a0 = a_s2r.load(a_cur0)
    a_g2s.load(a_next1, A1off + k1 * BLOCK_K)
    rocdl.s_barrier()
    rocdl.s_setprio(1)
    _wgrad_mx_accum(mfma, a0, b0, acc00, sa0, sb0)
    rocdl.s_setprio(0)
    rocdl.s_barrier()
    b1 = b_s2r.load(b_cur1)
    b_g2s.load(b_cur0, 0 + k2 * BLOCK_K)
    rocdl.s_barrier()
    rocdl.s_setprio(1)
    _wgrad_mx_accum(mfma, a0, b1, acc01, sa0, sb1)
    rocdl.s_setprio(0)
    rocdl.s_barrier()
    a1 = a_s2r.load(a_cur1)
    a_g2s.load(a_cur0, 0 + k2 * BLOCK_K)
    rocdl.s_barrier()
    rocdl.s_setprio(1)
    _wgrad_mx_accum(mfma, a1, b0, acc10, sa1, sb0)
    rocdl.s_setprio(0)
    rocdl.s_barrier()
    b_g2s.load(b_cur1, B1off + k2 * BLOCK_K)
    wait_barrier(2 * NA + NB)
    rocdl.s_setprio(1)
    _wgrad_mx_accum(mfma, a1, b1, acc11, sa1, sb1)
    rocdl.s_setprio(0)
    rocdl.s_barrier()


def _wgrad_ssa_chunk(
    base_k,
    chunk,
    ks0,
    BLOCK_K,
    A1off,
    B1off,
    a_g2s,
    b_g2s,
    a_s2r,
    b_s2r,
    sa_s2r,
    sb_s2r,
    mfma,
    a_cur0,
    a_cur1,
    b_cur0,
    b_cur1,
    a_next0,
    a_next1,
    b_next0,
    b_next1,
    acc00,
    acc01,
    acc10,
    acc11,
    sa_base0,
    sa_base1,
    sb_base0,
    N_ACCUMS,
    N_LDS_STEPS_A,
    N_LDS_STEPS_B,
):
    """One constexpr chunk of the wgrad K-loop with SSA-register accumulators."""
    c00 = [Vec(fx.memref_load_vec(r)) for r in acc00]
    c01 = [Vec(fx.memref_load_vec(r)) for r in acc01]
    c10 = [Vec(fx.memref_load_vec(r)) for r in acc10]
    c11 = [Vec(fx.memref_load_vec(r)) for r in acc11]
    sa0 = sa_s2r.load(sa_base0, ks0 + base_k)
    sa1 = sa_s2r.load(sa_base1, ks0 + base_k)
    sb_all = sb_s2r.load(sb_base0, ks0 + base_k)
    sb0, sb1 = sb_all[0:2], sb_all[2:4]
    for _j in range_constexpr(chunk):
        k = base_k + _j
        k1 = k + 1
        k2 = k + 2
        sa0n = sa_s2r.load(sa_base0, ks0 + k1)
        b0 = b_s2r.load(b_cur0)
        a0 = a_s2r.load(a_cur0)
        a_g2s.load(a_next1, A1off + k1 * BLOCK_K)
        rocdl.s_barrier()
        rocdl.s_setprio(1)
        c00 = mfma.call(a0, b0, c00, sa0, sb0)
        rocdl.s_setprio(0)
        rocdl.s_barrier()
        b1 = b_s2r.load(b_cur1)
        b_g2s.load(b_cur0, 0 + k2 * BLOCK_K)
        sb_alln = sb_s2r.load(sb_base0, ks0 + k1)
        rocdl.s_barrier()
        rocdl.s_setprio(1)
        c01 = mfma.call(a0, b1, c01, sa0, sb1)
        rocdl.s_setprio(0)
        rocdl.s_barrier()
        a1 = a_s2r.load(a_cur1)
        a_g2s.load(a_cur0, 0 + k2 * BLOCK_K)
        sa1n = sa_s2r.load(sa_base1, ks0 + k1)
        rocdl.s_barrier()
        rocdl.s_setprio(1)
        c10 = mfma.call(a1, b0, c10, sa1, sb0)
        rocdl.s_setprio(0)
        rocdl.s_barrier()
        b_g2s.load(b_cur1, B1off + k2 * BLOCK_K)
        wait_barrier(2 * N_LDS_STEPS_A + N_LDS_STEPS_B)
        rocdl.s_setprio(1)
        c11 = mfma.call(a1, b1, c11, sa1, sb1)
        rocdl.s_setprio(0)
        rocdl.s_barrier()
        a_cur0, a_next0 = a_next0, a_cur0
        a_cur1, a_next1 = a_next1, a_cur1
        b_cur0, b_next0 = b_next0, b_cur0
        b_cur1, b_next1 = b_next1, b_cur1
        sa0, sa1 = sa0n, sa1n
        sb_all = sb_alln
        sb0, sb1 = sb_all[0:2], sb_all[2:4]
    for _i in range_constexpr(N_ACCUMS):
        fx.memref_store_vec(c00[_i], acc00[_i])
        fx.memref_store_vec(c01[_i], acc01[_i])
        fx.memref_store_vec(c10[_i], acc10[_i])
        fx.memref_store_vec(c11[_i], acc11[_i])
    return a_cur0, a_cur1, b_cur0, b_cur1, a_next0, a_next1, b_next0, b_next1


def _build_grouped_preshuffle_kernel(K128: int, G: int, N: int, KT: int = _PRESHUF_KT, BLK: int = 256):
    """Fused per-group A (layout 1) + B (B-comb layout 3) E8M0 scale preshuffle.

    Returns ``(kern, n_kt, b_blocks_pg)``. Per-group into 64-row slabs (go_pre) so a
    32-aligned group data base needs no 64-alignment from the quantizer.
    """
    TILE = 64 * KT  # noqa: F841 (mirrors build_preshuffle_ab_kernel; sized in Smem)
    n_kt = ceildiv(K128, KT)
    K128p = ceildiv(K128, _GG_SCALE_PACK)  # packed K-groups (PACK scales / dword)
    _a_slab_i32 = K128p * 256  # per-slab a_sp span (i32 elems, packed)
    b_ngrp_pg = ceildiv(N, 256) * 4
    b_blocks_pg = b_ngrp_pg * n_kt
    _b_slab_i32 = b_ngrp_pg * K128p * 256  # per-group b_sp slab (i32 elems, packed)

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
            pp = _load_go(go_pad_div, 0)
            for g in range_constexpr(G):
                pn = _load_go(go_pad_div, g + 1)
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
                _emit_lds_repack(
                    True,
                    jj,
                    k0,
                    tile,
                    rin_a,
                    rout_a,
                    mgpad,
                    K128,
                    KT,
                    tid,
                    BLK,
                    rd_base=base_row * K128,
                    wr_base=pre_g * _a_slab_i32,
                    pack=_GG_SCALE_PACK,
                )
        if bid >= a_blocks:
            bb = bid - a_blocks
            g = bb // b_blocks_pg
            loc = bb % b_blocks_pg
            grp = loc // n_kt
            k0 = (loc % n_kt) * KT
            _emit_lds_repack(
                False,
                grp,
                k0,
                tile,
                rin_b,
                rout_b,
                fx.Int32(N),
                K128,
                KT,
                tid,
                BLK,
                rd_base=g * (N * K128),
                wr_base=g * _b_slab_i32,
                pack=_GG_SCALE_PACK,
            )

    return kern, n_kt, b_blocks_pg


def _build_grouped_mxfp8_nt_kernel(
    K: int,
    G: int,
    N: int,
    BLOCK_M: int = 256,
    BLOCK_N: int = 256,
    group_m: int = 4,
    group_n: int = 0,
    num_xcd: int = 8,
    waves_per_eu: int = 2,
    cbsz: int = 0,
    blgp: int = 0,
    out_fp16: bool = False,
    persistent: bool = False,
    b_kblk: bool = False,
):
    """Grouped MXFP8 NT (out = a @ b^T) with grouped per-tile addressing.

    ``b_kblk``: each group's B is stored K-blocked, [K/128, N, 128], so one K step of a
    tile is a single contiguous run instead of 128 B from each of its rows.
    """
    BLOCK_K = 128
    # B row pitch within one K step, and the B offset of one K step.
    B_ROW = BLOCK_K if b_kblk else K
    B_KSTEP = N * BLOCK_K if b_kblk else BLOCK_K
    assert BLOCK_M % 128 == 0 and BLOCK_N % 256 == 0 and BLOCK_M >= 128 and BLOCK_N >= 256
    assert K % BLOCK_K == 0 and G >= 1
    K_ITERS = K // BLOCK_K
    assert K_ITERS >= 2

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
    SA_TILES = N_TILES_A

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
        prev = _load_go(go_out_div, 0)
        for g in range_constexpr(G):
            nxt = _load_go(go_out_div, g + 1)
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
            tt = xcd_remap_pid(t, total_tiles, num_xcd)
            # tt -> (group_idx, tile_start); the scan also accumulates the group's
            # 64-row A-scale slab base sa_pre = go_pre[group_idx].
            cum = fx.Int32(0)
            group_idx = fx.Int32(0)
            tile_start = fx.Int32(0)
            sa_pre = fx.Int32(0)
            sacc = fx.Int32(0)
            p2 = _load_go(go_out_div, 0)
            sp = _load_go(go_pad_div, 0)
            for g in range_constexpr(G):
                nx = _load_go(go_out_div, g + 1)
                tg = ceildiv(nx - p2, BLOCK_M) * n_blocks
                nc = cum + tg
                inq = (tt >= cum) & (tt < nc)
                group_idx = arith.select(inq, fx.Int32(g), group_idx)
                tile_start = arith.select(inq, cum, tile_start)
                sa_pre = arith.select(inq, sacc, sa_pre)
                sn = _load_go(go_pad_div, g + 1)
                sacc = sacc + ceildiv(sn - sp, 64)
                cum = nc
                p2 = nx
                sp = sn

            m_start = _load_go(go_out_div, group_idx)  # tight C base
            m_end = _load_go(go_out_div, group_idx + 1)  # tight C end (store bound)
            m_start_pad = _load_go(go_pad_div, group_idx)  # padded A DATA base (32-aligned)
            m_total_pad = _load_go(go_pad_div, G)
            local = tt - tile_start
            local_block_m, block_n = _grouped_block_mn(
                local, m_start, m_end, n_blocks, BLOCK_M, group_m, group_n
            )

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

            gA = make_fp8_buffer_tensor_rebased(A, F8_IR_t, a_base, a_nrec)
            gB = make_fp8_buffer_tensor_rebased(B_T, F8_IR_t, b_base, b_nrec)
            a_div = fx.logical_divide(gA, fx.make_layout(1, 1))
            b_div = fx.logical_divide(gB, fx.make_layout(1, 1))

            gl_off_a = compute_global_swizzle(lane_id, wave_id, K, N_LDS_ROUNDS, preshuffled=False)
            gl_off_b = compute_global_swizzle(lane_id, wave_id, B_ROW, N_LDS_ROUNDS, preshuffled=False)

            mfma = MfmaScale16x16x128(N_TILES_A, N_TILES_B, cbsz=cbsz, blgp=blgp)

            a_g2s = G2SLoader(a_div, gl_off_a, N_LDS_STEPS_A, F8_IR_t, wave_id)
            b_g2s = G2SLoader(b_div, gl_off_b, N_LDS_STEPS_B, F8_IR_t, wave_id)
            a_s2r = S2RLoader(wave_m, N_TILES_A)
            b_s2r = S2RLoader(wave_n, N_TILES_B)

            sa_s2r = ScaleS2R(A_scale, c_scale_rows, K, SA_TILES, pack=_GG_SCALE_PACK)
            sb_s2r = ScaleBComb(B_scale, c_n, K, n_slabs=G, pack=_GG_SCALE_PACK)
            store_c = StoreCPerTensor(None, None, C, m_end, c_n, mfma.idx, N_TILES_A, N_TILES_B, _out_ty)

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
            sb_all = sb_s2r.load(sb_base0, 0, slab=group_idx)
            sb0, sb1 = sb_all[0:2], sb_all[2:4]

            for k in range_constexpr(K_ITERS - 2):
                mfma.opsel = scale_opsel(k, _GG_SCALE_PACK)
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
                sb_alln = sb_s2r.load(sb_base0, k + 1, slab=group_idx)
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
            mfma.opsel = scale_opsel(K_ITERS - 2, _GG_SCALE_PACK)
            sa0n = sa_s2r.load(sa_base0, K_ITERS - 1)
            sa1n = sa_s2r.load(sa_base1, K_ITERS - 1)
            sb_alln = sb_s2r.load(sb_base0, K_ITERS - 1, slab=group_idx)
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
            mfma.opsel = scale_opsel(K_ITERS - 1, _GG_SCALE_PACK)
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
        c_scale_rows: fx.Int32,  # A-scale slab rows = a_ngrp_ub*64 -> ScaleS2R buffer sizing
        c_n: fx.Int32,
    ):
        _emit(A, B_T, C, A_scale, B_scale, group_offs, group_offs_out, c_scale_rows, c_n)

    return kernel_grouped_mxfp8_nt, BLOCK_M, BLOCK_N, waves_per_eu


# ── Host wrapper ─────────────────────────────────────────────────────────────

_GNT_FUSED_CACHE: dict = {}  # (K, G, N, bm, gm, xcd, gn, cbsz, blgp, out_fp16, persist) -> launch
_GNT_WS_CACHE: dict = {}  # (M_pad, N, K128, G, device, stream) -> (a_sp, b_sp, a_blocks, a_ngrp)

# fwd/dgrad NT autotune. The launch is M-generic (M is a runtime arg), so the config race
# keys on the static shape plus a coarse token regime (no M_pad) and is reused for every M
# in that regime.

# tokens/group points the race times on (geomean). The swizzle is not M-invariant: a single
# midpoint mis-picks a cfg that wins there but loses at the range ends, so two spread steady
# points reward range-robust cfgs.
_GNT_PM_CANON = (2048, 8192)
# Below this many average padded tokens/group most tile rows are padding and the ranking follows
# the group-size distribution (tile count per group, tail, occupancy), which no balanced point
# reproduces: bm=128 loses on balanced 192+ tokens/group yet wins on skewed ~100-token layouts.
# That regime races on the first call's own layout instead (NT overwrites C, so it is idempotent).
_GNT_SMALL_M = 1024


def _gnt_nt_candidates(N):
    """Flat (bm,gm,xcd,gn) autotune candidate list; cand[0] is the base reference."""
    return [
        (256, 4, 4, 0),  # base ref (default); wins the large majority of shapes
        (256, 8, 4, 0),  # gm=8 — wins dsv3-GateUP fwd (M=2048)
        (256, 4, 8, 0),  # xcd=8 — wins qwen3-Down fwd (M=2048)
        (256, 1, 4, 0),  # gm=1 — wins several other MX MoE shapes (off-bench)
        (128, 4, 4, 0),  # bm=128 — 2 WG/CU; wins from ~4096 tokens/group up
    ]


def _get_nt_launch(K, G, N, bm, gm, xcd, gn, cbsz, blgp, out_fp16, persistent, b_kblk=False):
    fk = (K, G, N, bm, gm, xcd, gn, cbsz, blgp, out_fp16, persistent, b_kblk)
    launch = _GNT_FUSED_CACHE.get(fk)
    if launch is None:
        launch = _compile_grouped_mxfp8_nt_fused(
            K, G, N, bm, gm, xcd, gn, cbsz, blgp, out_fp16, persistent, b_kblk
        )
        _GNT_FUSED_CACHE[fk] = launch
    return launch


def _canon_nt_targs(args, K, G, N, pm):
    """Synthetic balanced args at `pm` tokens/group (dummy content, only shapes drive timing);
    reuses the M-independent b-side from `args`. Returns (targs, out_c=numeric-guard ref)."""
    dev = args[2].device
    stream = args[15]
    M_c = G * pm
    K128 = K // 128
    nsc = K // 32  # nsc % 4 == 0 (K % 128 == 0) so the int32 view is exact

    a8_c = torch.randint(0, 127, (M_c, K), device=dev, dtype=torch.int8)
    out_c = torch.empty((M_c, N), device=dev, dtype=args[2].dtype)
    a_scale_c = torch.randint(120, 128, (M_c, nsc), device=dev, dtype=torch.uint8)
    a_raw_c = a_scale_c.view(torch.int32).reshape(-1)
    a_sp_c, b_sp_c, a_blocks_c, a_ngrp_c = _get_grouped_mx_workspace(M_c, N, K128, G, dev, stream)

    n_blocks = (N + _BLOCK_N - 1) // _BLOCK_N
    # One targs is raced against every candidate, so size the grid for the smallest tile;
    # a larger bm just leaves the tail of the grid to exit immediately.
    min_bm = min(c[0] for c in _gnt_nt_candidates(N))
    grid_upper_c = ((M_c + min_bm - 1) // min_bm + G) * n_blocks
    go_c = (torch.arange(0, G + 1, dtype=torch.int64, device=dev) * pm).view(torch.int32)

    targs = (
        a8_c,
        args[1],  # b8 (weights, M-independent)
        out_c,
        a_raw_c,
        args[4],  # b_raw (b scales, M-independent)
        a_sp_c,
        b_sp_c,
        go_c,  # go_pad (balanced, fully packed)
        go_c,  # go_out (== go_pad)
        M_c,
        a_ngrp_c * 64,
        N,
        a_blocks_c,
        a_ngrp_c,
        grid_upper_c,
        stream,
    )
    return targs, out_c


# Never adopt a config that drifts from the base at any point; adopt one only if the geomean over
# the points is >=1.5% faster than the base.
_GNT_RACE = Race.interleaved(1, 50, warmup=250, visit=(0, 5), margin=0.985, check="match")
_GROUPED_GEMM_MXFP8 = Op("grouped_gemm_mxfp8")


def _gnt_entry(cfg, K, G, N, cbsz, blgp, out_fp16, persistent, tuned=True, b_kblk=False):
    return Entry(cfg, _get_nt_launch(K, G, N, *cfg, cbsz, blgp, out_fp16, persistent, b_kblk), tuned=tuned)


def _gnt_probe(args, K, G, N, call_point=None):
    """Canonical synthetic tensors (the race needs only the static shape, ``args``' b-side), or
    in the small-M regime the call's own ``call_point``."""
    if call_point is not None:
        return RealArgs(call_point)
    return Synthetic(lambda: [Point(*_canon_nt_targs(args, K, G, N, pm)) for pm in _GNT_PM_CANON])


def _pick_gnt(key, args, K, G, N, cbsz, blgp, out_fp16, persistent, call_point=None, b_kblk=False):
    cfgs = _gnt_nt_candidates(N)
    space = staged(Refine(lambda _prev: cfgs, _GNT_RACE), base=cfgs[0])
    build = _GROUPED_GEMM_MXFP8.build(
        lambda cfg: _gnt_entry(cfg, K, G, N, cbsz, blgp, out_fp16, persistent, b_kblk=b_kblk)
    )
    res = _GROUPED_GEMM_MXFP8.pick(key, space, probe=_gnt_probe(args, K, G, N, call_point), build=build)
    return build.winner(res)


def _compile_grouped_mxfp8_nt_fused(K, G, N, bm, gm, xcd, gn, cbsz, blgp, out_fp16, persistent, b_kblk=False):
    K128 = K // 128
    pre_kern, n_kt, b_blocks_pg = _build_grouped_preshuffle_kernel(K128, G, N)
    gemm_kern, BM, BN, wpe = _build_grouped_mxfp8_nt_kernel(
        K=K,
        G=G,
        N=N,
        BLOCK_M=bm,
        BLOCK_N=_BLOCK_N,
        group_m=gm,
        group_n=gn,
        num_xcd=xcd,
        cbsz=cbsz,
        blgp=blgp,
        out_fp16=out_fp16,
        persistent=persistent,
        b_kblk=b_kblk,
    )

    @flyc.jit
    def launch_grouped_mxfp8_nt_fused(
        a8: fx.Tensor,
        b8: fx.Tensor,
        C: fx.Tensor,
        a_raw: fx.Tensor,
        b_raw: fx.Tensor,
        a_sp: fx.Tensor,
        b_sp: fx.Tensor,
        group_offs: fx.Tensor,
        group_offs_out: fx.Tensor,
        c_m_pad: fx.Int32,  # padded A rows (M_pad) -> preshuffle raw-read bound
        c_scale_rows: fx.Int32,  # a_ngrp_ub*64 -> A-scale slab buffer sizing
        c_n: fx.Int32,
        a_blocks: fx.Int32,
        a_ngrp: fx.Int32,
        grid_upper: fx.Int32,
        stream: fx.Stream,
    ):
        pre_kern(a_raw, b_raw, a_sp, b_sp, group_offs, c_m_pad, a_blocks, a_ngrp).launch(
            grid=(a_blocks + G * b_blocks_pg, 1, 1), block=(_PRESHUF_BLK, 1, 1), stream=stream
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
            value_attrs=make_value_attrs(wpe, 0, "512,512"),
        ).launch(grid=(grid_x, 1, 1), block=(512, 1, 1), stream=stream)

    # Bypass RegAllocGreedy ForceGlobal corruption caused by uncompacted SlotIndexes
    # in FlyDSL LLVM (pre-llvm/llvm-project#235806), which inflates K-loop SlotIndex spans
    # ~4.3x and causes 25-29 VGPR spills inside kernel_grouped_mxfp8_nt.
    launch_grouped_mxfp8_nt_fused.compile_hints["llvm_options"] = {
        "greedy-reverse-local-assignment": True,
    }
    return launch_grouped_mxfp8_nt_fused


def _get_grouped_mx_workspace(M_pad, N, K128, G, device, stream):
    key = (M_pad, N, K128, G, device, stream)
    e = _GNT_WS_CACHE.get(key)
    if e is None:
        # a_ngrp = per-group 64-row-slab count upper bound; host over-allocates since
        # the exact count is device-only (each group adds at most one partial slab).
        a_ngrp = (M_pad + 63) // 64 + G
        b_ngrp_pg = ((N + 255) // 256) * 4
        n_kt = (K128 + _PRESHUF_KT - 1) // _PRESHUF_KT
        K128p = ceildiv(K128, _GG_SCALE_PACK)  # packed K-groups (PACK scales / dword)
        a_blocks = a_ngrp * n_kt
        a_sp = torch.empty(a_ngrp * K128p * 256, dtype=torch.int32, device=device)
        b_sp = torch.empty(G * b_ngrp_pg * K128p * 256, dtype=torch.int32, device=device)
        e = (a_sp, b_sp, a_blocks, a_ngrp)
        _GNT_WS_CACHE[key] = e
    return e


def grouped_gemm_mxfp8_flydsl_kernel(
    a: "torch.Tensor",
    a_scale: "torch.Tensor",
    b: "torch.Tensor",
    b_scale: "torch.Tensor",
    group_offs: "torch.Tensor",  # padded read offsets [G+1]
    N: int,
    K: int,
    group_offs_out: "torch.Tensor | None" = None,  # tight write offsets [G+1]; None => group_offs
    out_dtype: torch.dtype = torch.bfloat16,
    num_cu: "int | None" = -1,
    out: "torch.Tensor | None" = None,
    b_k_blocked: bool = False,
) -> "torch.Tensor":
    """FlyDSL MXFP8 grouped NT GEMM (fwd / dgrad).

    By default returns a newly allocated C [M_pad, N].  ``out`` lets fused
    multi-stage callers provide the tight [M, N] destination used with
    ``group_offs_out`` and avoid an otherwise redundant allocation/copy.
    ``b_k_blocked``: ``b`` keeps its [G, N, K] shape but each group's bytes are laid
    out [K/128, N, 128] (see ``quant_mxfp8_raw_batched(kblk=True)``).
    """
    assert a.ndim == 2 and b.ndim == 3
    M_pad = a.shape[0]
    G = b.shape[0]
    assert b.shape[1] == N and b.shape[2] == K and a.shape[1] == K
    assert K % 128 == 0 and K >= 256
    out_fp16 = out_dtype == torch.float16
    cbsz = 1 if a.dtype == torch.float8_e5m2 else 0
    blgp = 1 if b.dtype == torch.float8_e5m2 else 0
    K128 = K // 128

    a_raw = (a_scale if a_scale.is_contiguous() else a_scale.contiguous()).view(torch.int32).reshape(-1)
    b_raw = (b_scale if b_scale.is_contiguous() else b_scale.contiguous()).view(torch.int32).reshape(-1)
    a8 = a.contiguous().view(torch.int8)
    b8 = b.contiguous().view(torch.int8)
    if out is None:
        out = torch.empty((M_pad, N), dtype=out_dtype, device=a.device)
    else:
        assert out.ndim == 2 and out.shape[1] == N
        assert out.dtype == out_dtype and out.device == a.device
        assert out.is_contiguous()

    _go_pad = group_offs if group_offs.dtype == torch.int64 else group_offs.to(torch.int64)
    # None => write in the padded read layout (matches the Triton MX grouped wrapper).
    if group_offs_out is None:
        group_offs_out = group_offs
    _go_out = group_offs_out if group_offs_out.dtype == torch.int64 else group_offs_out.to(torch.int64)
    go_pad = _go_pad.view(torch.int32)
    go_out = _go_out.view(torch.int32)

    stream = torch.cuda.current_stream()
    a_sp, b_sp, a_blocks, a_ngrp = _get_grouped_mx_workspace(M_pad, N, K128, G, a.device, stream)

    n_blocks = (N + _BLOCK_N - 1) // _BLOCK_N

    persistent = num_cu is not None and num_cu > 0

    def _args(grid_upper):
        return (
            a8,
            b8,
            out,
            a_raw,
            b_raw,
            a_sp,
            b_sp,
            go_pad,
            go_out,
            M_pad,
            a_ngrp * 64,
            N,
            a_blocks,
            a_ngrp,
            grid_upper,
            stream,
        )

    small_m = M_pad < _GNT_SMALL_M * G
    key = (N, K, G, cbsz, blgp, out_fp16, persistent, small_m, b_k_blocked)

    def _make():
        # small M races on this call, with the grid sized for the smallest candidate tile
        call_point = None
        if small_m:
            min_bm = min(c[0] for c in _gnt_nt_candidates(N))
            call_point = Point(_args(((M_pad + min_bm - 1) // min_bm + G) * n_blocks), out)
        return _pick_gnt(key, _args(0), K, G, N, cbsz, blgp, out_fp16, persistent, call_point, b_k_blocked)

    entry = _GROUPED_GEMM_MXFP8.entry(key, _make)
    # The device-side tile count sums ceildiv(tight length, bm) over the groups, so the
    # grid has to follow the chosen bm or the trailing tiles never launch.
    bm = entry.config[0]
    _GROUPED_GEMM_MXFP8.launch(entry, _args(((M_pad + bm - 1) // bm + G) * n_blocks))
    return out


# WGRAD (variable-K TN): C[g] (OUT_M, OUT_N) = LHS[:, g] @ RHS[:, g]^T, contraction =
# per-group M_g tokens (padded to a multiple of BLOCK_K=128). K128 = M_total//128 is a
# runtime arg (no per-group slab rebase; whole-tensor A/B preshuffle).


def _build_grouped_wgrad_preshuffle_kernel(OUT_M: int, OUT_N: int, KT: int = _PRESHUF_KT, BLK: int = 256):
    """LHS (layout 1) + RHS (B-comb layout 3) E8M0 scale preshuffle for the wgrad.

    Returns ``(kern, a_ngrp, b_ngrp)``.
    """
    a_ngrp = ceildiv(OUT_M, 64)
    b_ngrp = ((OUT_N + 255) // 256) * 4

    @fx.struct
    class Smem:
        tile: fx.Array[fx.Int32, 64 * KT, 16]

    @flyc.kernel(name="mxfp8_grouped_wgrad_scale_preshuffle", known_block_size=[BLK, 1, 1])
    def kern(
        a_raw: fx.Tensor,
        b_raw: fx.Tensor,
        a_sp: fx.Tensor,
        b_sp: fx.Tensor,
        k128: fx.Int32,  # contraction blocks = M_total // 128
        n_kt: fx.Int32,  # ceildiv(k128, KT)
        a_blocks: fx.Int32,  # a_ngrp * n_kt
    ):
        bid = fx.block_idx.x
        tid = fx.thread_idx.x
        tile = fx.SharedAllocator().allocate(Smem).peek().tile
        rin_a = _buffer_ops.create_buffer_resource(
            a_raw, max_size=False, num_records_bytes=fx.Int32(OUT_M) * k128 * 4
        )
        rin_b = _buffer_ops.create_buffer_resource(
            b_raw, max_size=False, num_records_bytes=fx.Int32(OUT_N) * k128 * 4
        )
        rout_a = _buffer_ops.create_buffer_resource(
            a_sp, max_size=False, num_records_bytes=fx.Int32(a_ngrp) * k128 * 256 * 4
        )
        rout_b = _buffer_ops.create_buffer_resource(
            b_sp, max_size=False, num_records_bytes=fx.Int32(b_ngrp) * k128 * 256 * 4
        )
        # wgrad ks0 is only 128-aligned (runtime), so op_sel can't pick a packed byte -> pack=1.
        if bid < a_blocks:
            _emit_lds_repack(
                True,
                bid // n_kt,
                (bid % n_kt) * KT,
                tile,
                rin_a,
                rout_a,
                fx.Int32(OUT_M),
                k128,
                KT,
                tid,
                BLK,
                pack=1,
            )
        if bid >= a_blocks:
            bb = bid - a_blocks
            _emit_lds_repack(
                False,
                bb // n_kt,
                (bb % n_kt) * KT,
                tile,
                rin_b,
                rout_b,
                fx.Int32(OUT_N),
                k128,
                KT,
                tid,
                BLK,
                pack=1,
            )

    return kern, a_ngrp, b_ngrp


def _build_grouped_mxfp8_wgrad_kernel(
    OUT_M: int,
    OUT_N: int,
    G: int,
    BLOCK_M: int = 256,
    BLOCK_N: int = 256,
    group_m: int = 4,
    group_n: int = 0,
    num_xcd: int = 8,
    waves_per_eu: int = 2,
    cbsz: int = 0,
    blgp: int = 0,
    out_fp16: bool = False,
    chunk: int = 8,
    beta_is_one: bool = False,  # epilogue accumulates (C += acc) instead of overwriting
    out_fp32: bool = False,  # C is fp32 (fused main_grad accumulate target)
):
    """Grouped MXFP8 variable-K wgrad (runtime per-group contraction M_g)."""
    BLOCK_K = 128
    assert BLOCK_M % 128 == 0 and BLOCK_N % 256 == 0 and BLOCK_M >= 128 and BLOCK_N >= 256
    assert G >= 1
    assert chunk % 2 == 0, "chunk must be even so the distance-2 ping-pong resets at the chunk boundary"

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
    SA_TILES = N_TILES_A
    N_BLOCKS_M = ceildiv(OUT_M, BLOCK_M)
    N_BLOCKS_N = ceildiv(OUT_N, BLOCK_N)
    TILES_PER_GROUP = N_BLOCKS_M * N_BLOCKS_N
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
        A: fx.Tensor,  # LHS [OUT_M, M_total] fp8
        B: fx.Tensor,  # RHS [OUT_N, M_total] fp8
        C: fx.Tensor,  # [G, OUT_M, OUT_N]
        A_scale: fx.Tensor,  # preshuffled LHS scale (layout 1)
        B_scale: fx.Tensor,  # preshuffled RHS scale (B-comb layout 3)
        group_offs: fx.Tensor,  # padded per-group M offsets (int32 view of int64 [G+1])
        m_total: fx.Int32,  # total padded contraction length (LHS/RHS leading dim)
    ):
        F8_IR_t = fx.Float8E4M3FN.ir_type
        _out_ty = fx.Float32 if out_fp32 else (fx.Float16 if out_fp16 else fx.BFloat16)
        go = fx.rocdl.make_buffer_tensor(group_offs, max_size=False, num_records_bytes=(G + 1) * 8)
        go_div = fx.logical_divide(go, fx.make_layout(1, 1))
        lds = fx.SharedAllocator().allocate(SharedStorage).peek()
        pid = fx.block_idx.x

        def _do_tile(t):
            tt = xcd_remap_pid(t, TOTAL, num_xcd)
            group_idx, block_m, block_n = _wgrad_block_mn(
                tt, G, TILES_PER_GROUP, N_BLOCKS_M, N_BLOCKS_N, group_m, group_n, False
            )
            m_start = _load_go(go_div, group_idx)
            m_end = _load_go(go_div, group_idx + 1)
            k_iters = (m_end - m_start) // BLOCK_K  # runtime; M_g padded to 128 -> exact
            ks0 = m_start // BLOCK_K  # scale K128-block base for this group
            if const_expr(beta_is_one):
                # An empty group adds nothing to C: skip its slab's read-modify-write.
                if k_iters > fx.Int32(0):
                    _tile_body(group_idx, block_m, block_n, m_start, k_iters, ks0)
            else:
                _tile_body(group_idx, block_m, block_n, m_start, k_iters, ks0)

        def _tile_body(group_idx, block_m, block_n, m_start, k_iters, ks0):
            lane_id = fx.thread_idx.x % 64
            wave_id = fx.thread_idx.x // 64
            wave_m = wave_id // 4
            wave_n = wave_id % 4

            a_cur0 = lds.A_lds_cur_0
            a_cur1 = lds.A_lds_cur_1
            a_next0 = lds.A_lds_next_0
            a_next1 = lds.A_lds_next_1
            b_cur0 = lds.B_lds_cur_0
            b_cur1 = lds.B_lds_cur_1
            b_next0 = lds.B_lds_next_0
            b_next1 = lds.B_lds_next_1

            # SRD base = row_base*m_total + m_start; num_records bounds to the tensor end.
            mt_i = arith.index_cast(T.index, m_total)
            a_row = block_m * BLOCK_M
            b_row = block_n * BLOCK_N
            ms_i = arith.index_cast(T.index, m_start)
            a_base = arith.index_cast(T.index, a_row) * mt_i + ms_i
            b_base = arith.index_cast(T.index, b_row) * mt_i + ms_i
            a_nrec = arith.index_cast(T.index, fx.Int32(OUT_M)) * mt_i - a_base
            b_nrec = arith.index_cast(T.index, fx.Int32(OUT_N)) * mt_i - b_base
            gA = make_fp8_buffer_tensor_rebased(A, F8_IR_t, a_base, a_nrec)
            gB = make_fp8_buffer_tensor_rebased(B, F8_IR_t, b_base, b_nrec)
            a_div = fx.logical_divide(gA, fx.make_layout(1, 1))
            b_div = fx.logical_divide(gB, fx.make_layout(1, 1))

            gl_off_a = compute_global_swizzle(lane_id, wave_id, m_total, N_LDS_ROUNDS, preshuffled=False)
            gl_off_b = compute_global_swizzle(lane_id, wave_id, m_total, N_LDS_ROUNDS, preshuffled=False)

            A1off = LDS_BLOCK_M * m_total  # region1 = OUT_M rows [LDS_BLOCK_M, BLOCK_M)
            B1off = LDS_BLOCK_N * m_total

            mfma = MfmaScale16x16x128(N_TILES_A, N_TILES_B, cbsz=cbsz, blgp=blgp)
            a_g2s = G2SLoader(a_div, gl_off_a, N_LDS_STEPS_A, F8_IR_t, wave_id)
            b_g2s = G2SLoader(b_div, gl_off_b, N_LDS_STEPS_B, F8_IR_t, wave_id)
            a_s2r = S2RLoader(wave_m, N_TILES_A)
            b_s2r = S2RLoader(wave_n, N_TILES_B)

            sa_s2r = ScaleS2R(A_scale, OUT_M, m_total, SA_TILES, pack=1)  # wgrad: unpacked scales
            sb_s2r = ScaleBComb(B_scale, OUT_N, m_total, pack=1)
            store_c = StoreCPerTensor(
                None,
                None,
                C,
                (group_idx + 1) * OUT_M,
                OUT_N,
                mfma.idx,
                N_TILES_A,
                N_TILES_B,
                _out_ty,
                beta_is_one=beta_is_one,
            )

            wave_m_offset = wave_m * (N_TILES_A * 16)
            wave_n_offset = wave_n * (N_TILES_B * 16)
            sa_base0 = a_row + wave_m_offset
            sa_base1 = sa_base0 + fx.Int32(LDS_BLOCK_M)
            sb_base0 = b_row + wave_n_offset

            # Prologue: tile 0 -> cur, tile 1 -> next (distance-2 prelude).
            b_g2s.load(b_cur0, 0 + 0 * BLOCK_K)
            a_g2s.load(a_cur0, 0 + 0 * BLOCK_K)
            b_g2s.load(b_cur1, B1off + 0 * BLOCK_K)
            a_g2s.load(a_cur1, A1off + 0 * BLOCK_K)
            if wave_m == 1:
                rocdl.s_barrier()
            wait_barrier(N_LDS_STEPS_A + N_LDS_STEPS_B)
            b_g2s.load(b_next0, 0 + 1 * BLOCK_K)
            a_g2s.load(a_next0, 0 + 1 * BLOCK_K)
            b_g2s.load(b_next1, B1off + 1 * BLOCK_K)
            wait_barrier(N_LDS_STEPS_A + 2 * N_LDS_STEPS_B)

            base_row = group_idx * OUT_M + a_row + wave_m_offset
            base_col = b_row + wave_n_offset

            # rmem accumulators carry across the dynamic chunk loop via memory; zero-init once.
            acc00 = [fx.make_rmem_tensor(fx.make_layout(4, 1), fx.Float32) for _ in range_constexpr(N_ACCUMS)]
            acc01 = [fx.make_rmem_tensor(fx.make_layout(4, 1), fx.Float32) for _ in range_constexpr(N_ACCUMS)]
            acc10 = [fx.make_rmem_tensor(fx.make_layout(4, 1), fx.Float32) for _ in range_constexpr(N_ACCUMS)]
            acc11 = [fx.make_rmem_tensor(fx.make_layout(4, 1), fx.Float32) for _ in range_constexpr(N_ACCUMS)]
            for q in (acc00, acc01, acc10, acc11):
                for r in q:
                    fx.memref_store_vec(mfma.zero_value, r)

            # MAIN: every FULL chunk runs the SSA-accumulator body (memref RMW only at the
            # chunk boundary); the dynamic loop carries just the 8 swapped buffer refs.
            _nfull = k_iters // chunk
            for _c in range(_nfull):
                (a_cur0, a_cur1, b_cur0, b_cur1, a_next0, a_next1, b_next0, b_next1) = _wgrad_ssa_chunk(
                    _c * chunk,
                    chunk,
                    ks0,
                    BLOCK_K,
                    A1off,
                    B1off,
                    a_g2s,
                    b_g2s,
                    a_s2r,
                    b_s2r,
                    sa_s2r,
                    sb_s2r,
                    mfma,
                    a_cur0,
                    a_cur1,
                    b_cur0,
                    b_cur1,
                    a_next0,
                    a_next1,
                    b_next0,
                    b_next1,
                    acc00,
                    acc01,
                    acc10,
                    acc11,
                    sa_base0,
                    sa_base1,
                    sb_base0,
                    N_ACCUMS,
                    N_LDS_STEPS_A,
                    N_LDS_STEPS_B,
                )

            # TAIL: the k_iters%chunk remainder tiles, per-tile (k_abs<k_iters) guarded.
            _tail0 = _nfull * chunk
            for _j in range_constexpr(chunk):
                k_abs = _tail0 + _j
                if k_abs < k_iters:
                    _wgrad_mx_body_4buf(
                        k_abs,
                        ks0,
                        BLOCK_K,
                        A1off,
                        B1off,
                        a_g2s,
                        b_g2s,
                        a_s2r,
                        b_s2r,
                        sa_s2r,
                        sb_s2r,
                        mfma,
                        a_cur0,
                        a_cur1,
                        b_cur0,
                        b_cur1,
                        a_next0,
                        a_next1,
                        b_next0,
                        b_next1,
                        acc00,
                        acc01,
                        acc10,
                        acc11,
                        sa_base0,
                        sa_base1,
                        sb_base0,
                        N_LDS_STEPS_A,
                        N_LDS_STEPS_B,
                    )
                a_cur0, a_next0 = a_next0, a_cur0
                a_cur1, a_next1 = a_next1, a_cur1
                b_cur0, b_next0 = b_next0, b_cur0
                b_cur1, b_next1 = b_next1, b_cur1

            c00_frag = [Vec(fx.memref_load_vec(r)) for r in acc00]
            c01_frag = [Vec(fx.memref_load_vec(r)) for r in acc01]
            c10_frag = [Vec(fx.memref_load_vec(r)) for r in acc10]
            c11_frag = [Vec(fx.memref_load_vec(r)) for r in acc11]
            _store_quadrants(
                store_c,
                c00_frag,
                c01_frag,
                c10_frag,
                c11_frag,
                base_row,
                base_col,
                LDS_BLOCK_M,
                LDS_BLOCK_N,
            )

        _do_tile(pid)

    return kernel_grouped_mxfp8_wgrad, BLOCK_M, BLOCK_N, waves_per_eu, TOTAL


# ── wgrad host wrapper ───────────────────────────────────────────────────────

_GWG_FUSED_CACHE: dict = {}  # (OUT_M, OUT_N, G, bm, bn, gm, xcd, gn, cbsz, blgp, out_fp16, beta1, out_fp32) -> launch
_GWG_WS_CACHE: dict = {}  # (OUT_M, OUT_N, device, stream) -> (a_sp, b_sp), sized to the largest K128 seen

# variable-K wgrad config autotune (mirrors the fwd/dgrad NT path).


def _gwg_wgrad_candidates():
    """(bm,bn,gm,xcd,gn) autotune candidates; cand[0] is the base reference.
    bm=256 dominates (bm=128 measured ~1.3x slower); the win at the DSv3 dW2 shape is xcd 8->1."""
    return [
        (256, 256, 4, 8, 0),  # base ref
        (256, 256, 4, 1, 0),  # xcd=1 -- wins the DSv3 dW2 shape (~5%)
        (256, 256, 1, 1, 0),
        (256, 256, 8, 4, 0),
        # occupancy-bound at G=32: more L2 swizzles + a smaller-A-LDS tile
        (256, 256, 2, 1, 0),
        (256, 256, 8, 1, 0),
        (256, 256, 16, 1, 0),
        (128, 256, 4, 1, 0),  # bm=128 -> ~96KB LDS (less A): occupancy vs ~1.3x MFMA loss
        (128, 256, 8, 1, 0),
    ]


def _get_wgrad_launch(
    OUT_M, OUT_N, G, bm, bn, gm, xcd, gn, cbsz, blgp, out_fp16, beta_is_one, out_fp32=False
):
    fk = (OUT_M, OUT_N, G, bm, bn, gm, xcd, gn, cbsz, blgp, out_fp16, beta_is_one, out_fp32)
    launch = _GWG_FUSED_CACHE.get(fk)
    if launch is None:
        launch = _compile_grouped_mxfp8_wgrad_fused(
            OUT_M, OUT_N, G, bm, bn, gm, xcd, gn, cbsz, blgp, out_fp16, beta_is_one, out_fp32
        )
        _GWG_FUSED_CACHE[fk] = launch
    return launch


# The base is always cand[0]: every other candidate is only ever accepted by scoring it against
# the base's output, so the base is the one config nothing checks. Partial M/N tiles need no
# filter: A/B reads are buffer-bounds clamped and StoreC drops the OOB rows/cols, so every
# candidate is legal at any OUT_M/OUT_N.
# Adopt only if >=1.5% faster than the base.
_GWG_RACE = Race.interleaved(1, 50, warmup=250, visit=(0, 5), margin=0.985, check=MatchBase(n=None))
_GROUPED_GEMM_MXFP8_VARIABLE_K = Op("grouped_gemm_mxfp8_variable_k", release=True)


def _gwg_entry(cfg, OUT_M, OUT_N, G, cbsz, blgp, out_fp16, beta_is_one, tuned=True, out_fp32=False):
    launch = _get_wgrad_launch(
        OUT_M, OUT_N, G, *cfg, cbsz, blgp, out_fp16, beta_is_one=beta_is_one, out_fp32=out_fp32
    )
    return Entry(cfg, launch, tuned=tuned)


def _gwg_probe(args, beta_is_one):
    """The caller's own arguments, or at beta=1 a scratch output: beta=1 accumulates into it, so
    re-launching there would corrupt the caller's gradient."""
    if not beta_is_one:
        return RealArgs(Point(args, args[2]))

    def scratch():
        out_s = torch.empty_like(args[2])
        return [Point(args[:2] + (out_s,) + args[3:], out_s)]

    return Synthetic(scratch)


def _pick_gwg(key, args, OUT_M, OUT_N, G, cbsz, blgp, out_fp16, beta_is_one, out_fp32=False):
    """The beta=0 entry for the shape (a beta=1 call runs it with the accumulating epilogue).
    Timed at beta=0 for either beta, unlike the fp8 wgrad, which times at beta=1 because the C
    read-back reorders its candidates; whether it reorders these is unmeasured."""
    cfgs = _gwg_wgrad_candidates()
    space = staged(Refine(lambda _prev: cfgs, _GWG_RACE), base=cfgs[0])
    build = _GROUPED_GEMM_MXFP8_VARIABLE_K.build(
        lambda cfg: _gwg_entry(cfg, OUT_M, OUT_N, G, cbsz, blgp, out_fp16, False, out_fp32=out_fp32)
    )
    res = _GROUPED_GEMM_MXFP8_VARIABLE_K.pick(key, space, probe=_gwg_probe(args, beta_is_one), build=build)
    return build.winner(res)


def _compile_grouped_mxfp8_wgrad_fused(
    OUT_M, OUT_N, G, bm, bn, gm, xcd, gn, cbsz, blgp, out_fp16, beta_is_one=False, out_fp32=False
):
    pre_kern, a_ngrp, b_ngrp = _build_grouped_wgrad_preshuffle_kernel(OUT_M, OUT_N)
    gemm_kern, BM, BN, wpe, TOTAL = _build_grouped_mxfp8_wgrad_kernel(
        OUT_M=OUT_M,
        OUT_N=OUT_N,
        G=G,
        BLOCK_M=bm,
        BLOCK_N=bn,
        group_m=gm,
        group_n=gn,
        num_xcd=xcd,
        cbsz=cbsz,
        blgp=blgp,
        out_fp16=out_fp16,
        beta_is_one=beta_is_one,
        out_fp32=out_fp32,
    )

    @flyc.jit
    def launch_grouped_mxfp8_wgrad_fused(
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
            grid=(pre_grid, 1, 1), block=(_PRESHUF_BLK, 1, 1), stream=stream
        )
        gemm_kern(
            a8,
            b8,
            C,
            a_sp,
            b_sp,
            group_offs,
            m_total,
            value_attrs=make_value_attrs(wpe, 0, "512,512"),
        ).launch(grid=(TOTAL, 1, 1), block=(512, 1, 1), stream=stream)

    # Bypass RegAllocGreedy ForceGlobal corruption caused by uncompacted SlotIndexes
    # in FlyDSL LLVM (pre-llvm/llvm-project#235806), which inflates K-loop SlotIndex spans
    # ~4.3x and causes 21-44 VGPR spills inside kernel_grouped_mxfp8_wgrad.
    launch_grouped_mxfp8_wgrad_fused.compile_hints["llvm_options"] = {
        "greedy-reverse-local-assignment": True,
    }
    return launch_grouped_mxfp8_wgrad_fused


def _get_grouped_wgrad_workspace(OUT_M, OUT_N, K128, device, stream):
    # Grow-only per (OUT_M, OUT_N): a caller whose contraction length moves every call (the mega
    # MoE's per-call routed rows) would otherwise leave one workspace behind per distinct K128.
    a_numel = ceildiv(OUT_M, 64) * K128 * 256
    b_numel = ((OUT_N + 255) // 256) * 4 * K128 * 256
    key = (OUT_M, OUT_N, device, stream)
    e = _GWG_WS_CACHE.get(key)
    if e is None or e[0].numel() < a_numel:
        # wgrad keeps the unpacked (pack=1) scale layout (runtime per-group ks0 offset).
        a_sp = torch.empty(a_numel, dtype=torch.int32, device=device)
        b_sp = torch.empty(b_numel, dtype=torch.int32, device=device)
        e = (a_sp, b_sp)
        _GWG_WS_CACHE[key] = e
    return e[0][:a_numel], e[1][:b_numel]


def grouped_gemm_mxfp8_variable_k_flydsl_kernel(
    lhs: "torch.Tensor",
    lhs_scale: "torch.Tensor",
    rhs: "torch.Tensor",
    rhs_scale: "torch.Tensor",
    group_offs: "torch.Tensor",  # padded per-group M offsets [G+1]
    OUT_M: int,
    OUT_N: int,
    G: int,
    out_dtype: torch.dtype = torch.bfloat16,
    num_cu: "int | None" = -1,
    beta: float = 0.0,
    out: "torch.Tensor | None" = None,
) -> "torch.Tensor":
    """FlyDSL MXFP8 grouped variable-K wgrad. Returns C [G, OUT_M, OUT_N].

    ``beta=1.0`` accumulates into ``out`` (``out[g] += lhs[:,g] @ rhs[:,g]^T``) in the
    epilogue instead of overwriting it, and therefore requires ``out``.
    """
    assert lhs.ndim == 2 and rhs.ndim == 2
    assert lhs.shape[0] == OUT_M and rhs.shape[0] == OUT_N
    M_total = lhs.shape[1]
    assert rhs.shape[1] == M_total
    assert M_total % 128 == 0
    out_fp16 = out_dtype == torch.float16
    out_fp32 = out_dtype == torch.float32
    cbsz = 1 if lhs.dtype == torch.float8_e5m2 else 0
    blgp = 1 if rhs.dtype == torch.float8_e5m2 else 0
    K128 = M_total // 128

    a_raw = (lhs_scale if lhs_scale.is_contiguous() else lhs_scale.contiguous()).view(torch.int32).reshape(-1)
    b_raw = (rhs_scale if rhs_scale.is_contiguous() else rhs_scale.contiguous()).view(torch.int32).reshape(-1)
    a8 = lhs.contiguous().view(torch.int8)
    b8 = rhs.contiguous().view(torch.int8)
    out = resolve_accum_out(out, beta, (G, OUT_M, OUT_N), lhs.device, out_dtype)
    beta_is_one = beta == 1.0

    _go = group_offs if group_offs.dtype == torch.int64 else group_offs.to(torch.int64)
    go = _go.view(torch.int32)

    stream = torch.cuda.current_stream()
    a_sp, b_sp = _get_grouped_wgrad_workspace(OUT_M, OUT_N, K128, lhs.device, stream)

    a_ngrp = ceildiv(OUT_M, 64)
    b_ngrp = ((OUT_N + 255) // 256) * 4
    n_kt = ceildiv(K128, _PRESHUF_KT)
    a_blocks = a_ngrp * n_kt
    pre_grid = a_blocks + b_ngrp * n_kt

    # Single universal variable-K kernel: chunk-local SSA accumulation, no balance detection.
    args = (a8, b8, out, a_raw, b_raw, a_sp, b_sp, go, M_total, K128, n_kt, a_blocks, pre_grid, stream)
    # beta=1 takes the beta=0 pick for the shape (the same kernel with the accumulating
    # epilogue), and that race runs on a scratch output when beta=0 has not been picked yet.
    key = (OUT_M, OUT_N, G, cbsz, blgp, out_fp16, False, out_fp32)
    entry = _GROUPED_GEMM_MXFP8_VARIABLE_K.entry(
        key, lambda: _pick_gwg(key, args, OUT_M, OUT_N, G, cbsz, blgp, out_fp16, beta_is_one, out_fp32)
    )
    if beta_is_one:
        entry = _GROUPED_GEMM_MXFP8_VARIABLE_K.derived(
            key,
            True,
            entry,
            lambda e: _gwg_entry(e.config, OUT_M, OUT_N, G, cbsz, blgp, out_fp16, True, e.tuned, out_fp32),
        )
    _GROUPED_GEMM_MXFP8_VARIABLE_K.launch(entry, args)
    return out
