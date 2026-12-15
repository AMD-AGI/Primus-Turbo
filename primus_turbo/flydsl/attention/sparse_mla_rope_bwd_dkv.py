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

"""Stages 2 and 3 of the sparse-MLA backward with a scored RoPE tail (sparse_mla_rope_bwd.py): the per-slot dkv
contributions (interm), the 16-bit sort keys, the gather-reduce of interm per kv row into an fp32 dkv, and its
cast to bf16."""

import flydsl.compiler as flyc
import flydsl.expr as fx
from flydsl.expr import const_expr, gpu, range_constexpr, rocdl
from flydsl.expr.typing import T
from flydsl.expr.typing import Vector as Vec


def build_dkv_kernels(H: int, D_V: int, D_QK: int):
    """The interm, sort-key, gather-reduce and cast kernels and their launchers."""
    assert H == 64 and D_V == 512 and D_QK == 576
    D_ROPE = D_QK - D_V
    assert D_ROPE == 64

    @fx.struct
    class DKVShared:
        q_lds: fx.Array[fx.BFloat16, H * D_V, 16]  # 65,536 B (64 KB, bank-conflict-free XOR-swizzled Q_nope)
        do_lds: fx.Array[fx.BFloat16, H * D_V, 16]  # 65,536 B (64 KB, bank-conflict-free XOR-swizzled dO)
        epi_lds: fx.Array[
            fx.BFloat16, 8 * 16 * 64, 16
        ]  # 16 KB: wave-private [16, 64] epilogue staging; Q_rope staging in phase 0
        dsp_lds: fx.Array[
            fx.BFloat16, 2 * 64 * 64, 16
        ]  # 16 KB: dS [64, 64] and P [64, 64]; the LDS of this kernel is 160 KB in total

    @flyc.kernel(known_block_size=[512, 1, 1])
    def _bwd_dkv_interm_kernel(
        Q: fx.Tensor,
        dO: fx.Tensor,
        TopK: fx.Tensor,
        dS_in: fx.Tensor,
        P_in: fx.Tensor,
        Interm_nope: fx.Tensor,
        Interm_rope: fx.Tensor,
        t_start: fx.Int32,
        t_chunk: fx.Int32,
        K_len: fx.Int32,
    ):
        """Per-slot dKV contributions (interm_nope, interm_rope) from P, dS, Q and dO."""
        v8bf_ty = Vec.make_type(8, fx.BFloat16)

        lds = fx.SharedAllocator().allocate(DKVShared).peek()
        q_lds_ptr = lds.q_lds.ptr
        do_lds_ptr = lds.do_lds.ptr
        epi_lds_ptr = lds.epi_lds.ptr
        dsp_lds_ptr = lds.dsp_lds.ptr

        tid = fx.Int32(gpu.thread_idx.x)
        local_t = t_chunk - 1 - fx.Int32(gpu.block_idx.x)
        tok64 = fx.Int64(t_start + local_t)

        wave = tid // 64
        lane = tid % 64
        lane_row = lane % 16
        lane_grp = lane // 16

        q_tok = fx.get_iter(Q) + tok64 * (H * D_QK)
        do_tok = fx.get_iter(dO) + tok64 * (H * D_V)
        topk_tok = fx.get_iter(TopK) + tok64 * fx.Int64(K_len)
        num_k64 = (K_len + 63) // 64
        ds_tok = fx.get_iter(dS_in) + fx.Int64(local_t) * fx.Int64(num_k64) * 4096
        p_tok = fx.get_iter(P_in) + fx.Int64(local_t) * fx.Int64(num_k64) * 4096
        inope_tok = fx.get_iter(Interm_nope) + fx.Int64(local_t) * fx.Int64(K_len) * D_V
        irope_tok = fx.get_iter(Interm_rope) + fx.Int64(local_t) * fx.Int64(K_len) * D_ROPE

        # Phase 0: Burst load Q_nope[64,512], dO[64,512], and stage Q_rope[64,64] into epi_lds[0..4096)
        qvs = [None] * 8
        dovs = [None] * 8
        h_qr = wave * 8 + (lane // 8)
        c_qr = (lane % 8) * 8
        qv_rope = fx.ptr_load(q_tok + fx.Int64(h_qr * D_QK + D_V + c_qr), result_type=v8bf_ty)
        for r_step in range_constexpr(8):
            h_row = r_step * 8 + wave
            qvs[r_step] = fx.ptr_load(q_tok + fx.Int64(h_row * D_QK + lane * 8), result_type=v8bf_ty)
            dovs[r_step] = fx.ptr_load(do_tok + fx.Int64(h_row * D_V + lane * 8), result_type=v8bf_ty)
        swz_qr = ((h_qr & 3) * 16) ^ (((h_qr >> 3) & 1) * 8)
        fx.ptr_store(qv_rope, epi_lds_ptr + (h_qr * D_ROPE + (c_qr ^ swz_qr)))
        for r_step in range_constexpr(8):
            h_row = r_step * 8 + wave
            swz_h = ((h_row & 3) * 16) ^ ((((h_row >> 2) ^ (h_row >> 3)) & 1) * 64) ^ (((h_row >> 4) & 1) * 8)
            swz_col = (lane * 8) ^ swz_h
            fx.ptr_store(qvs[r_step], q_lds_ptr + (h_row * D_V + swz_col))
            fx.ptr_store(dovs[r_step], do_lds_ptr + (h_row * D_V + swz_col))

        gpu.barrier()

        tr_atom = fx.make_copy_atom(rocdl.cdna4.LDSReadTrans16_64b(), fx.BFloat16)
        tr_layout = fx.make_layout(4, 1)
        tr_c_lane = (lane_row % 4) * 4

        r0_base = lane_grp * 8 + (lane_row // 4)
        r1_base = r0_base + 4
        swz0 = ((r0_base & 3) * 16) ^ (((r0_base >> 3) & 1) * 64) ^ (((r0_base >> 4) & 1) * 8)
        swz1 = swz0 ^ 64
        swz_r0 = ((r0_base & 3) * 16) ^ (((r0_base >> 3) & 1) * 8)

        kb_r = wave // 2
        dh_r = wave % 2

        # Q_rope stays in 16 VGPRs for the whole kernel
        q_rope_reg = [[None, None], [None, None]]
        for h_step in range_constexpr(2):
            h_off_r = h_step * 32 * D_ROPE
            for d_blk in range_constexpr(2):
                col_raw_r = dh_r * 32 + d_blk * 16 + tr_c_lane
                qr_s0 = fx.make_view(
                    epi_lds_ptr + (r0_base * D_ROPE + (col_raw_r ^ swz_r0) + h_off_r), tr_layout
                )
                qr_d0 = fx.make_rmem_tensor(tr_layout, fx.BFloat16)
                fx.copy(tr_atom, qr_s0, qr_d0)
                qr_s1 = fx.make_view(
                    epi_lds_ptr + (r1_base * D_ROPE + (col_raw_r ^ swz_r0) + h_off_r), tr_layout
                )
                qr_d1 = fx.make_rmem_tensor(tr_layout, fx.BFloat16)
                fx.copy(tr_atom, qr_s1, qr_d1)
                q_rope_reg[h_step][d_blk] = Vec(qr_d0.load()).shuffle(Vec(qr_d1.load()), list(range(8)))

        gpu.barrier()

        wave_epi = epi_lds_ptr + wave * (16 * 64)
        epi_r_in_8 = lane // 8
        epi_c_in_64 = (lane % 8) * 8
        epi_r_in_16 = lane // 4
        epi_c_in_32 = (lane % 4) * 8
        epi_swz_w = lane_grp * 16

        zero_v4f = fx.full(4, 0.0, fx.Float32)
        zero_v8bf = fx.full(8, 0.0, fx.BFloat16)

        # Load (kt, kh, hgrp, kgrp, h_in16, k_in8) linearly, store as [64 h, 64 k] in dsp_lds, read back through tr_atom
        kh_ld = tid // 256
        hgrp_ld = (tid // 64) % 4
        kgrp_ld = (tid // 16) % 4
        h_ld = hgrp_ld * 16 + (tid % 16)
        k_ld = kh_ld * 32 + kgrp_ld * 8
        swz_dsp_w = ((h_ld & 3) * 16) ^ (((h_ld >> 2) & 1) * 8)
        dsp_w_off = h_ld * 64 + (k_ld ^ swz_dsp_w)
        swz_dsp_tr0 = (r0_base & 3) * 16
        swz_dsp_tr1 = swz_dsp_tr0 ^ 8
        tid8 = fx.Int64(tid * 8)
        k_len_m1 = K_len - 1

        # ---- Main loop: B_K = 64 with 2-stage linear dS/P prefetch + 2-stage pipelined Q/dO tr_atom + full 16 KB epi_lds ----
        p_chk_val = fx.Int32(-1)
        if lane < K_len:
            p_chk_val = fx.ptr_load(topk_tok + fx.Int64(lane))
        vm0 = fx.Int64(rocdl.ballot(T.i64, fx.Boolean(p_chk_val >= 0).ir_value()))
        dsv0 = zero_v8bf
        pv0 = zero_v8bf
        if vm0 != fx.Int64(0):
            dsv0 = fx.generic_load(ds_tok + tid8, dtype=fx.BFloat16, count=8, nontemporal=True)
            pv0 = fx.generic_load(p_tok + tid8, dtype=fx.BFloat16, count=8, nontemporal=True)

        for kt64, st in range(0, num_k64, 1, init=[vm0, dsv0, pv0]):
            vmask = fx.Int64(st[0])
            cur_dsv = st[1]
            cur_pv = st[2]
            k_base = fx.Int32(kt64) * 64
            next_kt = fx.Int32(kt64) + 1
            next_base = next_kt * 64

            nvm = fx.Int64(0)
            ndsv = zero_v8bf
            npv = zero_v8bf

            if vmask != fx.Int64(0):
                full_t = k_base + 64 <= K_len
                fx.ptr_store(cur_dsv, dsp_lds_ptr + dsp_w_off)
                fx.ptr_store(cur_pv, dsp_lds_ptr + (4096 + dsp_w_off))
                # Prefetch the next tile's topk (clamped, branchless) before the barrier
                nk_slot_raw = next_base + lane
                nk_inb = nk_slot_raw < K_len
                nk_slot_c = nk_inb.select(nk_slot_raw, k_len_m1)
                nk_raw = fx.ptr_load(topk_tok + fx.Int64(nk_slot_c))
                gpu.barrier()

                dkv_acc = [[zero_v4f for _ in range_constexpr(4)] for _ in range_constexpr(4)]
                dkv_rope_acc = [zero_v4f, zero_v4f]

                # h_step = 0: ds0[0..3], p0[0..3] and ds0_rope from the [64 h, 64 k] dsp_lds through tr_atom
                ds0 = [None] * 4
                p0 = [None] * 4
                for kb in range_constexpr(4):
                    col_k = kb * 16 + tr_c_lane
                    s0_d = fx.make_view(dsp_lds_ptr + (r0_base * 64 + (col_k ^ swz_dsp_tr0)), tr_layout)
                    d0_d = fx.make_rmem_tensor(tr_layout, fx.BFloat16)
                    fx.copy(tr_atom, s0_d, d0_d)
                    s1_d = fx.make_view(dsp_lds_ptr + (r1_base * 64 + (col_k ^ swz_dsp_tr1)), tr_layout)
                    d1_d = fx.make_rmem_tensor(tr_layout, fx.BFloat16)
                    fx.copy(tr_atom, s1_d, d1_d)
                    ds0[kb] = Vec(d0_d.load()).shuffle(Vec(d1_d.load()), list(range(8)))

                    s0_p = fx.make_view(
                        dsp_lds_ptr + (4096 + r0_base * 64 + (col_k ^ swz_dsp_tr0)), tr_layout
                    )
                    d0_p = fx.make_rmem_tensor(tr_layout, fx.BFloat16)
                    fx.copy(tr_atom, s0_p, d0_p)
                    s1_p = fx.make_view(
                        dsp_lds_ptr + (4096 + r1_base * 64 + (col_k ^ swz_dsp_tr1)), tr_layout
                    )
                    d1_p = fx.make_rmem_tensor(tr_layout, fx.BFloat16)
                    fx.copy(tr_atom, s1_p, d1_p)
                    p0[kb] = Vec(d0_p.load()).shuffle(Vec(d1_p.load()), list(range(8)))
                col_kr = kb_r * 16 + tr_c_lane
                s0_dr = fx.make_view(dsp_lds_ptr + (r0_base * 64 + (col_kr ^ swz_dsp_tr0)), tr_layout)
                d0_dr = fx.make_rmem_tensor(tr_layout, fx.BFloat16)
                fx.copy(tr_atom, s0_dr, d0_dr)
                s1_dr = fx.make_view(dsp_lds_ptr + (r1_base * 64 + (col_kr ^ swz_dsp_tr1)), tr_layout)
                d1_dr = fx.make_rmem_tensor(tr_layout, fx.BFloat16)
                fx.copy(tr_atom, s1_dr, d1_dr)
                ds0_rope = Vec(d0_dr.load()).shuffle(Vec(d1_dr.load()), list(range(8)))

                # Pipeline stage 0: issue q_frag for d_blk=0
                col0 = wave * 64 + tr_c_lane
                q_s0 = fx.make_view(q_lds_ptr + (r0_base * D_V + (col0 ^ swz0)), tr_layout)
                q_d0 = fx.make_rmem_tensor(tr_layout, fx.BFloat16)
                fx.copy(tr_atom, q_s0, q_d0)
                q_s1 = fx.make_view(q_lds_ptr + (r1_base * D_V + (col0 ^ swz1)), tr_layout)
                q_d1 = fx.make_rmem_tensor(tr_layout, fx.BFloat16)
                fx.copy(tr_atom, q_s1, q_d1)
                q_cur = Vec(q_d0.load()).shuffle(Vec(q_d1.load()), list(range(8)))

                for d_blk in range_constexpr(4):
                    col_raw = wave * 64 + d_blk * 16 + tr_c_lane
                    do_s0 = fx.make_view(do_lds_ptr + (r0_base * D_V + (col_raw ^ swz0)), tr_layout)
                    do_d0 = fx.make_rmem_tensor(tr_layout, fx.BFloat16)
                    fx.copy(tr_atom, do_s0, do_d0)
                    do_s1 = fx.make_view(do_lds_ptr + (r1_base * D_V + (col_raw ^ swz1)), tr_layout)
                    do_d1 = fx.make_rmem_tensor(tr_layout, fx.BFloat16)
                    fx.copy(tr_atom, do_s1, do_d1)
                    do_cur = Vec(do_d0.load()).shuffle(Vec(do_d1.load()), list(range(8)))
                    for kb in range_constexpr(4):
                        dkv_acc[kb][d_blk] = fx.Vector(
                            rocdl.mfma_f32_16x16x32_bf16(
                                T.vec(4, T.f32), [ds0[kb], q_cur, dkv_acc[kb][d_blk]]
                            )
                        )
                    if const_expr(d_blk < 3):
                        col_n = wave * 64 + (d_blk + 1) * 16 + tr_c_lane
                        qn_s0 = fx.make_view(q_lds_ptr + (r0_base * D_V + (col_n ^ swz0)), tr_layout)
                        qn_d0 = fx.make_rmem_tensor(tr_layout, fx.BFloat16)
                        fx.copy(tr_atom, qn_s0, qn_d0)
                        qn_s1 = fx.make_view(q_lds_ptr + (r1_base * D_V + (col_n ^ swz1)), tr_layout)
                        qn_d1 = fx.make_rmem_tensor(tr_layout, fx.BFloat16)
                        fx.copy(tr_atom, qn_s1, qn_d1)
                        q_nxt = Vec(qn_d0.load()).shuffle(Vec(qn_d1.load()), list(range(8)))
                    for kb in range_constexpr(4):
                        dkv_acc[kb][d_blk] = fx.Vector(
                            rocdl.mfma_f32_16x16x32_bf16(
                                T.vec(4, T.f32), [p0[kb], do_cur, dkv_acc[kb][d_blk]]
                            )
                        )
                    if const_expr(d_blk < 3):
                        q_cur = q_nxt
                for d_blk in range_constexpr(2):
                    dkv_rope_acc[d_blk] = fx.Vector(
                        rocdl.mfma_f32_16x16x32_bf16(
                            T.vec(4, T.f32), [ds0_rope, q_rope_reg[0][d_blk], dkv_rope_acc[d_blk]]
                        )
                    )
                rocdl.sched_barrier(0)

                # Prefetch the next tile's dS and P rows (two contiguous non-temporal loads)
                if next_kt < num_k64:
                    nk_val = nk_inb.select(nk_raw, fx.Int32(-1))
                    nvm = fx.Int64(rocdl.ballot(T.i64, fx.Boolean(nk_val >= 0).ir_value()))
                    if nvm != fx.Int64(0):
                        noff = fx.Int64(next_kt) * 4096 + tid8
                        ndsv = fx.generic_load(ds_tok + noff, dtype=fx.BFloat16, count=8, nontemporal=True)
                        npv = fx.generic_load(p_tok + noff, dtype=fx.BFloat16, count=8, nontemporal=True)

                # h_step = 1: load ds1[0..3], p1[0..3], ds1_rope via tr_atom (+32*64 = +2048 offset)
                h_off = 32 * D_V
                h_off_dsp = 32 * 64
                ds1 = [None] * 4
                p1 = [None] * 4
                for kb in range_constexpr(4):
                    col_k = kb * 16 + tr_c_lane
                    s0_d = fx.make_view(
                        dsp_lds_ptr + (h_off_dsp + r0_base * 64 + (col_k ^ swz_dsp_tr0)), tr_layout
                    )
                    d0_d = fx.make_rmem_tensor(tr_layout, fx.BFloat16)
                    fx.copy(tr_atom, s0_d, d0_d)
                    s1_d = fx.make_view(
                        dsp_lds_ptr + (h_off_dsp + r1_base * 64 + (col_k ^ swz_dsp_tr1)), tr_layout
                    )
                    d1_d = fx.make_rmem_tensor(tr_layout, fx.BFloat16)
                    fx.copy(tr_atom, s1_d, d1_d)
                    ds1[kb] = Vec(d0_d.load()).shuffle(Vec(d1_d.load()), list(range(8)))

                    s0_p = fx.make_view(
                        dsp_lds_ptr + (4096 + h_off_dsp + r0_base * 64 + (col_k ^ swz_dsp_tr0)), tr_layout
                    )
                    d0_p = fx.make_rmem_tensor(tr_layout, fx.BFloat16)
                    fx.copy(tr_atom, s0_p, d0_p)
                    s1_p = fx.make_view(
                        dsp_lds_ptr + (4096 + h_off_dsp + r1_base * 64 + (col_k ^ swz_dsp_tr1)), tr_layout
                    )
                    d1_p = fx.make_rmem_tensor(tr_layout, fx.BFloat16)
                    fx.copy(tr_atom, s1_p, d1_p)
                    p1[kb] = Vec(d0_p.load()).shuffle(Vec(d1_p.load()), list(range(8)))
                s0_dr = fx.make_view(
                    dsp_lds_ptr + (h_off_dsp + r0_base * 64 + (col_kr ^ swz_dsp_tr0)), tr_layout
                )
                d0_dr = fx.make_rmem_tensor(tr_layout, fx.BFloat16)
                fx.copy(tr_atom, s0_dr, d0_dr)
                s1_dr = fx.make_view(
                    dsp_lds_ptr + (h_off_dsp + r1_base * 64 + (col_kr ^ swz_dsp_tr1)), tr_layout
                )
                d1_dr = fx.make_rmem_tensor(tr_layout, fx.BFloat16)
                fx.copy(tr_atom, s1_dr, d1_dr)
                ds1_rope = Vec(d0_dr.load()).shuffle(Vec(d1_dr.load()), list(range(8)))

                q_s0 = fx.make_view(q_lds_ptr + (r0_base * D_V + (col0 ^ swz0) + h_off), tr_layout)
                q_d0 = fx.make_rmem_tensor(tr_layout, fx.BFloat16)
                fx.copy(tr_atom, q_s0, q_d0)
                q_s1 = fx.make_view(q_lds_ptr + (r1_base * D_V + (col0 ^ swz1) + h_off), tr_layout)
                q_d1 = fx.make_rmem_tensor(tr_layout, fx.BFloat16)
                fx.copy(tr_atom, q_s1, q_d1)
                q_cur = Vec(q_d0.load()).shuffle(Vec(q_d1.load()), list(range(8)))

                for d_blk in range_constexpr(4):
                    col_raw = wave * 64 + d_blk * 16 + tr_c_lane
                    do_s0 = fx.make_view(do_lds_ptr + (r0_base * D_V + (col_raw ^ swz0) + h_off), tr_layout)
                    do_d0 = fx.make_rmem_tensor(tr_layout, fx.BFloat16)
                    fx.copy(tr_atom, do_s0, do_d0)
                    do_s1 = fx.make_view(do_lds_ptr + (r1_base * D_V + (col_raw ^ swz1) + h_off), tr_layout)
                    do_d1 = fx.make_rmem_tensor(tr_layout, fx.BFloat16)
                    fx.copy(tr_atom, do_s1, do_d1)
                    do_cur = Vec(do_d0.load()).shuffle(Vec(do_d1.load()), list(range(8)))
                    for kb in range_constexpr(4):
                        dkv_acc[kb][d_blk] = fx.Vector(
                            rocdl.mfma_f32_16x16x32_bf16(
                                T.vec(4, T.f32), [ds1[kb], q_cur, dkv_acc[kb][d_blk]]
                            )
                        )
                    if const_expr(d_blk < 3):
                        col_n = wave * 64 + (d_blk + 1) * 16 + tr_c_lane
                        qn_s0 = fx.make_view(q_lds_ptr + (r0_base * D_V + (col_n ^ swz0) + h_off), tr_layout)
                        qn_d0 = fx.make_rmem_tensor(tr_layout, fx.BFloat16)
                        fx.copy(tr_atom, qn_s0, qn_d0)
                        qn_s1 = fx.make_view(q_lds_ptr + (r1_base * D_V + (col_n ^ swz1) + h_off), tr_layout)
                        qn_d1 = fx.make_rmem_tensor(tr_layout, fx.BFloat16)
                        fx.copy(tr_atom, qn_s1, qn_d1)
                        q_nxt = Vec(qn_d0.load()).shuffle(Vec(qn_d1.load()), list(range(8)))
                    for kb in range_constexpr(4):
                        dkv_acc[kb][d_blk] = fx.Vector(
                            rocdl.mfma_f32_16x16x32_bf16(
                                T.vec(4, T.f32), [p1[kb], do_cur, dkv_acc[kb][d_blk]]
                            )
                        )
                    if const_expr(d_blk < 3):
                        q_cur = q_nxt
                for d_blk in range_constexpr(2):
                    dkv_rope_acc[d_blk] = fx.Vector(
                        rocdl.mfma_f32_16x16x32_bf16(
                            T.vec(4, T.f32), [ds1_rope, q_rope_reg[1][d_blk], dkv_rope_acc[d_blk]]
                        )
                    )
                rocdl.sched_barrier(0)

                # Epilogue: convert to bf16, then store interm_nope and interm_rope
                if full_t:
                    for kb in range_constexpr(4):
                        for d_blk in range_constexpr(4):
                            v = dkv_acc[kb][d_blk]
                            d_col_swz = (d_blk * 16 + lane_row) ^ epi_swz_w
                            v01 = Vec.from_elements([v[0].to(fx.BFloat16), v[1].to(fx.BFloat16)], fx.BFloat16)
                            v23 = Vec.from_elements([v[2].to(fx.BFloat16), v[3].to(fx.BFloat16)], fx.BFloat16)
                            fx.ptr_store(v01[0], wave_epi + ((lane_grp * 4 + 0) * 64 + d_col_swz))
                            fx.ptr_store(v01[1], wave_epi + ((lane_grp * 4 + 1) * 64 + d_col_swz))
                            fx.ptr_store(v23[0], wave_epi + ((lane_grp * 4 + 2) * 64 + d_col_swz))
                            fx.ptr_store(v23[1], wave_epi + ((lane_grp * 4 + 3) * 64 + d_col_swz))
                        rocdl.sched_barrier(0)
                        v8s = [None, None]
                        for rh in range_constexpr(2):
                            k_local = rh * 8 + epi_r_in_8
                            epi_c_swz = epi_c_in_64 ^ (((k_local >> 2) & 3) * 16)
                            v8s[rh] = fx.ptr_load(wave_epi + (k_local * 64 + epi_c_swz), result_type=v8bf_ty)
                        rocdl.sched_barrier(0)
                        for rh in range_constexpr(2):
                            k_slot = k_base + kb * 16 + rh * 8 + epi_r_in_8
                            fx.generic_store(
                                inope_tok + fx.Int64(k_slot * D_V + wave * 64 + epi_c_in_64),
                                v8s[rh],
                                nontemporal=True,
                            )
                    epi_swz_r = (lane_grp & 1) * 16
                    for d_blk in range_constexpr(2):
                        v = dkv_rope_acc[d_blk]
                        d_col_swz = (d_blk * 16 + lane_row) ^ epi_swz_r
                        v01 = Vec.from_elements([v[0].to(fx.BFloat16), v[1].to(fx.BFloat16)], fx.BFloat16)
                        v23 = Vec.from_elements([v[2].to(fx.BFloat16), v[3].to(fx.BFloat16)], fx.BFloat16)
                        fx.ptr_store(v01[0], wave_epi + ((lane_grp * 4 + 0) * 32 + d_col_swz))
                        fx.ptr_store(v01[1], wave_epi + ((lane_grp * 4 + 1) * 32 + d_col_swz))
                        fx.ptr_store(v23[0], wave_epi + ((lane_grp * 4 + 2) * 32 + d_col_swz))
                        fx.ptr_store(v23[1], wave_epi + ((lane_grp * 4 + 3) * 32 + d_col_swz))
                    c_swz_r = epi_c_in_32 ^ (((epi_r_in_16 >> 2) & 1) * 16)
                    v8_r = fx.ptr_load(wave_epi + (epi_r_in_16 * 32 + c_swz_r), result_type=v8bf_ty)
                    k_slot_r = k_base + kb_r * 16 + epi_r_in_16
                    fx.generic_store(
                        irope_tok + fx.Int64(k_slot_r * D_ROPE + dh_r * 32 + epi_c_in_32),
                        v8_r,
                        nontemporal=False,
                    )
                else:
                    for kb in range_constexpr(4):
                        for d_blk in range_constexpr(4):
                            v = dkv_acc[kb][d_blk]
                            d_col_swz = (d_blk * 16 + lane_row) ^ epi_swz_w
                            for e in range_constexpr(4):
                                k_local = lane_grp * 4 + e
                                fx.ptr_store(v[e].to(fx.BFloat16), wave_epi + (k_local * 64 + d_col_swz))
                        for rh in range_constexpr(2):
                            k_local = rh * 8 + epi_r_in_8
                            epi_c_swz = epi_c_in_64 ^ (((k_local >> 2) & 3) * 16)
                            v8 = fx.ptr_load(wave_epi + (k_local * 64 + epi_c_swz), result_type=v8bf_ty)
                            k_slot = k_base + kb * 16 + k_local
                            if k_slot < K_len:
                                fx.generic_store(
                                    inope_tok + fx.Int64(k_slot * D_V + wave * 64 + epi_c_in_64),
                                    v8,
                                    nontemporal=True,
                                )
                    epi_swz_r = (lane_grp & 1) * 16
                    for d_blk in range_constexpr(2):
                        v = dkv_rope_acc[d_blk]
                        d_col_swz = (d_blk * 16 + lane_row) ^ epi_swz_r
                        for e in range_constexpr(4):
                            k_local = lane_grp * 4 + e
                            fx.ptr_store(v[e].to(fx.BFloat16), wave_epi + (k_local * 32 + d_col_swz))
                    c_swz_r = epi_c_in_32 ^ (((epi_r_in_16 >> 2) & 1) * 16)
                    v8_r = fx.ptr_load(wave_epi + (epi_r_in_16 * 32 + c_swz_r), result_type=v8bf_ty)
                    k_slot_r = k_base + kb_r * 16 + epi_r_in_16
                    if k_slot_r < K_len:
                        fx.generic_store(
                            irope_tok + fx.Int64(k_slot_r * D_ROPE + dh_r * 32 + epi_c_in_32),
                            v8_r,
                            nontemporal=False,
                        )

                gpu.barrier()
            else:
                if next_kt < num_k64:
                    nk_val = fx.Int32(-1)
                    if next_base + lane < K_len:
                        nk_val = fx.ptr_load(topk_tok + fx.Int64(next_base + lane))
                    nvm = fx.Int64(rocdl.ballot(T.i64, fx.Boolean(nk_val >= 0).ir_value()))
                    if nvm != fx.Int64(0):
                        noff = fx.Int64(next_kt) * 4096 + tid8
                        ndsv = fx.generic_load(ds_tok + noff, dtype=fx.BFloat16, count=8, nontemporal=True)
                        npv = fx.generic_load(p_tok + noff, dtype=fx.BFloat16, count=8, nontemporal=True)

            _dkv_end = yield [nvm, ndsv, npv]

    @flyc.kernel(known_block_size=[256, 1, 1])
    def _prep_i16_key_kernel(
        TopK: fx.Tensor,
        Key16: fx.Tensor,
        N_total: fx.Int32,
        bias: fx.Int32,
        clamp_zero: fx.Int32,
    ):
        v4i32_ty = Vec.make_type(4, fx.Int32)
        idx = (fx.Int32(gpu.block_idx.x) * 256 + fx.Int32(gpu.thread_idx.x)) * 4
        if idx + 4 <= N_total:
            v = fx.ptr_load(fx.get_iter(TopK) + fx.Int64(idx), result_type=v4i32_ty)
            elems = []
            for i in range_constexpr(4):
                x = v[i]
                if clamp_zero != 0:
                    x = (x < 0).select(fx.Int32(0), x)
                elems.append((x - bias).to(fx.Int16))
            fx.ptr_store(Vec.from_elements(elems, fx.Int16), fx.get_iter(Key16) + fx.Int64(idx))
        else:
            for i in range_constexpr(4):
                j = idx + i
                if j < N_total:
                    x = fx.ptr_load(fx.get_iter(TopK) + fx.Int64(j))
                    if clamp_zero != 0:
                        x = (x < 0).select(fx.Int32(0), x)
                    fx.ptr_store((x - bias).to(fx.Int16), fx.get_iter(Key16) + fx.Int64(j))

    def _make_gather_kernel(use_i16_sv: bool, clamp_zero: bool, rev_bid: bool = True):
        @flyc.kernel(known_block_size=[64, 1, 1])
        def _dkv_segmented_gather_kernel(
            Interm_nope: fx.Tensor,
            Interm_rope: fx.Tensor,
            SortedKV: fx.Tensor,
            InvData: fx.Tensor,
            TopK_flat: fx.Tensor,
            dKV_f32: fx.Tensor,
            N_total: fx.Int32,
            g_tile: fx.Int32,
            n_blocks: fx.Int32,
            is_first_chunk: fx.Int32,
            kv_bias: fx.Int32,
        ):
            """Sum the interm rows of each kv row, in the order of the sorted indices, into the fp32 dKV."""
            v4f_ty = Vec.make_type(4, fx.Float32)

            bid = (
                (n_blocks - 1 - fx.Int32(gpu.block_idx.x))
                if const_expr(rev_bid)
                else fx.Int32(gpu.block_idx.x)
            )
            lane = fx.Int32(gpu.thread_idx.x)

            start = bid * g_tile
            end = start + g_tile
            if end > N_total:
                end = N_total

            if start < end:
                sv_base = fx.get_iter(SortedKV)
                id_base = fx.get_iter(InvData)
                tk_base = fx.get_iter(TopK_flat)
                inope_base = fx.get_iter(Interm_nope)
                irope_base = fx.get_iter(Interm_rope)
                dkv_base = fx.get_iter(dKV_f32)

                def load_kv(idx_i32):
                    v = fx.ptr_load(sv_base + fx.Int64(idx_i32))
                    if const_expr(use_i16_sv):
                        return v.to(fx.Int32) + kv_bias
                    else:
                        return v

                last_kv = load_kv(end - 1)
                if last_kv >= 0:
                    prev_kv = fx.Int32(-1)
                    if start > 0:
                        prev_kv = load_kv(start - 1)
                    next_kv = fx.Int32(-1)
                    if end < N_total:
                        next_kv = load_kv(end)

                    zero_f = fx.Float32(0.0)
                    d_off = fx.Int64(lane * 8)
                    dkv_off_r = fx.Int64(D_V + lane * 8)

                    pos = start
                    cur_kv = fx.Int32(-1)
                    a0, a1, a2, a3 = zero_f, zero_f, zero_f, zero_f
                    a4, a5, a6, a7 = zero_f, zero_f, zero_f, zero_f
                    r0, r1, r2, r3 = zero_f, zero_f, zero_f, zero_f
                    r4, r5, r6, r7 = zero_f, zero_f, zero_f, zero_f

                    while pos < end:
                        kv0 = load_kv(pos)
                        if kv0 < 0:
                            pos = pos + 1
                        else:
                            if kv0 != cur_kv:
                                if cur_kv >= 0:
                                    row_base = dkv_base + fx.Int64(cur_kv) * D_QK
                                    row_ptr = row_base + d_off
                                    is_boundary = (cur_kv == prev_kv) | (cur_kv == next_kv)
                                    if is_boundary:
                                        fx.llvm.atomic_add(row_ptr + 0, a0, syncscope="agent")
                                        fx.llvm.atomic_add(row_ptr + 1, a1, syncscope="agent")
                                        fx.llvm.atomic_add(row_ptr + 2, a2, syncscope="agent")
                                        fx.llvm.atomic_add(row_ptr + 3, a3, syncscope="agent")
                                        fx.llvm.atomic_add(row_ptr + 4, a4, syncscope="agent")
                                        fx.llvm.atomic_add(row_ptr + 5, a5, syncscope="agent")
                                        fx.llvm.atomic_add(row_ptr + 6, a6, syncscope="agent")
                                        fx.llvm.atomic_add(row_ptr + 7, a7, syncscope="agent")
                                        if lane < 8:
                                            rptr = row_base + dkv_off_r
                                            fx.llvm.atomic_add(rptr + 0, r0, syncscope="agent")
                                            fx.llvm.atomic_add(rptr + 1, r1, syncscope="agent")
                                            fx.llvm.atomic_add(rptr + 2, r2, syncscope="agent")
                                            fx.llvm.atomic_add(rptr + 3, r3, syncscope="agent")
                                            fx.llvm.atomic_add(rptr + 4, r4, syncscope="agent")
                                            fx.llvm.atomic_add(rptr + 5, r5, syncscope="agent")
                                            fx.llvm.atomic_add(rptr + 6, r6, syncscope="agent")
                                            fx.llvm.atomic_add(rptr + 7, r7, syncscope="agent")
                                    else:
                                        if is_first_chunk != 0:
                                            fx.ptr_store(
                                                Vec.from_elements([a0, a1, a2, a3], fx.Float32), row_ptr
                                            )
                                            fx.ptr_store(
                                                Vec.from_elements([a4, a5, a6, a7], fx.Float32), row_ptr + 4
                                            )
                                            if lane < 8:
                                                rptr = row_base + dkv_off_r
                                                fx.ptr_store(
                                                    Vec.from_elements([r0, r1, r2, r3], fx.Float32), rptr
                                                )
                                                fx.ptr_store(
                                                    Vec.from_elements([r4, r5, r6, r7], fx.Float32), rptr + 4
                                                )
                                        else:
                                            old0 = fx.ptr_load(row_ptr, result_type=v4f_ty)
                                            old1 = fx.ptr_load(row_ptr + 4, result_type=v4f_ty)
                                            fx.ptr_store(
                                                Vec.from_elements(
                                                    [old0[0] + a0, old0[1] + a1, old0[2] + a2, old0[3] + a3],
                                                    fx.Float32,
                                                ),
                                                row_ptr,
                                            )
                                            fx.ptr_store(
                                                Vec.from_elements(
                                                    [old1[0] + a4, old1[1] + a5, old1[2] + a6, old1[3] + a7],
                                                    fx.Float32,
                                                ),
                                                row_ptr + 4,
                                            )
                                            if lane < 8:
                                                rptr = row_base + dkv_off_r
                                                rold0 = fx.ptr_load(rptr, result_type=v4f_ty)
                                                rold1 = fx.ptr_load(rptr + 4, result_type=v4f_ty)
                                                fx.ptr_store(
                                                    Vec.from_elements(
                                                        [
                                                            rold0[0] + r0,
                                                            rold0[1] + r1,
                                                            rold0[2] + r2,
                                                            rold0[3] + r3,
                                                        ],
                                                        fx.Float32,
                                                    ),
                                                    rptr,
                                                )
                                                fx.ptr_store(
                                                    Vec.from_elements(
                                                        [
                                                            rold1[0] + r4,
                                                            rold1[1] + r5,
                                                            rold1[2] + r6,
                                                            rold1[3] + r7,
                                                        ],
                                                        fx.Float32,
                                                    ),
                                                    rptr + 4,
                                                )
                                cur_kv = kv0
                                a0, a1, a2, a3 = zero_f, zero_f, zero_f, zero_f
                                a4, a5, a6, a7 = zero_f, zero_f, zero_f, zero_f
                                r0, r1, r2, r3 = zero_f, zero_f, zero_f, zero_f
                                r4, r5, r6, r7 = zero_f, zero_f, zero_f, zero_f

                            do_cz = fx.Int32(0)
                            if const_expr(clamp_zero):
                                if cur_kv == 0:
                                    do_cz = fx.Int32(1)
                            if do_cz != 0:
                                can64_skip = fx.Int32(0)
                                if pos + 64 <= end:
                                    if load_kv(pos + 63) == 0:
                                        s_p = fx.ptr_load(id_base + fx.Int64(pos + lane))
                                        is_v = fx.ptr_load(tk_base + fx.Int64(s_p)) >= 0
                                        vm = fx.Int64(rocdl.ballot(T.i64, fx.Boolean(is_v).ir_value()))
                                        if vm == fx.Int64(0):
                                            can64_skip = fx.Int32(1)
                                if can64_skip != 0:
                                    pos = pos + 64
                                else:
                                    s0 = fx.ptr_load(id_base + fx.Int64(pos))
                                    if fx.ptr_load(tk_base + fx.Int64(s0)) >= 0:
                                        v0 = fx.generic_load(
                                            inope_base + fx.Int64(s0) * D_V + d_off,
                                            dtype=fx.BFloat16,
                                            count=8,
                                            nontemporal=True,
                                        )
                                        a0 = a0 + v0[0].to(fx.Float32)
                                        a1 = a1 + v0[1].to(fx.Float32)
                                        a2 = a2 + v0[2].to(fx.Float32)
                                        a3 = a3 + v0[3].to(fx.Float32)
                                        a4 = a4 + v0[4].to(fx.Float32)
                                        a5 = a5 + v0[5].to(fx.Float32)
                                        a6 = a6 + v0[6].to(fx.Float32)
                                        a7 = a7 + v0[7].to(fx.Float32)
                                        if lane < 8:
                                            v0_r = fx.generic_load(
                                                irope_base + fx.Int64(s0) * D_ROPE + d_off,
                                                dtype=fx.BFloat16,
                                                count=8,
                                                nontemporal=True,
                                            )
                                            r0 = r0 + v0_r[0].to(fx.Float32)
                                            r1 = r1 + v0_r[1].to(fx.Float32)
                                            r2 = r2 + v0_r[2].to(fx.Float32)
                                            r3 = r3 + v0_r[3].to(fx.Float32)
                                            r4 = r4 + v0_r[4].to(fx.Float32)
                                            r5 = r5 + v0_r[5].to(fx.Float32)
                                            r6 = r6 + v0_r[6].to(fx.Float32)
                                            r7 = r7 + v0_r[7].to(fx.Float32)
                                    pos = pos + 1
                            else:
                                can16 = fx.Int32(0)
                                if pos + 16 <= end:
                                    if load_kv(pos + 15) == cur_kv:
                                        can16 = fx.Int32(1)
                                if can16 != 0:
                                    s_lane = fx.Int32(0)
                                    if lane < 16:
                                        s_lane = fx.ptr_load(id_base + fx.Int64(pos + lane))
                                    ss = [
                                        fx.Int32(rocdl.readlane(T.i32, s_lane, u))
                                        for u in range_constexpr(16)
                                    ]
                                    rs = [
                                        fx.generic_load(
                                            inope_base + fx.Int64(ss[u]) * D_V + d_off,
                                            dtype=fx.BFloat16,
                                            count=8,
                                            nontemporal=True,
                                        )
                                        for u in range_constexpr(16)
                                    ]
                                    rocdl.sched_barrier(0)
                                    if lane < 8:
                                        rs_r = [
                                            fx.generic_load(
                                                irope_base + fx.Int64(ss[u]) * D_ROPE + d_off,
                                                dtype=fx.BFloat16,
                                                count=8,
                                                nontemporal=True,
                                            )
                                            for u in range_constexpr(16)
                                        ]
                                        for u in range_constexpr(16):
                                            r0 = r0 + rs_r[u][0].to(fx.Float32)
                                            r1 = r1 + rs_r[u][1].to(fx.Float32)
                                            r2 = r2 + rs_r[u][2].to(fx.Float32)
                                            r3 = r3 + rs_r[u][3].to(fx.Float32)
                                            r4 = r4 + rs_r[u][4].to(fx.Float32)
                                            r5 = r5 + rs_r[u][5].to(fx.Float32)
                                            r6 = r6 + rs_r[u][6].to(fx.Float32)
                                            r7 = r7 + rs_r[u][7].to(fx.Float32)
                                    for u in range_constexpr(16):
                                        a0 = a0 + rs[u][0].to(fx.Float32)
                                        a1 = a1 + rs[u][1].to(fx.Float32)
                                        a2 = a2 + rs[u][2].to(fx.Float32)
                                        a3 = a3 + rs[u][3].to(fx.Float32)
                                        a4 = a4 + rs[u][4].to(fx.Float32)
                                        a5 = a5 + rs[u][5].to(fx.Float32)
                                        a6 = a6 + rs[u][6].to(fx.Float32)
                                        a7 = a7 + rs[u][7].to(fx.Float32)
                                    pos = pos + 16
                                else:
                                    can8 = fx.Int32(0)
                                    if pos + 8 <= end:
                                        if load_kv(pos + 7) == cur_kv:
                                            can8 = fx.Int32(1)
                                    if can8 != 0:
                                        s_lane = fx.Int32(0)
                                        if lane < 8:
                                            s_lane = fx.ptr_load(id_base + fx.Int64(pos + lane))
                                        ss = [
                                            fx.Int32(rocdl.readlane(T.i32, s_lane, u))
                                            for u in range_constexpr(8)
                                        ]
                                        rs = [
                                            fx.generic_load(
                                                inope_base + fx.Int64(ss[u]) * D_V + d_off,
                                                dtype=fx.BFloat16,
                                                count=8,
                                                nontemporal=True,
                                            )
                                            for u in range_constexpr(8)
                                        ]
                                        rocdl.sched_barrier(0)
                                        if lane < 8:
                                            rs_r = [
                                                fx.generic_load(
                                                    irope_base + fx.Int64(ss[u]) * D_ROPE + d_off,
                                                    dtype=fx.BFloat16,
                                                    count=8,
                                                    nontemporal=True,
                                                )
                                                for u in range_constexpr(8)
                                            ]
                                            for u in range_constexpr(8):
                                                r0 = r0 + rs_r[u][0].to(fx.Float32)
                                                r1 = r1 + rs_r[u][1].to(fx.Float32)
                                                r2 = r2 + rs_r[u][2].to(fx.Float32)
                                                r3 = r3 + rs_r[u][3].to(fx.Float32)
                                                r4 = r4 + rs_r[u][4].to(fx.Float32)
                                                r5 = r5 + rs_r[u][5].to(fx.Float32)
                                                r6 = r6 + rs_r[u][6].to(fx.Float32)
                                                r7 = r7 + rs_r[u][7].to(fx.Float32)
                                        for u in range_constexpr(8):
                                            a0 = a0 + rs[u][0].to(fx.Float32)
                                            a1 = a1 + rs[u][1].to(fx.Float32)
                                            a2 = a2 + rs[u][2].to(fx.Float32)
                                            a3 = a3 + rs[u][3].to(fx.Float32)
                                            a4 = a4 + rs[u][4].to(fx.Float32)
                                            a5 = a5 + rs[u][5].to(fx.Float32)
                                            a6 = a6 + rs[u][6].to(fx.Float32)
                                            a7 = a7 + rs[u][7].to(fx.Float32)
                                        pos = pos + 8
                                    else:
                                        can4 = fx.Int32(0)
                                        if pos + 4 <= end:
                                            if load_kv(pos + 3) == cur_kv:
                                                can4 = fx.Int32(1)
                                        if can4 != 0:
                                            s_lane = fx.Int32(0)
                                            if lane < 4:
                                                s_lane = fx.ptr_load(id_base + fx.Int64(pos + lane))
                                            ss = [
                                                fx.Int32(rocdl.readlane(T.i32, s_lane, u))
                                                for u in range_constexpr(4)
                                            ]
                                            rs = [
                                                fx.generic_load(
                                                    inope_base + fx.Int64(ss[u]) * D_V + d_off,
                                                    dtype=fx.BFloat16,
                                                    count=8,
                                                    nontemporal=True,
                                                )
                                                for u in range_constexpr(4)
                                            ]
                                            if lane < 8:
                                                rs_r = [
                                                    fx.generic_load(
                                                        irope_base + fx.Int64(ss[u]) * D_ROPE + d_off,
                                                        dtype=fx.BFloat16,
                                                        count=8,
                                                        nontemporal=True,
                                                    )
                                                    for u in range_constexpr(4)
                                                ]
                                                for u in range_constexpr(4):
                                                    r0 = r0 + rs_r[u][0].to(fx.Float32)
                                                    r1 = r1 + rs_r[u][1].to(fx.Float32)
                                                    r2 = r2 + rs_r[u][2].to(fx.Float32)
                                                    r3 = r3 + rs_r[u][3].to(fx.Float32)
                                                    r4 = r4 + rs_r[u][4].to(fx.Float32)
                                                    r5 = r5 + rs_r[u][5].to(fx.Float32)
                                                    r6 = r6 + rs_r[u][6].to(fx.Float32)
                                                    r7 = r7 + rs_r[u][7].to(fx.Float32)
                                            for u in range_constexpr(4):
                                                a0 = a0 + rs[u][0].to(fx.Float32)
                                                a1 = a1 + rs[u][1].to(fx.Float32)
                                                a2 = a2 + rs[u][2].to(fx.Float32)
                                                a3 = a3 + rs[u][3].to(fx.Float32)
                                                a4 = a4 + rs[u][4].to(fx.Float32)
                                                a5 = a5 + rs[u][5].to(fx.Float32)
                                                a6 = a6 + rs[u][6].to(fx.Float32)
                                                a7 = a7 + rs[u][7].to(fx.Float32)
                                            pos = pos + 4
                                        else:
                                            s0 = fx.ptr_load(id_base + fx.Int64(pos))
                                            v0 = fx.generic_load(
                                                inope_base + fx.Int64(s0) * D_V + d_off,
                                                dtype=fx.BFloat16,
                                                count=8,
                                                nontemporal=True,
                                            )
                                            a0 = a0 + v0[0].to(fx.Float32)
                                            a1 = a1 + v0[1].to(fx.Float32)
                                            a2 = a2 + v0[2].to(fx.Float32)
                                            a3 = a3 + v0[3].to(fx.Float32)
                                            a4 = a4 + v0[4].to(fx.Float32)
                                            a5 = a5 + v0[5].to(fx.Float32)
                                            a6 = a6 + v0[6].to(fx.Float32)
                                            a7 = a7 + v0[7].to(fx.Float32)
                                            if lane < 8:
                                                v0_r = fx.generic_load(
                                                    irope_base + fx.Int64(s0) * D_ROPE + d_off,
                                                    dtype=fx.BFloat16,
                                                    count=8,
                                                    nontemporal=True,
                                                )
                                                r0 = r0 + v0_r[0].to(fx.Float32)
                                                r1 = r1 + v0_r[1].to(fx.Float32)
                                                r2 = r2 + v0_r[2].to(fx.Float32)
                                                r3 = r3 + v0_r[3].to(fx.Float32)
                                                r4 = r4 + v0_r[4].to(fx.Float32)
                                                r5 = r5 + v0_r[5].to(fx.Float32)
                                                r6 = r6 + v0_r[6].to(fx.Float32)
                                                r7 = r7 + v0_r[7].to(fx.Float32)
                                            pos = pos + 1

                    if cur_kv >= 0:
                        row_base = dkv_base + fx.Int64(cur_kv) * D_QK
                        row_ptr = row_base + d_off
                        is_boundary = (cur_kv == prev_kv) | (cur_kv == next_kv)
                        if is_boundary:
                            fx.llvm.atomic_add(row_ptr + 0, a0, syncscope="agent")
                            fx.llvm.atomic_add(row_ptr + 1, a1, syncscope="agent")
                            fx.llvm.atomic_add(row_ptr + 2, a2, syncscope="agent")
                            fx.llvm.atomic_add(row_ptr + 3, a3, syncscope="agent")
                            fx.llvm.atomic_add(row_ptr + 4, a4, syncscope="agent")
                            fx.llvm.atomic_add(row_ptr + 5, a5, syncscope="agent")
                            fx.llvm.atomic_add(row_ptr + 6, a6, syncscope="agent")
                            fx.llvm.atomic_add(row_ptr + 7, a7, syncscope="agent")
                            if lane < 8:
                                rptr = row_base + dkv_off_r
                                fx.llvm.atomic_add(rptr + 0, r0, syncscope="agent")
                                fx.llvm.atomic_add(rptr + 1, r1, syncscope="agent")
                                fx.llvm.atomic_add(rptr + 2, r2, syncscope="agent")
                                fx.llvm.atomic_add(rptr + 3, r3, syncscope="agent")
                                fx.llvm.atomic_add(rptr + 4, r4, syncscope="agent")
                                fx.llvm.atomic_add(rptr + 5, r5, syncscope="agent")
                                fx.llvm.atomic_add(rptr + 6, r6, syncscope="agent")
                                fx.llvm.atomic_add(rptr + 7, r7, syncscope="agent")
                        else:
                            if is_first_chunk != 0:
                                fx.ptr_store(Vec.from_elements([a0, a1, a2, a3], fx.Float32), row_ptr)
                                fx.ptr_store(Vec.from_elements([a4, a5, a6, a7], fx.Float32), row_ptr + 4)
                                if lane < 8:
                                    rptr = row_base + dkv_off_r
                                    fx.ptr_store(Vec.from_elements([r0, r1, r2, r3], fx.Float32), rptr)
                                    fx.ptr_store(Vec.from_elements([r4, r5, r6, r7], fx.Float32), rptr + 4)
                            else:
                                old0 = fx.ptr_load(row_ptr, result_type=v4f_ty)
                                old1 = fx.ptr_load(row_ptr + 4, result_type=v4f_ty)
                                fx.ptr_store(
                                    Vec.from_elements(
                                        [old0[0] + a0, old0[1] + a1, old0[2] + a2, old0[3] + a3], fx.Float32
                                    ),
                                    row_ptr,
                                )
                                fx.ptr_store(
                                    Vec.from_elements(
                                        [old1[0] + a4, old1[1] + a5, old1[2] + a6, old1[3] + a7], fx.Float32
                                    ),
                                    row_ptr + 4,
                                )
                                if lane < 8:
                                    rptr = row_base + dkv_off_r
                                    rold0 = fx.ptr_load(rptr, result_type=v4f_ty)
                                    rold1 = fx.ptr_load(rptr + 4, result_type=v4f_ty)
                                    fx.ptr_store(
                                        Vec.from_elements(
                                            [rold0[0] + r0, rold0[1] + r1, rold0[2] + r2, rold0[3] + r3],
                                            fx.Float32,
                                        ),
                                        rptr,
                                    )
                                    fx.ptr_store(
                                        Vec.from_elements(
                                            [rold1[0] + r4, rold1[1] + r5, rold1[2] + r6, rold1[3] + r7],
                                            fx.Float32,
                                        ),
                                        rptr + 4,
                                    )

        @flyc.jit
        def _launch_g(
            Interm_nope: fx.Tensor,
            Interm_rope: fx.Tensor,
            SortedKV: fx.Tensor,
            InvData: fx.Tensor,
            TopK_flat: fx.Tensor,
            dKV_f32: fx.Tensor,
            N_total: fx.Int32,
            g_tile: fx.Int32,
            is_first_chunk: fx.Int32,
            kv_bias: fx.Int32,
            stream: fx.Stream = fx.Stream(None),  # noqa: B008
        ):
            n_blocks = (N_total + g_tile - 1) // g_tile
            _dkv_segmented_gather_kernel(
                Interm_nope,
                Interm_rope,
                SortedKV,
                InvData,
                TopK_flat,
                dKV_f32,
                N_total,
                g_tile,
                n_blocks,
                is_first_chunk,
                kv_bias,
            ).launch(grid=(n_blocks, 1, 1), block=(64, 1, 1), stream=stream)

        return _launch_g

    launch_gather_i16 = _make_gather_kernel(use_i16_sv=True, clamp_zero=False, rev_bid=True)
    launch_gather_i16_cz = _make_gather_kernel(use_i16_sv=True, clamp_zero=True, rev_bid=False)
    launch_gather_i32 = _make_gather_kernel(use_i16_sv=False, clamp_zero=False, rev_bid=True)

    @flyc.kernel(known_block_size=[256, 1, 1])
    def _dkv_cast_zero_rope_kernel(
        dKV_f32: fx.Tensor,
        dKV_out: fx.Tensor,
    ):
        v2f_ty = Vec.make_type(2, fx.Float32)
        row = fx.Int64(gpu.block_idx.x)
        tid = fx.Int32(gpu.thread_idx.x)
        src_base = fx.get_iter(dKV_f32) + row * D_QK
        dst_base = fx.get_iter(dKV_out) + row * D_QK
        vf = fx.ptr_load(src_base + fx.Int64(tid * 2), result_type=v2f_ty)
        vbf = Vec.from_elements([vf[0].to(fx.BFloat16), vf[1].to(fx.BFloat16)], fx.BFloat16)
        fx.ptr_store(vbf, dst_base + fx.Int64(tid * 2))
        if tid < (D_ROPE // 2):
            vfr = fx.ptr_load(src_base + fx.Int64(D_V + tid * 2), result_type=v2f_ty)
            vbfr = Vec.from_elements([vfr[0].to(fx.BFloat16), vfr[1].to(fx.BFloat16)], fx.BFloat16)
            fx.ptr_store(vbfr, dst_base + fx.Int64(D_V + tid * 2))

    @flyc.jit
    def launch_dkv(
        Q: fx.Tensor,
        dO: fx.Tensor,
        TopK: fx.Tensor,
        dS_in: fx.Tensor,
        P_in: fx.Tensor,
        Interm_nope: fx.Tensor,
        Interm_rope: fx.Tensor,
        t_start: fx.Int32,
        t_chunk: fx.Int32,
        K_len: fx.Int32,
        stream: fx.Stream = fx.Stream(None),  # noqa: B008
    ):
        _bwd_dkv_interm_kernel(
            Q, dO, TopK, dS_in, P_in, Interm_nope, Interm_rope, t_start, t_chunk, K_len
        ).launch(grid=(t_chunk, 1, 1), block=(512, 1, 1), stream=stream)

    @flyc.jit
    def launch_prep_i16(
        TopK: fx.Tensor,
        Key16: fx.Tensor,
        N_total: fx.Int32,
        bias: fx.Int32,
        clamp_zero: fx.Int32,
        stream: fx.Stream = fx.Stream(None),  # noqa: B008
    ):
        n_blocks = (N_total + 1023) // 1024
        _prep_i16_key_kernel(TopK, Key16, N_total, bias, clamp_zero).launch(
            grid=(n_blocks, 1, 1), block=(256, 1, 1), stream=stream
        )

    @flyc.jit
    def launch_cast(
        dKV_f32: fx.Tensor,
        dKV_out: fx.Tensor,
        num_kv: fx.Int32,
        stream: fx.Stream = fx.Stream(None),  # noqa: B008
    ):
        _dkv_cast_zero_rope_kernel(dKV_f32, dKV_out).launch(
            grid=(num_kv, 1, 1), block=(256, 1, 1), stream=stream
        )

    return (
        launch_dkv,
        launch_prep_i16,
        launch_gather_i16,
        launch_gather_i16_cz,
        launch_gather_i32,
        launch_cast,
    )
