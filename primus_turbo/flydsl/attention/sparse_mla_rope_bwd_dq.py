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

"""Stage 1 of the sparse-MLA backward with a scored RoPE tail (sparse_mla_rope_bwd.py): dq, and P and dS per
slot."""

import flydsl.compiler as flyc
import flydsl.expr as fx
from flydsl.expr import const_expr, gpu, range_constexpr, rocdl
from flydsl.expr.typing import T
from flydsl.expr.typing import Vector as Vec

from primus_turbo.flydsl.utils import buffer_ops

LOG2E = 1.4426950408889634


def build_dq_kernels(H: int, D_V: int, D_QK: int):
    """The dq / P / dS kernel and its launcher."""
    assert H == 64 and D_V == 512 and D_QK == 576
    D_ROPE = D_QK - D_V
    assert D_ROPE == 64

    @fx.struct
    class DQShared:
        k_lds: fx.Array[
            fx.BFloat16, 2 * 64 * D_V, 16
        ]  # 131,072 B (128 KB: ping-pong K_nope[2][64,512]; Phase-0 Q+dO; Epilogue dQ_nope)
        kr_lds: fx.Array[
            fx.BFloat16, 2 * 64 * D_ROPE, 16
        ]  # 16 KB: K_rope double buffer [2][64, 64]; Q_rope and delta in phase 0; dQ_rope in the epilogue

    @flyc.kernel(known_block_size=[256, 1, 1])
    def _bwd_dq_ds_p_kernel(
        Q: fx.Tensor,
        KV: fx.Tensor,
        O: fx.Tensor,
        dO: fx.Tensor,
        TopK: fx.Tensor,
        LSE: fx.Tensor,
        Delta: fx.Tensor,
        dQ: fx.Tensor,
        dS_out: fx.Tensor,
        P_out: fx.Tensor,
        t_start: fx.Int32,
        t_chunk: fx.Int32,
        K_len: fx.Int32,
        num_kv_bytes: fx.Int32,
        use_xcd128: fx.Int32,
        scale: fx.Float32,
    ):
        """dQ, and P and dS per slot. Four waves, each with 16 heads; Q and dO stay in registers."""
        v8bf_ty = Vec.make_type(8, fx.BFloat16)
        v2bf_ty = Vec.make_type(2, fx.BFloat16)

        lds = fx.SharedAllocator().allocate(DQShared).peek()
        k0_ptr = lds.k_lds.ptr
        k1_ptr = lds.k_lds.ptr + 64 * D_V
        kr0_ptr = lds.kr_lds.ptr
        kr1_ptr = lds.kr_lds.ptr + 64 * D_ROPE

        tid = fx.Int32(gpu.thread_idx.x)
        bid = fx.Int32(gpu.block_idx.x)
        mapped = bid
        if use_xcd128 != 0:
            full_end = (t_chunk // 1024) * 1024
            if bid < full_end:
                grp = bid // 1024
                in_grp = bid % 1024
                xcd = in_grp % 8
                in_xcd = in_grp // 8
                mapped = grp * 1024 + xcd * 128 + in_xcd
        local_t = t_chunk - 1 - mapped
        tok64 = fx.Int64(t_start + local_t)

        wave = tid // 64  # 0..3; a wave owns 16 heads over all 512 latent columns
        lane = tid % 64  # 0..63
        lane_row = lane % 16  # 0..15
        lane_grp = lane // 16  # 0..3

        q_tok = fx.get_iter(Q) + tok64 * (H * D_QK)
        o_tok = fx.get_iter(O) + tok64 * (H * D_V)
        do_tok = fx.get_iter(dO) + tok64 * (H * D_V)
        dq_tok = fx.get_iter(dQ) + tok64 * (H * D_QK)
        topk_tok = fx.get_iter(TopK) + tok64 * fx.Int64(K_len)
        lse_tok = fx.get_iter(LSE) + tok64 * H
        delta_tok = fx.get_iter(Delta) + tok64 * H
        num_k64 = (K_len + 63) // 64
        ds_tok = fx.get_iter(dS_out) + fx.Int64(local_t) * fx.Int64(num_k64) * 4096
        p_tok = fx.get_iter(P_out) + fx.Int64(local_t) * fx.Int64(num_k64) * 4096

        zero_f = fx.Float32(0.0)
        zero_v4f = fx.full(4, 0.0, fx.Float32)
        c_log2e = fx.Float32(LOG2E)

        # Phase 0: each wave loads its own rows of Q, dO, O and Q_rope (two bursts of 8 full 1024-byte rows)
        wave_del = kr1_ptr + wave * 128
        del_out_lds = kr1_ptr + 4 * 128
        r_in8 = lane // 8  # 0..7
        c_in64 = (lane % 8) * 8  # 0, 8, ..., 56
        for r2 in range(0, 2):
            r_base = fx.Int32(r2) * 8
            qvs = [None] * 8
            dovs = [None] * 8
            ovs = [None] * 8
            h_qr = wave * 16 + r_base + r_in8
            qv_rope = fx.ptr_load(q_tok + fx.Int64(h_qr * D_QK + D_V + c_in64), result_type=v8bf_ty)
            for ru in range_constexpr(8):
                h_row = wave * 16 + r_base + ru
                qvs[ru] = fx.ptr_load(q_tok + fx.Int64(h_row * D_QK + lane * 8), result_type=v8bf_ty)
                dovs[ru] = fx.ptr_load(do_tok + fx.Int64(h_row * D_V + lane * 8), result_type=v8bf_ty)
                ovs[ru] = fx.generic_load(
                    o_tok + fx.Int64(h_row * D_V + lane * 8), dtype=fx.BFloat16, count=8, nontemporal=True
                )
            fx.ptr_store(qv_rope, kr0_ptr + (h_qr * D_ROPE + (c_in64 ^ ((h_qr & 7) * 8))))
            for ru in range_constexpr(8):
                h_row = wave * 16 + r_base + ru
                swz_col = (lane * 8) ^ ((h_row & 15) * 8)
                fx.ptr_store(qvs[ru], k0_ptr + (h_row * D_V + swz_col))
                fx.ptr_store(dovs[ru], k1_ptr + (h_row * D_V + swz_col))
                p_sum = zero_f
                for i in range_constexpr(8):
                    p_sum = p_sum + ovs[ru][i].to(fx.Float32) * dovs[ru][i].to(fx.Float32)
                fx.ptr_store(Vec.from_elements([p_sum], fx.Float32).bitcast(fx.BFloat16), wave_del + lane * 2)
                if lane < 16:
                    s16 = (
                        fx.ptr_load(wave_del + lane * 2, result_type=v2bf_ty).bitcast(fx.Float32)[0]
                        + fx.ptr_load(wave_del + (lane + 16) * 2, result_type=v2bf_ty).bitcast(fx.Float32)[0]
                        + fx.ptr_load(wave_del + (lane + 32) * 2, result_type=v2bf_ty).bitcast(fx.Float32)[0]
                        + fx.ptr_load(wave_del + (lane + 48) * 2, result_type=v2bf_ty).bitcast(fx.Float32)[0]
                    )
                    fx.ptr_store(
                        Vec.from_elements([s16], fx.Float32).bitcast(fx.BFloat16), wave_del + lane * 2
                    )
                if lane < 4:
                    s4 = (
                        fx.ptr_load(wave_del + lane * 2, result_type=v2bf_ty).bitcast(fx.Float32)[0]
                        + fx.ptr_load(wave_del + (lane + 4) * 2, result_type=v2bf_ty).bitcast(fx.Float32)[0]
                        + fx.ptr_load(wave_del + (lane + 8) * 2, result_type=v2bf_ty).bitcast(fx.Float32)[0]
                        + fx.ptr_load(wave_del + (lane + 12) * 2, result_type=v2bf_ty).bitcast(fx.Float32)[0]
                    )
                    fx.ptr_store(
                        Vec.from_elements([s4], fx.Float32).bitcast(fx.BFloat16), wave_del + lane * 2
                    )
                if lane == 0:
                    s1 = (
                        fx.ptr_load(wave_del + 0, result_type=v2bf_ty).bitcast(fx.Float32)[0]
                        + fx.ptr_load(wave_del + 2, result_type=v2bf_ty).bitcast(fx.Float32)[0]
                        + fx.ptr_load(wave_del + 4, result_type=v2bf_ty).bitcast(fx.Float32)[0]
                        + fx.ptr_load(wave_del + 6, result_type=v2bf_ty).bitcast(fx.Float32)[0]
                    )
                    fx.ptr_store(s1, delta_tok + fx.Int64(h_row))
                    fx.ptr_store(
                        Vec.from_elements([s1], fx.Float32).bitcast(fx.BFloat16), del_out_lds + h_row * 2
                    )

        k_chk0 = fx.Int32(-1)
        if lane < K_len:
            k_chk0 = fx.ptr_load(topk_tok + fx.Int64(lane))
        k_chk1 = fx.Int32(-1)
        if (64 + lane) < K_len:
            k_chk1 = fx.ptr_load(topk_tok + fx.Int64(64 + lane))

        # KV resource of the exact byte size: the offset of a -1 index is out of range and loads zero
        kv_rsrc = buffer_ops.create_buffer_resource(KV, max_size=False, num_records_bytes=num_kv_bytes)
        lds_ptr_ty = fx.PointerType.get(fx.Int8.ir_type, fx.AddressSpace.Shared, 16)
        k0_lds_i32 = fx.Int32(fx.ptrtoint(k0_ptr))
        kr0_lds_i32 = fx.Int32(fx.ptrtoint(kr0_ptr))
        # Byte offsets of the 4 swizzled K_nope column groups
        wave_swz = (wave & 3) * 16
        voff_kn = [((lane * 8) ^ wave_swz ^ xor_v) * 2 for xor_v in (0, 64, 8, 72)]
        # Precompute swizzled column byte offsets for K_rope (r_step=0 -> swz_r0, r_step=1 -> swz_r1)
        swz_kr_dma0 = (r_in8 & 3) * 16
        col_kr_dma0 = (D_V + (c_in64 ^ swz_kr_dma0)) * 2
        col_kr_dma1 = (D_V + (c_in64 ^ (swz_kr_dma0 ^ 8))) * 2
        row_bytes = fx.Int32(D_QK * 2)

        # Wave-private load of Q_reg[0..15], dO_reg[0..15], lse_h, delta_h into permanent registers
        h_own = wave * 16 + lane_row
        lse_h = fx.ptr_load(lse_tok + fx.Int64(h_own))
        delta_h = fx.ptr_load(del_out_lds + h_own * 2, result_type=v2bf_ty).bitcast(fx.Float32)[0]
        swz_h_own = (h_own & 15) * 8
        swz_h_rope = (h_own & 7) * 8
        q_reg = [None] * 16
        do_reg = [None] * 16
        for ds_i in range_constexpr(16):
            d0 = ds_i * 32 + lane_grp * 8
            col_swz = d0 ^ swz_h_own
            q_reg[ds_i] = fx.ptr_load(k0_ptr + (h_own * D_V + col_swz), result_type=v8bf_ty)
            do_reg[ds_i] = fx.ptr_load(k1_ptr + (h_own * D_V + col_swz), result_type=v8bf_ty)
        q_rope_reg = [None] * 2
        for ds_i in range_constexpr(2):
            d0 = ds_i * 32 + lane_grp * 8
            q_rope_reg[ds_i] = fx.ptr_load(
                kr0_ptr + (h_own * D_ROPE + (d0 ^ swz_h_rope)), result_type=v8bf_ty
            )

        gpu.barrier()

        k_r0 = (lane_row // 4) * 8 + (lane_row % 4)
        swz_k0 = ((k_r0 & 3) * 16) ^ (((k_r0 >> 3) & 1) * 64) ^ (((k_r0 >> 4) & 1) * 8)
        s_off0 = [k_r0 * D_V + ((s * 32 + lane_grp * 8) ^ swz_k0) for s in range_constexpr(4)]
        swz_kr0 = ((k_r0 & 3) * 16) ^ (((k_r0 >> 3) & 1) * 8)
        sr_off0 = [k_r0 * D_ROPE + ((s * 32 + lane_grp * 8) ^ swz_kr0) for s in range_constexpr(2)]

        tr_atom = fx.make_copy_atom(rocdl.cdna4.LDSReadTrans16_64b(), fx.BFloat16)
        tr_layout = fx.make_layout(4, 1)
        tr_r0 = lane_grp * 8 + (lane_row // 4)
        tr_swz0 = ((tr_r0 & 3) * 16) ^ (((tr_r0 >> 3) & 1) * 64) ^ (((tr_r0 >> 4) & 1) * 8)
        tr_c_lane = (lane_row % 4) * 4
        dq_off0 = [tr_r0 * D_V + ((d * 16 + tr_c_lane) ^ tr_swz0) for d in range_constexpr(8)]
        tr_swz_r0 = ((tr_r0 & 3) * 16) ^ (((tr_r0 >> 3) & 1) * 8)
        dqr_off0 = [tr_r0 * D_ROPE + ((d * 16 + tr_c_lane) ^ tr_swz_r0) for d in range_constexpr(4)]

        scale_log2e = scale * c_log2e
        neg_lse_log2e = (zero_f - lse_h) * c_log2e
        neg_scale_delta = (zero_f - scale) * delta_h

        # Prologue: load tile 0 into buffer 0 with buffer_load_lds (non-temporal)
        kv_aux = fx.Int32(2)
        vmask0 = fx.Int64(rocdl.ballot(T.i64, fx.Boolean(k_chk0 >= 0).ir_value()))
        if vmask0 != fx.Int64(0):
            for r_step in range_constexpr(16):
                lk = r_step * 4 + wave
                kr = fx.Int32(rocdl.readlane(T.i32, k_chk0, r_step * 4 + wave))
                soff = (kr >= 0).select(kr * row_bytes, num_kv_bytes)
                swz_id = ((r_step & 1) ^ ((r_step >> 1) & 1)) | (((r_step >> 2) & 1) << 1)
                dst_p = fx.inttoptr(lds_ptr_ty, k0_lds_i32 + lk * (D_V * 2)).llvm_ptr
                rocdl.raw_ptr_buffer_load_lds(
                    kv_rsrc, dst_p, fx.Int32(16), voff_kn[swz_id], soff, fx.Int32(0), kv_aux
                )
            for r_step in range_constexpr(2):
                lk_r = wave * 16 + r_step * 8 + r_in8
                kr_r = fx.Int32(rocdl.ds_bpermute(T.i32, (lk_r * 4).ir_value(), k_chk0.ir_value()))
                col_b = col_kr_dma0 if const_expr(r_step == 0) else col_kr_dma1
                voff_r = (kr_r >= 0).select(kr_r * row_bytes + col_b, num_kv_bytes)
                dst_pr = fx.inttoptr(
                    lds_ptr_ty, kr0_lds_i32 + (wave * 16 + r_step * 8) * (D_ROPE * 2)
                ).llvm_ptr
                rocdl.raw_ptr_buffer_load_lds(
                    kv_rsrc, dst_pr, fx.Int32(16), voff_r, fx.Int32(0), fx.Int32(0), kv_aux
                )
            rocdl.s_waitcnt(vmcnt=0, lgkmcnt=0)
            rocdl.s_barrier()

        # ---- Main loop over 64-key tiles with staggered async buffer_load_lds ping-pong K double-buffering ----
        # State 36..39: sum_k P_k K_rope_k. State 40: this lane's part of sum_k P_k dp_k. Both feed the epilogue.
        dq_init = [zero_v4f for _ in range_constexpr(40)] + [zero_f, vmask0, k_chk1]
        for kt, st in range(0, num_k64, 1, init=dq_init):
            dq_acc = [st[i] for i in range_constexpr(32)]
            dq_rope_acc = [st[32 + i] for i in range_constexpr(4)]
            pk_rope_acc = [st[36 + i] for i in range_constexpr(4)]
            pdp_acc = [fx.Float32(st[40])]
            vmask = fx.Int64(st[41])
            k_chk_nxt = fx.Int32(st[42])

            tile_start = fx.Int32(kt) * 64
            next2_start = tile_start + 128
            cur_buf = fx.Int32(kt) & 1
            nxt_buf = fx.Int32(1) - cur_buf
            k_cur_base = cur_buf * (64 * D_V)
            kr_cur_base = cur_buf * (64 * D_ROPE)
            k_nxt_byte = nxt_buf * (64 * D_V * 2)
            kr_nxt_byte = nxt_buf * (64 * D_ROPE * 2)

            nvmask = fx.Int64(rocdl.ballot(T.i64, fx.Boolean(k_chk_nxt >= 0).ir_value()))
            # Prefetch tile (kt+2)'s topk index (1 VGPR)
            nnk_chk = fx.Int32(-1)
            nnk_slot = next2_start + lane
            if nnk_slot < K_len:
                nnk_chk = fx.ptr_load(topk_tok + fx.Int64(nnk_slot))

            # Issue the 18 buffer_load_lds of tile kt + 1 into the other buffer before the MFMAs of kh = 0
            if nvmask != fx.Int64(0):
                for r_step in range_constexpr(16):
                    lk = r_step * 4 + wave
                    nkr = fx.Int32(rocdl.readlane(T.i32, k_chk_nxt, r_step * 4 + wave))
                    soff = (nkr >= 0).select(nkr * row_bytes, num_kv_bytes)
                    swz_id = ((r_step & 1) ^ ((r_step >> 1) & 1)) | (((r_step >> 2) & 1) << 1)
                    dst_p = fx.inttoptr(lds_ptr_ty, k0_lds_i32 + k_nxt_byte + lk * (D_V * 2)).llvm_ptr
                    rocdl.raw_ptr_buffer_load_lds(
                        kv_rsrc, dst_p, fx.Int32(16), voff_kn[swz_id], soff, fx.Int32(0), kv_aux
                    )
                for r_step in range_constexpr(2):
                    lk_r = wave * 16 + r_step * 8 + r_in8
                    nkr_r = fx.Int32(rocdl.ds_bpermute(T.i32, (lk_r * 4).ir_value(), k_chk_nxt.ir_value()))
                    col_b = col_kr_dma0 if const_expr(r_step == 0) else col_kr_dma1
                    voff_r = (nkr_r >= 0).select(nkr_r * row_bytes + col_b, num_kv_bytes)
                    dst_pr = fx.inttoptr(
                        lds_ptr_ty, kr0_lds_i32 + kr_nxt_byte + (wave * 16 + r_step * 8) * (D_ROPE * 2)
                    ).llvm_ptr
                    rocdl.raw_ptr_buffer_load_lds(
                        kv_rsrc, dst_pr, fx.Int32(16), voff_r, fx.Int32(0), fx.Int32(0), kv_aux
                    )
            rocdl.sched_barrier(0)

            if vmask != fx.Int64(0):
                # 2. Per k32 half: S (576-dim) & dP (512-dim) -> Fast FMA Softmax -> dQ (576-dim) += dS @ K
                for kh in range_constexpr(2):
                    s0, dp0 = zero_v4f, zero_v4f
                    s1, dp1 = zero_v4f, zero_v4f
                    k_off_kh = k_cur_base + kh * 32 * D_V
                    kr_off_kh = kr_cur_base + kh * 32 * D_ROPE
                    kv0_c = fx.ptr_load(k0_ptr + (s_off0[0] + k_off_kh), result_type=v8bf_ty)
                    kv1_c = fx.ptr_load(k0_ptr + (s_off0[2] + (4 * D_V + k_off_kh)), result_type=v8bf_ty)
                    for d_step in range_constexpr(16):
                        if const_expr(d_step < 15):
                            dn = d_step + 1
                            d_hi_off = (dn // 4) * 128 + k_off_kh
                            kv0_n = fx.ptr_load(k0_ptr + (s_off0[dn % 4] + d_hi_off), result_type=v8bf_ty)
                            kv1_n = fx.ptr_load(
                                k0_ptr + (s_off0[(dn % 4) ^ 2] + (4 * D_V + d_hi_off)), result_type=v8bf_ty
                            )
                        else:
                            kvr0_c = fx.ptr_load(kr0_ptr + (sr_off0[0] + kr_off_kh), result_type=v8bf_ty)
                            kvr1_c = fx.ptr_load(
                                kr0_ptr + (sr_off0[0] + (4 * D_ROPE + kr_off_kh)), result_type=v8bf_ty
                            )
                        qv = q_reg[d_step]
                        dov = do_reg[d_step]
                        s0 = fx.Vector(rocdl.mfma_f32_16x16x32_bf16(T.vec(4, T.f32), [kv0_c, qv, s0]))
                        dp0 = fx.Vector(rocdl.mfma_f32_16x16x32_bf16(T.vec(4, T.f32), [kv0_c, dov, dp0]))
                        s1 = fx.Vector(rocdl.mfma_f32_16x16x32_bf16(T.vec(4, T.f32), [kv1_c, qv, s1]))
                        dp1 = fx.Vector(rocdl.mfma_f32_16x16x32_bf16(T.vec(4, T.f32), [kv1_c, dov, dp1]))
                        if const_expr(d_step < 15):
                            kv0_c = kv0_n
                            kv1_c = kv1_n

                    kvr0_n = fx.ptr_load(kr0_ptr + (sr_off0[1] + kr_off_kh), result_type=v8bf_ty)
                    kvr1_n = fx.ptr_load(
                        kr0_ptr + (sr_off0[1] + (4 * D_ROPE + kr_off_kh)), result_type=v8bf_ty
                    )
                    s0 = fx.Vector(rocdl.mfma_f32_16x16x32_bf16(T.vec(4, T.f32), [kvr0_c, q_rope_reg[0], s0]))
                    s1 = fx.Vector(rocdl.mfma_f32_16x16x32_bf16(T.vec(4, T.f32), [kvr1_c, q_rope_reg[0], s1]))
                    s0 = fx.Vector(rocdl.mfma_f32_16x16x32_bf16(T.vec(4, T.f32), [kvr0_n, q_rope_reg[1], s0]))
                    s1 = fx.Vector(rocdl.mfma_f32_16x16x32_bf16(T.vec(4, T.f32), [kvr1_n, q_rope_reg[1], s1]))

                    vm32 = fx.Int32(vmask) if kh == 0 else fx.Int32(vmask >> fx.Int64(32))
                    vm8 = vm32 >> (lane_grp * 8)
                    p_elems = [None] * 8
                    ds_elems = [None] * 8
                    for e in range_constexpr(4):
                        v0_b = (vm8 & (1 << e)) != 0
                        p0_v = v0_b.select(
                            fx.Float32(
                                rocdl.exp2(T.f32, fx.fma(s0[e], scale_log2e, neg_lse_log2e).ir_value())
                            ),
                            zero_f,
                        )
                        ds0_bf = (p0_v * fx.fma(dp0[e], scale, neg_scale_delta)).to(fx.BFloat16)
                        p_elems[e] = p0_v.to(fx.BFloat16)
                        ds_elems[e] = ds0_bf

                        v1_b = (vm8 & (1 << (4 + e))) != 0
                        p1_v = v1_b.select(
                            fx.Float32(
                                rocdl.exp2(T.f32, fx.fma(s1[e], scale_log2e, neg_lse_log2e).ir_value())
                            ),
                            zero_f,
                        )
                        ds1_bf = (p1_v * fx.fma(dp1[e], scale, neg_scale_delta)).to(fx.BFloat16)
                        p_elems[4 + e] = p1_v.to(fx.BFloat16)
                        ds_elems[4 + e] = ds1_bf
                        pdp_acc[0] = fx.fma(p0_v, dp0[e], fx.fma(p1_v, dp1[e], pdp_acc[0]))
                    p_a = Vec.from_elements(p_elems, fx.BFloat16)
                    ds_a = Vec.from_elements(ds_elems, fx.BFloat16)

                    # P and dS go from registers to memory as full 128-byte non-temporal stores
                    pds_off = fx.Int64(kt) * 4096 + fx.Int64(kh * 2048 + wave * 512 + lane * 8)
                    fx.generic_store(p_tok + pds_off, p_a, nontemporal=True)
                    fx.generic_store(ds_tok + pds_off, ds_a, nontemporal=True)

                    s0_0 = fx.make_view(k0_ptr + (dq_off0[0] + k_off_kh), tr_layout)
                    d0_0 = fx.make_rmem_tensor(tr_layout, fx.BFloat16)
                    fx.copy(tr_atom, s0_0, d0_0)
                    s1_0 = fx.make_view(k0_ptr + (dq_off0[4] + (4 * D_V + k_off_kh)), tr_layout)
                    d1_0 = fx.make_rmem_tensor(tr_layout, fx.BFloat16)
                    fx.copy(tr_atom, s1_0, d1_0)
                    b_cur = Vec(d0_0.load()).shuffle(Vec(d1_0.load()), list(range(8)))
                    for d_blk in range_constexpr(32):
                        if const_expr(d_blk < 31):
                            dn = d_blk + 1
                            col_hi_off = (dn // 8) * 128 + k_off_kh
                            s0_n = fx.make_view(k0_ptr + (dq_off0[dn % 8] + col_hi_off), tr_layout)
                            d0_n = fx.make_rmem_tensor(tr_layout, fx.BFloat16)
                            fx.copy(tr_atom, s0_n, d0_n)
                            s1_n = fx.make_view(
                                k0_ptr + (dq_off0[(dn % 8) ^ 4] + (4 * D_V + col_hi_off)), tr_layout
                            )
                            d1_n = fx.make_rmem_tensor(tr_layout, fx.BFloat16)
                            fx.copy(tr_atom, s1_n, d1_n)
                            b_nxt = Vec(d0_n.load()).shuffle(Vec(d1_n.load()), list(range(8)))
                        else:
                            sr0_0 = fx.make_view(kr0_ptr + (dqr_off0[0] + kr_off_kh), tr_layout)
                            dr0_0 = fx.make_rmem_tensor(tr_layout, fx.BFloat16)
                            fx.copy(tr_atom, sr0_0, dr0_0)
                            sr1_0 = fx.make_view(
                                kr0_ptr + (dqr_off0[0] + (4 * D_ROPE + kr_off_kh)), tr_layout
                            )
                            dr1_0 = fx.make_rmem_tensor(tr_layout, fx.BFloat16)
                            fx.copy(tr_atom, sr1_0, dr1_0)
                            br_cur = Vec(dr0_0.load()).shuffle(Vec(dr1_0.load()), list(range(8)))
                        dq_acc[d_blk] = fx.Vector(
                            rocdl.mfma_f32_16x16x32_bf16(T.vec(4, T.f32), [ds_a, b_cur, dq_acc[d_blk]])
                        )
                        if const_expr(d_blk < 31):
                            b_cur = b_nxt

                    for d_blk in range_constexpr(4):
                        if const_expr(d_blk < 3):
                            dn = d_blk + 1
                            sr0_n = fx.make_view(kr0_ptr + (dqr_off0[dn] + kr_off_kh), tr_layout)
                            dr0_n = fx.make_rmem_tensor(tr_layout, fx.BFloat16)
                            fx.copy(tr_atom, sr0_n, dr0_n)
                            sr1_n = fx.make_view(
                                kr0_ptr + (dqr_off0[dn] + (4 * D_ROPE + kr_off_kh)), tr_layout
                            )
                            dr1_n = fx.make_rmem_tensor(tr_layout, fx.BFloat16)
                            fx.copy(tr_atom, sr1_n, dr1_n)
                            br_nxt = Vec(dr0_n.load()).shuffle(Vec(dr1_n.load()), list(range(8)))
                        dq_rope_acc[d_blk] = fx.Vector(
                            rocdl.mfma_f32_16x16x32_bf16(T.vec(4, T.f32), [ds_a, br_cur, dq_rope_acc[d_blk]])
                        )
                        pk_rope_acc[d_blk] = fx.Vector(
                            rocdl.mfma_f32_16x16x32_bf16(T.vec(4, T.f32), [p_a, br_cur, pk_rope_acc[d_blk]])
                        )
                        if const_expr(d_blk < 3):
                            br_cur = br_nxt

            # One barrier per 64-slot tile: wait for the loads of tile kt + 1
            if nvmask != fx.Int64(0):
                rocdl.s_waitcnt(vmcnt=0, lgkmcnt=0)
            rocdl.s_barrier()

            final_st = yield dq_acc + dq_rope_acc + pk_rope_acc + [pdp_acc[0], nvmask, nnk_chk]

        # ---- Epilogue: 128-bit coalesced NT dQ store (packed bf16 conversion; nope via k0_ptr, rope via kr0_ptr) ----
        wave_dq_epi = k0_ptr + wave * (16 * D_V)
        for d_sub in range_constexpr(32):
            v = final_st[d_sub]
            d_col = d_sub * 16 + lane_row
            v01 = Vec.from_elements([v[0].to(fx.BFloat16), v[1].to(fx.BFloat16)], fx.BFloat16)
            v23 = Vec.from_elements([v[2].to(fx.BFloat16), v[3].to(fx.BFloat16)], fx.BFloat16)
            fx.ptr_store(v01[0], wave_dq_epi + ((lane_grp * 4 + 0) * D_V + d_col))
            fx.ptr_store(v01[1], wave_dq_epi + ((lane_grp * 4 + 1) * D_V + d_col))
            fx.ptr_store(v23[0], wave_dq_epi + ((lane_grp * 4 + 2) * D_V + d_col))
            fx.ptr_store(v23[1], wave_dq_epi + ((lane_grp * 4 + 3) * D_V + d_col))
        for r_step in range_constexpr(16):
            v8 = fx.ptr_load(wave_dq_epi + (r_step * D_V + lane * 8), result_type=v8bf_ty)
            fx.generic_store(dq_tok + fx.Int64((wave * 16 + r_step) * D_QK + lane * 8), v8, nontemporal=True)

        # delta = rowsum(o * dO) carries the bf16 rounding of o. sum_k P_k dp_k is the same sum in fp32. Their
        # difference times sum_k P_k K_rope_k is the error that delta leaves in the rope columns of dQ.
        fx.ptr_store(
            Vec.from_elements([fx.Float32(final_st[40])], fx.Float32).bitcast(fx.BFloat16),
            wave_del + lane * 2,
        )
        fx.ptr_store(
            Vec.from_elements([neg_scale_delta], fx.Float32).bitcast(fx.BFloat16), del_out_lds + h_own * 2
        )
        corr = [None] * 4
        for e in range_constexpr(4):
            h_e = lane_grp * 4 + e
            pdp_e = (
                fx.ptr_load(wave_del + h_e * 2, result_type=v2bf_ty).bitcast(fx.Float32)[0]
                + fx.ptr_load(wave_del + (16 + h_e) * 2, result_type=v2bf_ty).bitcast(fx.Float32)[0]
                + fx.ptr_load(wave_del + (32 + h_e) * 2, result_type=v2bf_ty).bitcast(fx.Float32)[0]
                + fx.ptr_load(wave_del + (48 + h_e) * 2, result_type=v2bf_ty).bitcast(fx.Float32)[0]
            )
            nsd_e = fx.ptr_load(del_out_lds + (wave * 16 + h_e) * 2, result_type=v2bf_ty).bitcast(fx.Float32)[
                0
            ]
            corr[e] = zero_f - nsd_e - scale * pdp_e

        wave_dqr_epi = kr0_ptr + wave * (16 * D_ROPE)
        for d_sub in range_constexpr(4):
            v_acc = final_st[32 + d_sub]
            pk = final_st[36 + d_sub]
            v = [fx.fma(corr[e], pk[e], v_acc[e]) for e in range_constexpr(4)]
            d_col = d_sub * 16 + lane_row
            v01 = Vec.from_elements([v[0].to(fx.BFloat16), v[1].to(fx.BFloat16)], fx.BFloat16)
            v23 = Vec.from_elements([v[2].to(fx.BFloat16), v[3].to(fx.BFloat16)], fx.BFloat16)
            fx.ptr_store(v01[0], wave_dqr_epi + ((lane_grp * 4 + 0) * D_ROPE + d_col))
            fx.ptr_store(v01[1], wave_dqr_epi + ((lane_grp * 4 + 1) * D_ROPE + d_col))
            fx.ptr_store(v23[0], wave_dqr_epi + ((lane_grp * 4 + 2) * D_ROPE + d_col))
            fx.ptr_store(v23[1], wave_dqr_epi + ((lane_grp * 4 + 3) * D_ROPE + d_col))
        for r2 in range_constexpr(2):
            h_local = r2 * 8 + r_in8
            v8 = fx.ptr_load(wave_dqr_epi + (h_local * D_ROPE + c_in64), result_type=v8bf_ty)
            fx.generic_store(
                dq_tok + fx.Int64((wave * 16 + h_local) * D_QK + D_V + c_in64), v8, nontemporal=True
            )

    @flyc.jit
    def launch_dq(
        Q: fx.Tensor,
        KV: fx.Tensor,
        O: fx.Tensor,
        dO: fx.Tensor,
        TopK: fx.Tensor,
        LSE: fx.Tensor,
        Delta: fx.Tensor,
        dQ: fx.Tensor,
        dS_out: fx.Tensor,
        P_out: fx.Tensor,
        t_start: fx.Int32,
        t_chunk: fx.Int32,
        K_len: fx.Int32,
        num_kv_bytes: fx.Int32,
        use_xcd128: fx.Int32,
        scale: fx.Float32,
        stream: fx.Stream = fx.Stream(None),  # noqa: B008
    ):
        _bwd_dq_ds_p_kernel(
            Q,
            KV,
            O,
            dO,
            TopK,
            LSE,
            Delta,
            dQ,
            dS_out,
            P_out,
            t_start,
            t_chunk,
            K_len,
            num_kv_bytes,
            use_xcd128,
            scale,
        ).launch(grid=(t_chunk, 1, 1), block=(256, 1, 1), stream=stream)

    return launch_dq
