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

"""Sparse-MLA backward for gfx950 with a scored RoPE tail (DeepSeek-V3.2 / GLM-5.3 form), 64 heads.

Three stages, in chunks of tokens: (1) dq, and P and dS per slot; (2) the per-slot dkv contributions (interm);
(3) a sort of the indices and a gather-reduce of interm per kv row into an fp32 dkv, then a cast to bf16.
The sort and the zeroing of dkv run on a second CUDA stream beside stages 1 and 2. Columns 512..575 of dq and
dkv get the score term only.
"""

import math

import flydsl.compiler as flyc
import flydsl.expr as fx
import torch
from flydsl.expr import const_expr, gpu, range_constexpr, rocdl
from flydsl.expr.typing import T
from flydsl.expr.typing import Vector as Vec

import primus_turbo.common.envs as envs
from primus_turbo.flydsl.utils import buffer_ops

LOG2E = 1.4426950408889634


def is_rope_bwd_supported() -> bool:
    """True when the installed FlyDSL has the APIs these kernels use (0.3.4.1 and 0.5.4 do)."""
    return (
        T is not None and hasattr(rocdl, "cdna4") and hasattr(fx, "struct") and hasattr(fx, "SharedAllocator")
    )


_KERNEL_CACHE = {}
_AUX_STREAMS = {}

# Scratch bytes of one (token, slot) pair: interm (576 bf16) and one P and one dS value per head (64 bf16 each).
_SLOT_SCRATCH_BYTES = 576 * 2 + 2 * 64 * 2


def _build_bwd_kernels(H: int, D_V: int, D_QK: int):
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
                                can8 = fx.Int32(0)
                                if pos + 8 <= end:
                                    if load_kv(pos + 7) == cur_kv:
                                        can8 = fx.Int32(1)
                                if can8 != 0:
                                    s_lane = fx.Int32(0)
                                    if lane < 8:
                                        s_lane = fx.ptr_load(id_base + fx.Int64(pos + lane))
                                    ss = [
                                        fx.Int32(rocdl.readlane(T.i32, s_lane, u)) for u in range_constexpr(8)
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

    @fx.struct
    class SinkShared:
        red: fx.Array[fx.Float32, 256, 16]

    @flyc.kernel(known_block_size=[256, 1, 1])
    def _dsink_reduce_kernel(
        Sink: fx.Tensor,
        LSE: fx.Tensor,
        Delta: fx.Tensor,
        dSink: fx.Tensor,
        T_len: fx.Int32,
    ):
        lds = fx.SharedAllocator().allocate(SinkShared).peek()
        red_ptr = lds.red.ptr
        h = fx.Int32(gpu.block_idx.x)
        tid = fx.Int32(gpu.thread_idx.x)
        sink_h = fx.ptr_load(fx.get_iter(Sink) + fx.Int64(h))
        lse_base = fx.get_iter(LSE)
        delta_base = fx.get_iter(Delta)
        c_log2e = fx.Float32(LOG2E)

        num_steps = (T_len + 255) // 256
        acc_init = [fx.Float32(0.0)]
        for st, state in range(0, num_steps, 1, init=acc_init):
            t_idx = fx.Int32(st) * 256 + tid
            acc = state[0]
            if t_idx < T_len:
                off = fx.Int64(t_idx) * H + fx.Int64(h)
                lse_v = fx.ptr_load(lse_base + off)
                del_v = fx.ptr_load(delta_base + off)
                arg = (sink_h - lse_v) * c_log2e
                p_s = fx.Float32(rocdl.exp2(T.f32, arg.ir_value()))
                acc = acc - p_s * del_v
            acc_final = yield [acc]

        fx.ptr_store(acc_final, red_ptr + tid)
        gpu.barrier()
        for stride in range_constexpr(8):
            s = 128 >> stride
            if tid < s:
                v = fx.ptr_load(red_ptr + tid) + fx.ptr_load(red_ptr + (tid + s))
                fx.ptr_store(v, red_ptr + tid)
            gpu.barrier()
        if tid == 0:
            fx.ptr_store(fx.ptr_load(red_ptr), fx.get_iter(dSink) + fx.Int64(h))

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

    @flyc.jit
    def launch_dsink(
        Sink: fx.Tensor,
        LSE: fx.Tensor,
        Delta: fx.Tensor,
        dSink: fx.Tensor,
        T_len: fx.Int32,
        stream: fx.Stream = fx.Stream(None),  # noqa: B008
    ):
        _dsink_reduce_kernel(Sink, LSE, Delta, dSink, T_len).launch(
            grid=(H, 1, 1), block=(256, 1, 1), stream=stream
        )

    return (
        launch_dq,
        launch_dkv,
        launch_prep_i16,
        launch_gather_i16,
        launch_gather_i16_cz,
        launch_gather_i32,
        launch_cast,
        launch_dsink,
    )


def _get_entry(H, D_V, D_QK, device):
    key = (H, D_V, D_QK, device.index)
    entry = _KERNEL_CACHE.get(key)
    if entry is None:
        (
            launch_dq,
            launch_dkv,
            launch_prep_i16,
            launch_gather_i16,
            launch_gather_i16_cz,
            launch_gather_i32,
            launch_cast,
            launch_dsink,
        ) = _build_bwd_kernels(H, D_V, D_QK)
        entry = {
            "launch_dq": launch_dq,
            "launch_dkv": launch_dkv,
            "launch_prep_i16": launch_prep_i16,
            "launch_gather_i16": launch_gather_i16,
            "launch_gather_i16_cz": launch_gather_i16_cz,
            "launch_gather_i32": launch_gather_i32,
            "launch_cast": launch_cast,
            "launch_dsink": launch_dsink,
            "dq": None,
            "dkv": None,
            "prep_i16": None,
            "gather_i16": None,
            "gather_i16_cz": None,
            "gather_i32": None,
            "cast": None,
            "dsink": None,
        }
        _KERNEL_CACHE[key] = entry
    return entry


def _run_or_compile(entry, name, args):
    fn = entry[name]
    if fn is None:
        entry[name] = flyc.compile(entry["launch_" + name], *args)
    else:
        fn(*args)


def sparse_mla_rope_bwd_flydsl(q, kv, o, do, topk_indices, lse, attn_sink=None, kv_lora_rank=512, scale=None):
    """Returns (dq, dkv, d_sink): dq like q, dkv like kv, d_sink (H,) fp32 or None.

    The tokens are processed in chunks whose per-slot scratch (interm, P, dS) fits
    PRIMUS_TURBO_SPARSE_MLA_BWD_SCRATCH_MB; one token's slots are the smallest chunk."""
    assert q.is_contiguous() and kv.is_contiguous() and o.is_contiguous() and do.is_contiguous()
    assert topk_indices.is_contiguous() and lse.is_contiguous()
    assert q.dtype == torch.bfloat16 and kv.dtype == torch.bfloat16 and topk_indices.dtype == torch.int32
    T_len, H, D_QK = q.shape
    D_V = int(kv_lora_rank)
    D_ROPE = D_QK - D_V
    K_len = topk_indices.shape[1]
    assert K_len % 64 == 0, "topk must be a multiple of 64 (pad with -1)"
    assert o.shape == (T_len, H, D_V) and do.shape == o.shape and lse.shape == (T_len, H)
    if attn_sink is not None:
        assert attn_sink.dtype == torch.float32 and attn_sink.shape == (H,) and attn_sink.is_contiguous()
    if scale is None:
        scale = 1.0 / math.sqrt(D_QK)

    kv_orig_shape = kv.shape
    kv_2d = kv.reshape(-1, D_QK)
    num_kv = kv_2d.shape[0]
    dev = q.device
    if T_len == 0:
        d_sink0 = None if attn_sink is None else torch.zeros_like(attn_sink)
        return torch.empty_like(q), torch.zeros_like(kv), d_sink0

    dq = torch.empty_like(q)
    dkv_f32 = torch.empty((num_kv, D_QK), dtype=torch.float32, device=dev)
    dkv_2d = torch.empty((num_kv, D_QK), dtype=kv.dtype, device=dev)
    delta = torch.empty((T_len, H), dtype=torch.float32, device=dev)

    scratch_bytes = envs.PRIMUS_TURBO_SPARSE_MLA_BWD_SCRATCH_MB << 20
    t_chunk_max = max(1, min(T_len, scratch_bytes // (K_len * _SLOT_SCRATCH_BYTES)))
    num_k64_buf = (K_len + 63) // 64
    interm_nope = torch.empty((t_chunk_max, K_len, D_V), dtype=torch.bfloat16, device=dev)
    interm_rope = torch.empty((t_chunk_max, K_len, D_ROPE), dtype=torch.bfloat16, device=dev)
    ds_buf = torch.empty((t_chunk_max, num_k64_buf, 4096), dtype=torch.bfloat16, device=dev)
    p_buf = torch.empty((t_chunk_max, num_k64_buf, 4096), dtype=torch.bfloat16, device=dev)

    main_s = torch.cuda.current_stream(dev)
    aux_s = _AUX_STREAMS.get(dev)
    if aux_s is None:
        aux_s = torch.cuda.Stream(device=dev)
        _AUX_STREAMS[dev] = aux_s

    stream = fx.Stream(main_s)
    aux_fx_stream = fx.Stream(aux_s)
    entry = _get_entry(H, D_V, D_QK, dev)

    if num_kv <= 32768:
        sort_mode = "i16"
        kv_bias = 0
        clamp_zero = 0
        gather_key = "gather_i16"
    elif num_kv <= 65535:
        sort_mode = "i16"
        kv_bias = 32767
        clamp_zero = 0
        gather_key = "gather_i16"
    elif num_kv == 65536:
        sort_mode = "i16"
        kv_bias = 32768
        clamp_zero = 1
        gather_key = "gather_i16_cz"
    else:
        sort_mode = "i32"
        kv_bias = 0
        clamp_zero = 0
        gather_key = "gather_i32"

    key16_buf = (
        torch.empty((t_chunk_max * K_len,), dtype=torch.int16, device=dev) if sort_mode == "i16" else None
    )
    d_sink = torch.empty((H,), dtype=torch.float32, device=dev) if attn_sink is not None else None
    dsink_launched_aux = False

    for chunk_idx, t_start in enumerate(range(0, T_len, t_chunk_max)):
        t_chunk = min(t_chunk_max, T_len - t_start)
        is_last_chunk = (t_start + t_chunk) >= T_len
        inope_slice = interm_nope[:t_chunk]
        irope_slice = interm_rope[:t_chunk]
        ds_slice = ds_buf[:t_chunk]
        p_slice = p_buf[:t_chunk]

        n_total = t_chunk * K_len
        flat_topk = topk_indices[t_start : t_start + t_chunk].reshape(-1)
        if 20 * 1024 * 1024 <= n_total < 100 * 1024 * 1024:
            ovl_mode = "dkv"
        elif n_total >= 512 * 1024:
            ovl_mode = "dq"
        else:
            ovl_mode = "none"

        # Ensure prep_i16 is compiled on main_s before aux_s launch if needed
        if sort_mode == "i16" and entry["prep_i16"] is None and ovl_mode != "none":
            key16_slice = key16_buf[:n_total]
            _run_or_compile(entry, "prep_i16", (flat_topk, key16_slice, n_total, kv_bias, clamp_zero, stream))
            prep_done_on_main = True
        else:
            prep_done_on_main = False

        def _launch_aux_sort():
            aux_s.wait_stream(main_s)
            with torch.cuda.stream(aux_s):
                if chunk_idx == 0:  # noqa: B023
                    dkv_f32.zero_()
                if sort_mode == "i16":
                    key16_slice = key16_buf[:n_total]  # noqa: B023
                    if not prep_done_on_main:  # noqa: B023
                        entry["prep_i16"](flat_topk, key16_slice, n_total, kv_bias, clamp_zero, aux_fx_stream)  # noqa: B023
                    s_kv, s_i64 = torch.sort(key16_slice)
                else:
                    s_kv, s_i64 = torch.sort(flat_topk)  # noqa: B023
                i_data = s_i64.to(torch.int32)
            if chunk_idx == 0:  # noqa: B023
                dkv_f32.record_stream(aux_s)
            flat_topk.record_stream(aux_s)  # noqa: B023
            if key16_buf is not None:
                key16_buf.record_stream(aux_s)
            return s_kv, i_data

        if ovl_mode == "dq":
            # Overlap dkv_f32 zeroing + topk sort on aux_stream concurrently with dq_ds_p + dkv_interm
            sorted_kv, inv_data = _launch_aux_sort()
        elif ovl_mode == "none" and chunk_idx == 0:
            dkv_f32.zero_()

        use_xcd128 = 1 if (num_kv > 49152 and t_chunk >= 1024) else 0
        _run_or_compile(
            entry,
            "dq",
            (
                q,
                kv_2d,
                o,
                do,
                topk_indices,
                lse,
                delta,
                dq,
                ds_slice,
                p_slice,
                t_start,
                t_chunk,
                K_len,
                num_kv * D_QK * 2,
                use_xcd128,
                float(scale),
                stream,
            ),
        )

        if ovl_mode == "dkv":
            # Start the sort after the dq kernel, so that it runs beside the dkv kernel only
            sorted_kv, inv_data = _launch_aux_sort()

        _run_or_compile(
            entry,
            "dkv",
            (
                q,
                do,
                topk_indices,
                ds_slice,
                p_slice,
                inope_slice,
                irope_slice,
                t_start,
                t_chunk,
                K_len,
                stream,
            ),
        )

        if ovl_mode != "none":
            main_s.wait_stream(aux_s)
            sorted_kv.record_stream(main_s)
            inv_data.record_stream(main_s)
        else:
            if sort_mode == "i16":
                key16_slice = key16_buf[:n_total]
                _run_or_compile(
                    entry, "prep_i16", (flat_topk, key16_slice, n_total, kv_bias, clamp_zero, stream)
                )
                sorted_kv, si64 = torch.sort(key16_slice)
            else:
                sorted_kv, si64 = torch.sort(flat_topk)
            inv_data = si64.to(torch.int32)

        if is_last_chunk and attn_sink is not None and entry["dsink"] is not None:
            # d_sink runs on the second stream, beside the gather and the cast
            aux_s.wait_stream(main_s)
            entry["dsink"](attn_sink, lse, delta, d_sink, T_len, aux_fx_stream)
            d_sink.record_stream(aux_s)
            delta.record_stream(aux_s)
            dsink_launched_aux = True

        g_tile = 1024 if n_total >= 12 * 1024 * 1024 else (512 if n_total >= 4 * 1024 * 1024 else 256)
        _run_or_compile(
            entry,
            gather_key,
            (
                inope_slice,
                irope_slice,
                sorted_kv,
                inv_data,
                flat_topk,
                dkv_f32,
                n_total,
                g_tile,
                1 if chunk_idx == 0 else 0,
                kv_bias,
                stream,
            ),
        )

    _run_or_compile(entry, "cast", (dkv_f32, dkv_2d, num_kv, stream))

    if attn_sink is not None:
        if dsink_launched_aux:
            main_s.wait_stream(aux_s)
            d_sink.record_stream(main_s)
        else:
            _run_or_compile(entry, "dsink", (attn_sink, lse, delta, d_sink, T_len, stream))

    return dq, dkv_2d.reshape(kv_orig_shape), d_sink
