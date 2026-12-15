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

"""The dq and dkv-contribution kernels of the 64-head DeepSeek-V4 sparse-MLA backward (sparse_mla_bwd_v2.py): dq
with P and dS, the per-slot dkv contributions (interm), and the kernel that fuses the two."""

import flydsl.compiler as flyc
import flydsl.expr as fx
from flydsl.expr import const_expr, gpu, range_constexpr, rocdl
from flydsl.expr.typing import T
from flydsl.expr.typing import Vector as Vec

_LOG2E = 1.4426950408889634


def build_fused_kernels(H: int, D_V: int, D_QK: int):
    """The dq, interm and fused dq + interm kernels and their launchers."""
    assert H == 64 and D_V == 512 and D_QK >= D_V
    D_ROPE = D_QK - D_V

    @fx.struct
    class DQShared:
        k_lds: fx.Array[fx.BFloat16, 2 * 64 * D_V, 16]  # 128 KB: Phase-0 Q/dO, K[64,512], epilogue dQ
        epi_lds: fx.Array[fx.BFloat16, 2 * 64 * 64, 16]  # 16 KB: P[64,64] & dS[64,64] staging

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
        K_len: fx.Int32,
        scale: fx.Float32,
        fill_empty: fx.Int32,
    ):
        v8bf_ty = Vec.make_type(8, fx.BFloat16)
        v2bf_ty = Vec.make_type(2, fx.BFloat16)

        lds = fx.SharedAllocator().allocate(DQShared).peek()
        k0_ptr = lds.k_lds.ptr
        k1_ptr = lds.k_lds.ptr + 64 * D_V
        p_epi_ptr = lds.epi_lds.ptr
        ds_epi_ptr = lds.epi_lds.ptr + 64 * 64

        tid = fx.Int32(gpu.thread_idx.x)
        local_t = fx.Int32(gpu.block_idx.x)
        tok64 = fx.Int64(t_start + local_t)

        wave = tid // 64
        lane = tid % 64
        lane_row = lane % 16
        lane_grp = lane // 16

        q_tok = fx.get_iter(Q) + tok64 * (H * D_QK)
        o_tok = fx.get_iter(O) + tok64 * (H * D_V)
        do_tok = fx.get_iter(dO) + tok64 * (H * D_V)
        dq_tok = fx.get_iter(dQ) + tok64 * (H * D_QK)
        topk_tok = fx.get_iter(TopK) + tok64 * fx.Int64(K_len)
        lse_tok = fx.get_iter(LSE) + tok64 * H
        delta_tok = fx.get_iter(Delta) + tok64 * H
        kv_base = fx.get_iter(KV)
        ds_tok = fx.get_iter(dS_out) + fx.Int64(local_t) * fx.Int64(K_len) * H
        p_tok = fx.get_iter(P_out) + fx.Int64(local_t) * fx.Int64(K_len) * H

        zero_f = fx.Float32(0.0)
        zero_v4f = fx.full(4, 0.0, fx.Float32)
        zero_v8bf = fx.full(8, 0.0, fx.BFloat16)
        c_log2e = fx.Float32(_LOG2E)
        lse_floor = fx.Float32(-3.0e38)

        # Phase 0: 2x8 burst coalesced wave-private load of Q, dO, NT O + register-only shuffle_xor delta
        delta_h = zero_f
        o_keep = [None] * 16
        for r2 in range_constexpr(2):
            r_base = r2 * 8
            qvs = [None] * 8
            dovs = [None] * 8
            ovs = [None] * 8
            for ru in range_constexpr(8):
                h_row = wave * 16 + r_base + ru
                qvs[ru] = fx.generic_load(
                    q_tok + fx.Int64(h_row * D_QK + lane * 8), dtype=fx.BFloat16, count=8, nontemporal=True
                )
                dovs[ru] = fx.generic_load(
                    do_tok + fx.Int64(h_row * D_V + lane * 8), dtype=fx.BFloat16, count=8, nontemporal=True
                )
                ovs[ru] = fx.generic_load(
                    o_tok + fx.Int64(h_row * D_V + lane * 8), dtype=fx.BFloat16, count=8, nontemporal=True
                )
                o_keep[r_base + ru] = ovs[ru]
            for ru in range_constexpr(8):
                h_row = wave * 16 + r_base + ru
                swz_col = (lane * 8) ^ ((h_row & 15) * 8)
                fx.ptr_store(qvs[ru], k0_ptr + (h_row * D_V + swz_col))
                fx.ptr_store(dovs[ru], k1_ptr + (h_row * D_V + swz_col))
                p_sum = zero_f
                for i in range_constexpr(8):
                    p_sum = p_sum + ovs[ru][i].to(fx.Float32) * dovs[ru][i].to(fx.Float32)
                for xor_s in range_constexpr(6):
                    p_sum = p_sum + fx.gpu.shuffle_xor(p_sum, 32 >> xor_s, 64)
                delta_h = (lane_row == (r_base + ru)).select(p_sum, delta_h)
                if lane == 0:
                    fx.ptr_store(p_sum, delta_tok + fx.Int64(h_row))

        k_chk0 = fx.Int32(-1)
        if lane < K_len:
            k_chk0 = fx.ptr_load(topk_tok + fx.Int64(lane))

        h_own = wave * 16 + lane_row
        lse_raw = fx.ptr_load(lse_tok + fx.Int64(h_own))
        # Clamp -inf lse (all-invalid row with attn_sink=None) to avoid NaN in exp2
        lse_h = (lse_raw > lse_floor).select(lse_raw, lse_floor)
        swz_h_own = (h_own & 15) * 8
        q_reg = [None] * 16
        do_reg = [None] * 16
        for ds_i in range_constexpr(16):
            d0 = ds_i * 32 + lane_grp * 8
            col_swz = d0 ^ swz_h_own
            q_reg[ds_i] = fx.ptr_load(k0_ptr + (h_own * D_V + col_swz), result_type=v8bf_ty)
            do_reg[ds_i] = fx.ptr_load(k1_ptr + (h_own * D_V + col_swz), result_type=v8bf_ty)

        gpu.barrier()

        num_k64 = (K_len + 63) // 64
        k_r0 = (lane_row // 4) * 8 + (lane_row % 4)
        swz_k0 = ((k_r0 & 3) * 16) ^ (((k_r0 >> 3) & 1) * 64) ^ (((k_r0 >> 4) & 1) * 8)
        s_off0 = [k_r0 * D_V + ((s * 32 + lane_grp * 8) ^ swz_k0) for s in range_constexpr(4)]

        tr_atom = fx.make_copy_atom(rocdl.cdna4.LDSReadTrans16_64b(), fx.BFloat16)
        tr_layout = fx.make_layout(4, 1)
        tr_r0 = lane_grp * 8 + (lane_row // 4)
        tr_swz0 = ((tr_r0 & 3) * 16) ^ (((tr_r0 >> 3) & 1) * 64) ^ (((tr_r0 >> 4) & 1) * 8)
        tr_c_lane = (lane_row % 4) * 4
        dq_off0 = [tr_r0 * D_V + ((d * 16 + tr_c_lane) ^ tr_swz0) for d in range_constexpr(8)]

        scale_log2e = scale * c_log2e
        neg_lse_log2e = (zero_f - lse_h) * c_log2e
        neg_scale_delta = (zero_f - scale) * delta_h
        swz_l0 = (lane * 8) ^ ((wave & 3) * 16)
        lane_k_off = fx.Int64(lane * 8)
        h_epi_swz = h_own ^ (lane_grp * 16)
        h_c = (lane % 8) * 8
        h_c_swz = h_c ^ (wave * 16)

        # State 32: this lane's part of sum_k P_k dp_k, for the epilogue.
        dq_init = [zero_v4f for _ in range_constexpr(32)] + [zero_f, k_chk0]
        for kt, st in range(0, num_k64, 1, init=dq_init):
            dq_acc = [st[i] for i in range_constexpr(32)]
            pdp_acc = [fx.Float32(st[32])]
            k_chk_val = fx.Int32(st[33])
            tile_start = fx.Int32(kt) * 64
            next_start = tile_start + 64
            vmask = fx.Int64(rocdl.ballot(T.i64, fx.Boolean(k_chk_val >= 0).ir_value()))

            nk_chk = fx.Int32(-1)
            nk_slot = next_start + lane
            if nk_slot < K_len:
                nk_chk = fx.ptr_load(topk_tok + fx.Int64(nk_slot))

            # A tile whose slots are all -1 stores zeros when it runs. The closed-form dKV kernels read
            # every slot without reading topk_indices, so their callers set fill_empty.
            if (vmask != fx.Int64(0)) | (fill_empty != 0):
                full_tile = next_start <= K_len

                krs = [
                    fx.Int32(rocdl.readlane(T.i32, k_chk_val, r_step * 4 + wave))
                    for r_step in range_constexpr(16)
                ]
                kvs = [
                    fx.ptr_load(
                        kv_base
                        + fx.Int64((krs[r_step] >= 0).select(krs[r_step], fx.Int32(0))) * D_QK
                        + lane_k_off,
                        result_type=v8bf_ty,
                    )
                    for r_step in range_constexpr(16)
                ]
                for r_step in range_constexpr(16):
                    lk = r_step * 4 + wave
                    swz_xor = ((((lk >> 2) ^ (lk >> 3)) & 1) * 64) ^ (((lk >> 4) & 1) * 8)
                    dst_k = k0_ptr + (lk * D_V + (swz_l0 ^ swz_xor))
                    if krs[r_step] >= 0:
                        fx.ptr_store(kvs[r_step], dst_k)
                    else:
                        fx.ptr_store(zero_v8bf, dst_k)
                gpu.barrier()

                for kh in range_constexpr(2):
                    s0, dp0 = zero_v4f, zero_v4f
                    s1, dp1 = zero_v4f, zero_v4f
                    k_off_kh = kh * 32 * D_V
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
                        qv = q_reg[d_step]
                        dov = do_reg[d_step]
                        s0 = fx.Vector(rocdl.mfma_f32_16x16x32_bf16(T.vec(4, T.f32), [kv0_c, qv, s0]))
                        dp0 = fx.Vector(rocdl.mfma_f32_16x16x32_bf16(T.vec(4, T.f32), [kv0_c, dov, dp0]))
                        s1 = fx.Vector(rocdl.mfma_f32_16x16x32_bf16(T.vec(4, T.f32), [kv1_c, qv, s1]))
                        dp1 = fx.Vector(rocdl.mfma_f32_16x16x32_bf16(T.vec(4, T.f32), [kv1_c, dov, dp1]))
                        if const_expr(d_step < 15):
                            kv0_c = kv0_n
                            kv1_c = kv1_n

                    vm32 = fx.Int32(vmask) if kh == 0 else fx.Int32(vmask >> fx.Int64(32))
                    vm8 = vm32 >> (lane_grp * 8)
                    ds_elems = [None] * 8
                    for e in range_constexpr(4):
                        kl0 = kh * 32 + lane_grp * 8 + e
                        v0_b = (vm8 & (1 << e)) != 0
                        p0_v = v0_b.select(
                            fx.Float32(rocdl.exp2(T.f32, (s0[e] * scale_log2e + neg_lse_log2e).ir_value())),
                            zero_f,
                        )
                        ds0_bf = (p0_v * (dp0[e] * scale + neg_scale_delta)).to(fx.BFloat16)
                        ds_elems[e] = ds0_bf
                        fx.ptr_store(p0_v.to(fx.BFloat16), p_epi_ptr + (kl0 * 64 + h_epi_swz))
                        fx.ptr_store(ds0_bf, ds_epi_ptr + (kl0 * 64 + h_epi_swz))

                        v1_b = (vm8 & (1 << (4 + e))) != 0
                        p1_v = v1_b.select(
                            fx.Float32(rocdl.exp2(T.f32, (s1[e] * scale_log2e + neg_lse_log2e).ir_value())),
                            zero_f,
                        )
                        ds1_bf = (p1_v * (dp1[e] * scale + neg_scale_delta)).to(fx.BFloat16)
                        ds_elems[4 + e] = ds1_bf
                        pdp_acc[0] = pdp_acc[0] + p0_v * dp0[e] + p1_v * dp1[e]
                        fx.ptr_store(p1_v.to(fx.BFloat16), p_epi_ptr + ((kl0 + 4) * 64 + h_epi_swz))
                        fx.ptr_store(ds1_bf, ds_epi_ptr + ((kl0 + 4) * 64 + h_epi_swz))

                    ds_a = Vec.from_elements(ds_elems, fx.BFloat16)

                    # Depth-2 software-pipelined ds_read_b64_tr_b16 (hides ~30-cycle tr16 latency behind 2 MFMAs)
                    def _load_k_tr(d_idx, k_off_kh=k_off_kh):
                        col_hi_off = (d_idx // 8) * 128 + k_off_kh
                        s0_v = fx.make_view(k0_ptr + (dq_off0[d_idx % 8] + col_hi_off), tr_layout)
                        d0_v = fx.make_rmem_tensor(tr_layout, fx.BFloat16)
                        fx.copy(tr_atom, s0_v, d0_v)
                        s1_v = fx.make_view(
                            k0_ptr + (dq_off0[(d_idx % 8) ^ 4] + (4 * D_V + col_hi_off)), tr_layout
                        )
                        d1_v = fx.make_rmem_tensor(tr_layout, fx.BFloat16)
                        fx.copy(tr_atom, s1_v, d1_v)
                        return Vec(d0_v.load()).shuffle(Vec(d1_v.load()), list(range(8)))

                    b_cur = _load_k_tr(0)
                    b_nxt1 = _load_k_tr(1)
                    for d_blk in range_constexpr(32):
                        if const_expr(d_blk < 30):
                            b_nxt2 = _load_k_tr(d_blk + 2)
                        dq_acc[d_blk] = fx.Vector(
                            rocdl.mfma_f32_16x16x32_bf16(T.vec(4, T.f32), [ds_a, b_cur, dq_acc[d_blk]])
                        )
                        if const_expr(d_blk < 31):
                            b_cur = b_nxt1
                        if const_expr(d_blk < 30):
                            b_nxt1 = b_nxt2

                gpu.barrier()

                for ph in range_constexpr(2):
                    k_loc = ph * 32 + wave * 8 + (lane // 8)
                    vp8 = fx.ptr_load(p_epi_ptr + (k_loc * 64 + h_c_swz), result_type=v8bf_ty)
                    vd8 = fx.ptr_load(ds_epi_ptr + (k_loc * 64 + h_c_swz), result_type=v8bf_ty)
                    k_g = tile_start + k_loc
                    if full_tile | (k_g < K_len):
                        out_off = fx.Int64(k_g * H + h_c)
                        fx.generic_store(p_tok + out_off, vp8, nontemporal=True)
                        fx.generic_store(ds_tok + out_off, vd8, nontemporal=True)

            final_st = yield dq_acc + [pdp_acc[0], nk_chk]

        # Epilogue: bank-conflict-free swizzled wave-private dQ staging -> 128B full-line NT stores
        wave_dq_epi = k0_ptr + wave * (16 * D_V)
        dq_epi_swz = lane_grp * 16
        for d_sub in range_constexpr(32):
            v = final_st[d_sub]
            d_col_swz = (d_sub * 16 + lane_row) ^ dq_epi_swz
            for e in range_constexpr(4):
                h_local = lane_grp * 4 + e
                fx.ptr_store(v[e].to(fx.BFloat16), wave_dq_epi + (h_local * D_V + d_col_swz))
        # delta = rowsum(o * dO) carries the bf16 rounding of o. sum_k P_k dp_k is the same sum in fp32. Their
        # difference times sum_k P_k K_k, which is o, is the error that delta leaves in dQ. o stays in registers
        # from phase 0: a second load of it costs 25 % of this kernel's time on a window-only layer.
        pdp_h = fx.Float32(final_st[32])
        pdp_h = pdp_h + fx.gpu.shuffle_xor(pdp_h, 16, 64)
        pdp_h = pdp_h + fx.gpu.shuffle_xor(pdp_h, 32, 64)
        corr_lds = k1_ptr + wave * 32
        fx.ptr_store(
            Vec.from_elements([zero_f - neg_scale_delta - scale * pdp_h], fx.Float32).bitcast(fx.BFloat16),
            corr_lds + lane_row * 2,
        )
        for r_step in range_constexpr(16):
            r_col_swz = (lane * 8) ^ (((r_step >> 2) & 3) * 16)
            v8 = fx.ptr_load(wave_dq_epi + (r_step * D_V + r_col_swz), result_type=v8bf_ty)
            o8 = o_keep[r_step]
            corr_r = fx.ptr_load(corr_lds + r_step * 2, result_type=v2bf_ty).bitcast(fx.Float32)[0]
            v8 = Vec.from_elements(
                [
                    (v8[i].to(fx.Float32) + corr_r * o8[i].to(fx.Float32)).to(fx.BFloat16)
                    for i in range_constexpr(8)
                ],
                fx.BFloat16,
            )
            fx.generic_store(dq_tok + fx.Int64((wave * 16 + r_step) * D_QK + lane * 8), v8, nontemporal=True)

        if const_expr(D_ROPE > 0):
            if const_expr(D_ROPE == 64):
                for r_step in range_constexpr(2):
                    r_h = (r_step * 256 + tid) // 8
                    r_c = (tid % 8) * 8
                    fx.generic_store(dq_tok + fx.Int64(r_h * D_QK + D_V + r_c), zero_v8bf, nontemporal=True)
            else:
                zero_bf = fx.BFloat16(0.0)
                rope_total = H * D_ROPE
                for i in range_constexpr((rope_total + 255) // 256):
                    idx_r = i * 256 + tid
                    if idx_r < rope_total:
                        r_h = idx_r // D_ROPE
                        r_c = idx_r % D_ROPE
                        fx.ptr_store(zero_bf, dq_tok + fx.Int64(r_h * D_QK + D_V + r_c))

    @fx.struct
    class DKVShared:
        q_lds: fx.Array[fx.BFloat16, H * D_V, 16]  # 64 KB
        do_lds: fx.Array[fx.BFloat16, H * D_V, 16]  # 64 KB
        epi_lds: fx.Array[fx.BFloat16, 8 * 16 * 64, 16]  # 16 KB
        dsp_lds: fx.Array[fx.BFloat16, 2 * 64 * 64, 16]  # 16 KB -> exact 160 KB

    @flyc.kernel(known_block_size=[512, 1, 1])
    def _bwd_dkv_interm_kernel(
        Q: fx.Tensor,
        dO: fx.Tensor,
        TopK: fx.Tensor,
        dS_in: fx.Tensor,
        P_in: fx.Tensor,
        Interm: fx.Tensor,
        t_start: fx.Int32,
        K_len: fx.Int32,
    ):
        v8bf_ty = Vec.make_type(8, fx.BFloat16)

        lds = fx.SharedAllocator().allocate(DKVShared).peek()
        q_lds_ptr = lds.q_lds.ptr
        do_lds_ptr = lds.do_lds.ptr
        epi_lds_ptr = lds.epi_lds.ptr
        dsp_lds_ptr = lds.dsp_lds.ptr

        tid = fx.Int32(gpu.thread_idx.x)
        local_t = fx.Int32(gpu.block_idx.x)
        tok64 = fx.Int64(t_start + local_t)

        wave = tid // 64
        lane = tid % 64
        lane_row = lane % 16
        lane_grp = lane // 16

        q_tok = fx.get_iter(Q) + tok64 * (H * D_QK)
        do_tok = fx.get_iter(dO) + tok64 * (H * D_V)
        topk_tok = fx.get_iter(TopK) + tok64 * fx.Int64(K_len)
        ds_tok = fx.get_iter(dS_in) + fx.Int64(local_t) * fx.Int64(K_len) * H
        p_tok = fx.get_iter(P_in) + fx.Int64(local_t) * fx.Int64(K_len) * H
        interm_tok = fx.get_iter(Interm) + fx.Int64(local_t) * fx.Int64(K_len) * D_V

        qvs = [None] * 8
        dovs = [None] * 8
        for r_step in range_constexpr(8):
            h_row = r_step * 8 + wave
            qvs[r_step] = fx.ptr_load(q_tok + fx.Int64(h_row * D_QK + lane * 8), result_type=v8bf_ty)
            dovs[r_step] = fx.ptr_load(do_tok + fx.Int64(h_row * D_V + lane * 8), result_type=v8bf_ty)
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

        wave_epi = epi_lds_ptr + wave * (16 * 64)
        epi_r_in_8 = lane // 8
        epi_c_in_64 = (lane % 8) * 8
        epi_swz_w = lane_grp * 16

        zero_v4f = fx.full(4, 0.0, fx.Float32)
        zero_v8bf = fx.full(8, 0.0, fx.BFloat16)

        r0_base = lane_grp * 8 + (lane_row // 4)
        r1_base = r0_base + 4
        swz0 = ((r0_base & 3) * 16) ^ (((r0_base >> 3) & 1) * 64) ^ (((r0_base >> 4) & 1) * 8)
        swz1 = swz0 ^ 64

        kl_ld = wave * 8 + (lane // 8)
        hc_ld = (lane % 8) * 8
        dsp_w_off = kl_ld * 64 + (hc_ld ^ (((kl_ld >> 1) & 7) * 8))
        dsp_r_swz = ((lane_row >> 1) & 7) * 8
        dsp_r0_c = (lane_grp * 8) ^ dsp_r_swz
        dsp_r1_c = (32 + lane_grp * 8) ^ dsp_r_swz

        num_k64 = (K_len + 63) // 64
        p_chk_val = fx.Int32(-1)
        if lane < K_len:
            p_chk_val = fx.ptr_load(topk_tok + fx.Int64(lane))
        vm0 = fx.Int64(rocdl.ballot(T.i64, fx.Boolean(p_chk_val >= 0).ir_value()))
        dsv0 = zero_v8bf
        pv0 = zero_v8bf
        if vm0 != fx.Int64(0):
            if kl_ld < K_len:
                off0 = fx.Int64(kl_ld * H + hc_ld)
                dsv0 = fx.ptr_load(ds_tok + off0, result_type=v8bf_ty)
                pv0 = fx.ptr_load(p_tok + off0, result_type=v8bf_ty)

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
                nk_val = fx.Int32(-1)
                if next_base + lane < K_len:
                    nk_val = fx.ptr_load(topk_tok + fx.Int64(next_base + lane))
                gpu.barrier()

                dkv_acc = [[zero_v4f for _ in range_constexpr(4)] for _ in range_constexpr(4)]

                def _load_dkv_tr(base_ptr, d_blk, h_off=0):
                    col_raw = wave * 64 + d_blk * 16 + tr_c_lane
                    s0_v = fx.make_view(base_ptr + (r0_base * D_V + (col_raw ^ swz0) + h_off), tr_layout)
                    d0_v = fx.make_rmem_tensor(tr_layout, fx.BFloat16)
                    fx.copy(tr_atom, s0_v, d0_v)
                    s1_v = fx.make_view(base_ptr + (r1_base * D_V + (col_raw ^ swz1) + h_off), tr_layout)
                    d1_v = fx.make_rmem_tensor(tr_layout, fx.BFloat16)
                    fx.copy(tr_atom, s1_v, d1_v)
                    return Vec(d0_v.load()).shuffle(Vec(d1_v.load()), list(range(8)))

                # Interleaved 2-stage software-pipelined Q/dO tr16 (hides 100% of tr16 latency behind 4 MFMAs)
                ds0 = [
                    fx.ptr_load(dsp_lds_ptr + ((kb * 16 + lane_row) * 64 + dsp_r0_c), result_type=v8bf_ty)
                    for kb in range_constexpr(4)
                ]
                p0 = [
                    fx.ptr_load(
                        dsp_lds_ptr + (4096 + (kb * 16 + lane_row) * 64 + dsp_r0_c), result_type=v8bf_ty
                    )
                    for kb in range_constexpr(4)
                ]
                q_frag = _load_dkv_tr(q_lds_ptr, 0, 0)
                for d_blk in range_constexpr(4):
                    do_frag = _load_dkv_tr(do_lds_ptr, d_blk, 0)
                    for kb in range_constexpr(4):
                        dkv_acc[kb][d_blk] = fx.Vector(
                            rocdl.mfma_f32_16x16x32_bf16(
                                T.vec(4, T.f32), [ds0[kb], q_frag, dkv_acc[kb][d_blk]]
                            )
                        )
                    if const_expr(d_blk < 3):
                        q_frag = _load_dkv_tr(q_lds_ptr, d_blk + 1, 0)
                    for kb in range_constexpr(4):
                        dkv_acc[kb][d_blk] = fx.Vector(
                            rocdl.mfma_f32_16x16x32_bf16(
                                T.vec(4, T.f32), [p0[kb], do_frag, dkv_acc[kb][d_blk]]
                            )
                        )

                if next_kt < num_k64:
                    nvm = fx.Int64(rocdl.ballot(T.i64, fx.Boolean(nk_val >= 0).ir_value()))
                    if nvm != fx.Int64(0):
                        if next_base + kl_ld < K_len:
                            noff = fx.Int64((next_base + kl_ld) * H + hc_ld)
                            ndsv = fx.ptr_load(ds_tok + noff, result_type=v8bf_ty)
                            npv = fx.ptr_load(p_tok + noff, result_type=v8bf_ty)

                ds1 = [
                    fx.ptr_load(dsp_lds_ptr + ((kb * 16 + lane_row) * 64 + dsp_r1_c), result_type=v8bf_ty)
                    for kb in range_constexpr(4)
                ]
                p1 = [
                    fx.ptr_load(
                        dsp_lds_ptr + (4096 + (kb * 16 + lane_row) * 64 + dsp_r1_c), result_type=v8bf_ty
                    )
                    for kb in range_constexpr(4)
                ]
                h_off = 32 * D_V
                q_frag = _load_dkv_tr(q_lds_ptr, 0, h_off)
                for d_blk in range_constexpr(4):
                    do_frag = _load_dkv_tr(do_lds_ptr, d_blk, h_off)
                    for kb in range_constexpr(4):
                        dkv_acc[kb][d_blk] = fx.Vector(
                            rocdl.mfma_f32_16x16x32_bf16(
                                T.vec(4, T.f32), [ds1[kb], q_frag, dkv_acc[kb][d_blk]]
                            )
                        )
                    if const_expr(d_blk < 3):
                        q_frag = _load_dkv_tr(q_lds_ptr, d_blk + 1, h_off)
                    for kb in range_constexpr(4):
                        dkv_acc[kb][d_blk] = fx.Vector(
                            rocdl.mfma_f32_16x16x32_bf16(
                                T.vec(4, T.f32), [p1[kb], do_frag, dkv_acc[kb][d_blk]]
                            )
                        )

                gpu.barrier()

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
                        if full_t | (k_slot < K_len):
                            fx.generic_store(
                                interm_tok + fx.Int64(k_slot * D_V + wave * 64 + epi_c_in_64),
                                v8,
                                nontemporal=True,
                            )
            else:
                if next_kt < num_k64:
                    nk_val = fx.Int32(-1)
                    if next_base + lane < K_len:
                        nk_val = fx.ptr_load(topk_tok + fx.Int64(next_base + lane))
                    nvm = fx.Int64(rocdl.ballot(T.i64, fx.Boolean(nk_val >= 0).ir_value()))
                    if nvm != fx.Int64(0):
                        if next_base + kl_ld < K_len:
                            noff = fx.Int64((next_base + kl_ld) * H + hc_ld)
                            ndsv = fx.ptr_load(ds_tok + noff, result_type=v8bf_ty)
                            npv = fx.ptr_load(p_tok + noff, result_type=v8bf_ty)

            _dkv_end = yield [nvm, ndsv, npv]

    @fx.struct
    class FusedShared:
        k0_lds: fx.Array[fx.BFloat16, 64 * D_V, 16]  # 64 KB: Phase-0 Q, K[64,512], interm Q, epilogue dQ
        do_lds: fx.Array[fx.BFloat16, 64 * D_V, 16]  # 64 KB: permanent 3-bit XOR-swizzled dO[64,512]
        dsp_lds: fx.Array[fx.BFloat16, 2 * 64 * 64, 16]  # 16 KB: dS[64,64] + P[64,64]
        epi_lds: fx.Array[
            fx.BFloat16, 4 * 16 * 64, 16
        ]  #  8 KB: 4 waves x [16,64] Interm NT-store staging (total 152 KB)

    @flyc.kernel(known_block_size=[256, 1, 1])
    def _bwd_fused_v2_kernel(
        Q: fx.Tensor,
        KV: fx.Tensor,
        O: fx.Tensor,
        dO: fx.Tensor,
        TopK: fx.Tensor,
        LSE: fx.Tensor,
        Delta: fx.Tensor,
        dQ: fx.Tensor,
        Interm: fx.Tensor,
        t_start: fx.Int32,
        K_len: fx.Int32,
        scale: fx.Float32,
        fill_empty: fx.Int32,
    ):
        """4-wave (1 wave/SIMD = 512 vec regs/wave, 152 KB LDS, 0 spills) B_K=64 fused dQ + dKV_interm kernel.

        Eliminates all P/dS HBM traffic and the second Q/dO HBM read:
        - do_lds (64 KB) holds 3-bit XOR-swizzled dO permanently.
        - Register-only shuffle_xor Phase-0 delta reduction + depth-2 PV tr16 + pipelined Interm tr16.
        """
        v8bf_ty = Vec.make_type(8, fx.BFloat16)

        lds = fx.SharedAllocator().allocate(FusedShared).peek()
        k0_ptr = lds.k0_lds.ptr
        do_lds_ptr = lds.do_lds.ptr
        ds_lds_ptr = lds.dsp_lds.ptr
        p_lds_ptr = lds.dsp_lds.ptr + 64 * 64
        epi_lds_ptr = lds.epi_lds.ptr

        tid = fx.Int32(gpu.thread_idx.x)
        local_t = fx.Int32(gpu.block_idx.x)
        tok64 = fx.Int64(t_start + local_t)

        wave = tid // 64
        lane = tid % 64
        lane_row = lane % 16
        lane_grp = lane // 16

        q_tok = fx.get_iter(Q) + tok64 * (H * D_QK)
        o_tok = fx.get_iter(O) + tok64 * (H * D_V)
        do_tok = fx.get_iter(dO) + tok64 * (H * D_V)
        dq_tok = fx.get_iter(dQ) + tok64 * (H * D_QK)
        topk_tok = fx.get_iter(TopK) + tok64 * fx.Int64(K_len)
        lse_tok = fx.get_iter(LSE) + tok64 * H
        delta_tok = fx.get_iter(Delta) + tok64 * H
        kv_base = fx.get_iter(KV)
        interm_tok = fx.get_iter(Interm) + fx.Int64(local_t) * fx.Int64(K_len) * D_V

        zero_f = fx.Float32(0.0)
        zero_v4f = fx.full(4, 0.0, fx.Float32)
        zero_v8bf = fx.full(8, 0.0, fx.BFloat16)
        c_log2e = fx.Float32(_LOG2E)
        lse_floor = fx.Float32(-3.0e38)

        # Phase 0: 2x8 burst coalesced load of Q, dO, NT O; register-only shuffle_xor delta reduction
        delta_h = zero_f
        for r2 in range(0, 2):
            r_base = fx.Int32(r2) * 8
            qvs = [None] * 8
            dovs = [None] * 8
            ovs = [None] * 8
            for ru in range_constexpr(8):
                h_row = wave * 16 + r_base + ru
                qvs[ru] = fx.generic_load(
                    q_tok + fx.Int64(h_row * D_QK + lane * 8), dtype=fx.BFloat16, count=8, nontemporal=True
                )
                dovs[ru] = fx.generic_load(
                    do_tok + fx.Int64(h_row * D_V + lane * 8), dtype=fx.BFloat16, count=8, nontemporal=True
                )
                ovs[ru] = fx.generic_load(
                    o_tok + fx.Int64(h_row * D_V + lane * 8), dtype=fx.BFloat16, count=8, nontemporal=True
                )
            for ru in range_constexpr(8):
                h_row = wave * 16 + r_base + ru
                swz_h = (
                    ((h_row & 3) * 16) ^ ((((h_row >> 2) ^ (h_row >> 3)) & 1) * 64) ^ (((h_row >> 4) & 1) * 8)
                )
                swz_col = (lane * 8) ^ swz_h
                fx.ptr_store(qvs[ru], k0_ptr + (h_row * D_V + swz_col))
                fx.ptr_store(dovs[ru], do_lds_ptr + (h_row * D_V + swz_col))
                p_sum = zero_f
                for i in range_constexpr(8):
                    p_sum = p_sum + ovs[ru][i].to(fx.Float32) * dovs[ru][i].to(fx.Float32)
                for xor_s in range_constexpr(6):
                    p_sum = p_sum + fx.gpu.shuffle_xor(p_sum, 32 >> xor_s, 64)
                delta_h = (lane_row == (r_base + ru)).select(p_sum, delta_h)
                if lane == 0:
                    fx.ptr_store(p_sum, delta_tok + fx.Int64(h_row))

        k_chk0 = fx.Int32(-1)
        if lane < K_len:
            k_chk0 = fx.ptr_load(topk_tok + fx.Int64(lane))

        h_own = wave * 16 + lane_row
        lse_raw = fx.ptr_load(lse_tok + fx.Int64(h_own))
        lse_h = (lse_raw > lse_floor).select(lse_raw, lse_floor)
        swz3_own = ((h_own & 3) * 16) ^ ((((h_own >> 2) ^ (h_own >> 3)) & 1) * 64) ^ (((h_own >> 4) & 1) * 8)
        q_reg = [None] * 16
        do_reg = [None] * 16
        for ds_i in range_constexpr(16):
            d0 = ds_i * 32 + lane_grp * 8
            col_swz = d0 ^ swz3_own
            q_reg[ds_i] = fx.ptr_load(k0_ptr + (h_own * D_V + col_swz), result_type=v8bf_ty)
            do_reg[ds_i] = fx.ptr_load(do_lds_ptr + (h_own * D_V + col_swz), result_type=v8bf_ty)

        gpu.barrier()

        num_k64 = (K_len + 63) // 64
        k_r0 = (lane_row // 4) * 8 + (lane_row % 4)
        swz_k0 = ((k_r0 & 3) * 16) ^ (((k_r0 >> 3) & 1) * 64) ^ (((k_r0 >> 4) & 1) * 8)
        s_off0 = [k_r0 * D_V + ((s * 32 + lane_grp * 8) ^ swz_k0) for s in range_constexpr(4)]

        tr_atom = fx.make_copy_atom(rocdl.cdna4.LDSReadTrans16_64b(), fx.BFloat16)
        tr_layout = fx.make_layout(4, 1)
        tr_r0 = lane_grp * 8 + (lane_row // 4)
        tr_r1 = tr_r0 + 4
        tr_swz0 = ((tr_r0 & 3) * 16) ^ (((tr_r0 >> 3) & 1) * 64) ^ (((tr_r0 >> 4) & 1) * 8)
        tr_swz1 = tr_swz0 ^ 64
        tr_c_lane = (lane_row % 4) * 4
        dq_off0 = [tr_r0 * D_V + ((d * 16 + tr_c_lane) ^ tr_swz0) for d in range_constexpr(8)]

        scale_log2e = scale * c_log2e
        neg_lse_log2e = (zero_f - lse_h) * c_log2e
        neg_scale_delta = (zero_f - scale) * delta_h
        swz_l0 = (lane * 8) ^ ((wave & 3) * 16)
        lane_k_off = fx.Int64(lane * 8)

        dsp_r_swz = ((lane_row >> 1) & 7) * 8
        dsp_r0_c = (lane_grp * 8) ^ dsp_r_swz
        dsp_r1_c = (32 + lane_grp * 8) ^ dsp_r_swz
        wave_epi = epi_lds_ptr + wave * (16 * 64)
        epi_r_in_8 = lane // 8
        epi_c_in_64 = (lane % 8) * 8
        epi_swz_w = lane_grp * 16

        dq_init = [zero_v4f for _ in range_constexpr(32)] + [k_chk0]
        for kt, st in range(0, num_k64, 1, init=dq_init):
            dq_acc = [st[i] for i in range_constexpr(32)]
            k_chk_val = fx.Int32(st[32])
            tile_start = fx.Int32(kt) * 64
            next_start = tile_start + 64
            vmask = fx.Int64(rocdl.ballot(T.i64, fx.Boolean(k_chk_val >= 0).ir_value()))

            nk_chk = fx.Int32(-1)
            nk_slot = next_start + lane
            if nk_slot < K_len:
                nk_chk = fx.ptr_load(topk_tok + fx.Int64(nk_slot))

            # A tile whose slots are all -1 stores zeros when it runs. The closed-form dKV kernels read
            # every slot without reading topk_indices, so their callers set fill_empty.
            if (vmask != fx.Int64(0)) | (fill_empty != 0):
                full_tile = next_start <= K_len

                # 1. 1x16 burst K-load into k0_ptr
                krs = [
                    fx.Int32(rocdl.readlane(T.i32, k_chk_val, r_step * 4 + wave))
                    for r_step in range_constexpr(16)
                ]
                kvs = [
                    fx.ptr_load(
                        kv_base
                        + fx.Int64((krs[r_step] >= 0).select(krs[r_step], fx.Int32(0))) * D_QK
                        + lane_k_off,
                        result_type=v8bf_ty,
                    )
                    for r_step in range_constexpr(16)
                ]
                for r_step in range_constexpr(16):
                    lk = r_step * 4 + wave
                    swz_xor = ((((lk >> 2) ^ (lk >> 3)) & 1) * 64) ^ (((lk >> 4) & 1) * 8)
                    dst_k = k0_ptr + (lk * D_V + (swz_l0 ^ swz_xor))
                    if krs[r_step] >= 0:
                        fx.ptr_store(kvs[r_step], dst_k)
                    else:
                        fx.ptr_store(zero_v8bf, dst_k)
                gpu.barrier()

                # 2. Per k32 half: S, dP -> softmax -> dS/P into dsp_lds -> dQ += dS @ K
                for kh in range_constexpr(2):
                    s0, dp0 = zero_v4f, zero_v4f
                    s1, dp1 = zero_v4f, zero_v4f
                    k_off_kh = kh * 32 * D_V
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
                        qv = q_reg[d_step]
                        dov = do_reg[d_step]
                        s0 = fx.Vector(rocdl.mfma_f32_16x16x32_bf16(T.vec(4, T.f32), [kv0_c, qv, s0]))
                        dp0 = fx.Vector(rocdl.mfma_f32_16x16x32_bf16(T.vec(4, T.f32), [kv0_c, dov, dp0]))
                        s1 = fx.Vector(rocdl.mfma_f32_16x16x32_bf16(T.vec(4, T.f32), [kv1_c, qv, s1]))
                        dp1 = fx.Vector(rocdl.mfma_f32_16x16x32_bf16(T.vec(4, T.f32), [kv1_c, dov, dp1]))
                        if const_expr(d_step < 15):
                            kv0_c = kv0_n
                            kv1_c = kv1_n

                    vm32 = fx.Int32(vmask) if kh == 0 else fx.Int32(vmask >> fx.Int64(32))
                    vm8 = vm32 >> (lane_grp * 8)
                    ds_elems = [None] * 8
                    for e in range_constexpr(4):
                        kl0 = kh * 32 + lane_grp * 8 + e
                        v0_b = (vm8 & (1 << e)) != 0
                        p0_v = v0_b.select(
                            fx.Float32(rocdl.exp2(T.f32, (s0[e] * scale_log2e + neg_lse_log2e).ir_value())),
                            zero_f,
                        )
                        ds0_bf = (p0_v * (dp0[e] * scale + neg_scale_delta)).to(fx.BFloat16)
                        ds_elems[e] = ds0_bf
                        h_swz0 = h_own ^ (((kl0 >> 1) & 7) * 8)
                        fx.ptr_store(ds0_bf, ds_lds_ptr + (kl0 * 64 + h_swz0))
                        fx.ptr_store(p0_v.to(fx.BFloat16), p_lds_ptr + (kl0 * 64 + h_swz0))

                        kl1 = kl0 + 4
                        v1_b = (vm8 & (1 << (4 + e))) != 0
                        p1_v = v1_b.select(
                            fx.Float32(rocdl.exp2(T.f32, (s1[e] * scale_log2e + neg_lse_log2e).ir_value())),
                            zero_f,
                        )
                        ds1_bf = (p1_v * (dp1[e] * scale + neg_scale_delta)).to(fx.BFloat16)
                        ds_elems[4 + e] = ds1_bf
                        h_swz1 = h_own ^ (((kl1 >> 1) & 7) * 8)
                        fx.ptr_store(ds1_bf, ds_lds_ptr + (kl1 * 64 + h_swz1))
                        fx.ptr_store(p1_v.to(fx.BFloat16), p_lds_ptr + (kl1 * 64 + h_swz1))

                    ds_a = Vec.from_elements(ds_elems, fx.BFloat16)

                    # Depth-2 software-pipelined ds_read_b64_tr_b16 (hides ~30-cycle tr16 latency behind 2 MFMAs)
                    def _load_k_tr(d_idx, k_off_kh=k_off_kh):
                        col_hi_off = (d_idx // 8) * 128 + k_off_kh
                        s0_v = fx.make_view(k0_ptr + (dq_off0[d_idx % 8] + col_hi_off), tr_layout)
                        d0_v = fx.make_rmem_tensor(tr_layout, fx.BFloat16)
                        fx.copy(tr_atom, s0_v, d0_v)
                        s1_v = fx.make_view(
                            k0_ptr + (dq_off0[(d_idx % 8) ^ 4] + (4 * D_V + col_hi_off)), tr_layout
                        )
                        d1_v = fx.make_rmem_tensor(tr_layout, fx.BFloat16)
                        fx.copy(tr_atom, s1_v, d1_v)
                        return Vec(d0_v.load()).shuffle(Vec(d1_v.load()), list(range(8)))

                    b_cur = _load_k_tr(0)
                    b_nxt1 = _load_k_tr(1)
                    for d_blk in range_constexpr(32):
                        if const_expr(d_blk < 30):
                            b_nxt2 = _load_k_tr(d_blk + 2)
                        dq_acc[d_blk] = fx.Vector(
                            rocdl.mfma_f32_16x16x32_bf16(T.vec(4, T.f32), [ds_a, b_cur, dq_acc[d_blk]])
                        )
                        if const_expr(d_blk < 31):
                            b_cur = b_nxt1
                        if const_expr(d_blk < 30):
                            b_nxt1 = b_nxt2

                # 3. Stage register-resident q_reg into k0_ptr (do_lds already permanent)
                gpu.barrier()
                for ds_i in range_constexpr(16):
                    d0 = ds_i * 32 + lane_grp * 8
                    fx.ptr_store(q_reg[ds_i], k0_ptr + (h_own * D_V + (d0 ^ swz3_own)))
                gpu.barrier()

                # 4. Interm[64, 512] = dS^T @ Q + P^T @ dO (2 x 64-dim halves/wave), pipelined tr16
                for dh in range_constexpr(2):
                    d_wave_base = wave * 128 + dh * 64
                    dkv_acc = [[zero_v4f for _ in range_constexpr(4)] for _ in range_constexpr(4)]

                    def _load_tr(base_ptr, d_blk, h_off=0, d_wave_base=d_wave_base):
                        col_raw = d_wave_base + d_blk * 16 + tr_c_lane
                        s0_v = fx.make_view(base_ptr + (tr_r0 * D_V + (col_raw ^ tr_swz0) + h_off), tr_layout)
                        d0_v = fx.make_rmem_tensor(tr_layout, fx.BFloat16)
                        fx.copy(tr_atom, s0_v, d0_v)
                        s1_v = fx.make_view(base_ptr + (tr_r1 * D_V + (col_raw ^ tr_swz1) + h_off), tr_layout)
                        d1_v = fx.make_rmem_tensor(tr_layout, fx.BFloat16)
                        fx.copy(tr_atom, s1_v, d1_v)
                        return Vec(d0_v.load()).shuffle(Vec(d1_v.load()), list(range(8)))

                    # h_step = 0: interleaved 2-stage Q/dO tr16 pipelining
                    ds0 = [
                        fx.ptr_load(ds_lds_ptr + ((kb * 16 + lane_row) * 64 + dsp_r0_c), result_type=v8bf_ty)
                        for kb in range_constexpr(4)
                    ]
                    p0 = [
                        fx.ptr_load(p_lds_ptr + ((kb * 16 + lane_row) * 64 + dsp_r0_c), result_type=v8bf_ty)
                        for kb in range_constexpr(4)
                    ]
                    qf_c = _load_tr(k0_ptr, 0, 0)
                    for d_blk in range_constexpr(4):
                        dof_c = _load_tr(do_lds_ptr, d_blk, 0)
                        for kb in range_constexpr(4):
                            dkv_acc[kb][d_blk] = fx.Vector(
                                rocdl.mfma_f32_16x16x32_bf16(
                                    T.vec(4, T.f32), [ds0[kb], qf_c, dkv_acc[kb][d_blk]]
                                )
                            )
                        if const_expr(d_blk < 3):
                            qf_c = _load_tr(k0_ptr, d_blk + 1, 0)
                        for kb in range_constexpr(4):
                            dkv_acc[kb][d_blk] = fx.Vector(
                                rocdl.mfma_f32_16x16x32_bf16(
                                    T.vec(4, T.f32), [p0[kb], dof_c, dkv_acc[kb][d_blk]]
                                )
                            )

                    # h_step = 1
                    h_off = 32 * D_V
                    ds1 = [
                        fx.ptr_load(ds_lds_ptr + ((kb * 16 + lane_row) * 64 + dsp_r1_c), result_type=v8bf_ty)
                        for kb in range_constexpr(4)
                    ]
                    p1 = [
                        fx.ptr_load(p_lds_ptr + ((kb * 16 + lane_row) * 64 + dsp_r1_c), result_type=v8bf_ty)
                        for kb in range_constexpr(4)
                    ]
                    qf_c = _load_tr(k0_ptr, 0, h_off)
                    for d_blk in range_constexpr(4):
                        dof_c = _load_tr(do_lds_ptr, d_blk, h_off)
                        for kb in range_constexpr(4):
                            dkv_acc[kb][d_blk] = fx.Vector(
                                rocdl.mfma_f32_16x16x32_bf16(
                                    T.vec(4, T.f32), [ds1[kb], qf_c, dkv_acc[kb][d_blk]]
                                )
                            )
                        if const_expr(d_blk < 3):
                            qf_c = _load_tr(k0_ptr, d_blk + 1, h_off)
                        for kb in range_constexpr(4):
                            dkv_acc[kb][d_blk] = fx.Vector(
                                rocdl.mfma_f32_16x16x32_bf16(
                                    T.vec(4, T.f32), [p1[kb], dof_c, dkv_acc[kb][d_blk]]
                                )
                            )

                    if const_expr(dh == 1):
                        gpu.barrier()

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
                            k_slot = tile_start + kb * 16 + k_local
                            if full_tile | (k_slot < K_len):
                                fx.generic_store(
                                    interm_tok + fx.Int64(k_slot * D_V + d_wave_base + epi_c_in_64),
                                    v8,
                                    nontemporal=True,
                                )

            final_st = yield dq_acc + [nk_chk]

        # Epilogue: bank-conflict-free swizzled wave-private dQ staging -> 128B full-line NT stores
        wave_dq_epi = k0_ptr + wave * (16 * D_V)
        dq_epi_swz = lane_grp * 16
        for d_sub in range_constexpr(32):
            v = final_st[d_sub]
            d_col_swz = (d_sub * 16 + lane_row) ^ dq_epi_swz
            for e in range_constexpr(4):
                h_local = lane_grp * 4 + e
                fx.ptr_store(v[e].to(fx.BFloat16), wave_dq_epi + (h_local * D_V + d_col_swz))
        for r_step in range_constexpr(16):
            r_col_swz = (lane * 8) ^ (((r_step >> 2) & 3) * 16)
            v8 = fx.ptr_load(wave_dq_epi + (r_step * D_V + r_col_swz), result_type=v8bf_ty)
            fx.generic_store(dq_tok + fx.Int64((wave * 16 + r_step) * D_QK + lane * 8), v8, nontemporal=True)

        if const_expr(D_ROPE > 0):
            if const_expr(D_ROPE == 64):
                for r_step in range_constexpr(2):
                    r_h = (r_step * 256 + tid) // 8
                    r_c = (tid % 8) * 8
                    fx.generic_store(dq_tok + fx.Int64(r_h * D_QK + D_V + r_c), zero_v8bf, nontemporal=True)
            else:
                zero_bf = fx.BFloat16(0.0)
                rope_total = H * D_ROPE
                for i in range_constexpr((rope_total + 255) // 256):
                    idx_r = i * 256 + tid
                    if idx_r < rope_total:
                        r_h = idx_r // D_ROPE
                        r_c = idx_r % D_ROPE
                        fx.ptr_store(zero_bf, dq_tok + fx.Int64(r_h * D_QK + D_V + r_c))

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
        scale: fx.Float32,
        fill_empty: fx.Int32,
        stream: fx.Stream = fx.Stream(None),  # noqa: B008
    ):
        _bwd_dq_ds_p_kernel(
            Q, KV, O, dO, TopK, LSE, Delta, dQ, dS_out, P_out, t_start, K_len, scale, fill_empty
        ).launch(grid=(t_chunk, 1, 1), block=(256, 1, 1), stream=stream)

    @flyc.jit
    def launch_fused(
        Q: fx.Tensor,
        KV: fx.Tensor,
        O: fx.Tensor,
        dO: fx.Tensor,
        TopK: fx.Tensor,
        LSE: fx.Tensor,
        Delta: fx.Tensor,
        dQ: fx.Tensor,
        Interm: fx.Tensor,
        t_start: fx.Int32,
        t_chunk: fx.Int32,
        K_len: fx.Int32,
        scale: fx.Float32,
        fill_empty: fx.Int32,
        stream: fx.Stream = fx.Stream(None),  # noqa: B008
    ):
        _bwd_fused_v2_kernel(
            Q, KV, O, dO, TopK, LSE, Delta, dQ, Interm, t_start, K_len, scale, fill_empty
        ).launch(grid=(t_chunk, 1, 1), block=(256, 1, 1), stream=stream)

    @flyc.jit
    def launch_dkv(
        Q: fx.Tensor,
        dO: fx.Tensor,
        TopK: fx.Tensor,
        dS_in: fx.Tensor,
        P_in: fx.Tensor,
        Interm: fx.Tensor,
        t_start: fx.Int32,
        t_chunk: fx.Int32,
        K_len: fx.Int32,
        stream: fx.Stream = fx.Stream(None),  # noqa: B008
    ):
        _bwd_dkv_interm_kernel(Q, dO, TopK, dS_in, P_in, Interm, t_start, K_len).launch(
            grid=(t_chunk, 1, 1), block=(512, 1, 1), stream=stream
        )

    return launch_dq, launch_fused, launch_dkv
