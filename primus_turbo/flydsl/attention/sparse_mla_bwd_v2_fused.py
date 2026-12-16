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

from primus_turbo.flydsl.utils import buffer_ops

_LOG2E = 1.4426950408889634
_QDO_AUX = 3  # Q/dO/O stream cache policy: sc0 + non-temporal (keep the shared KV latent in L2)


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

        # Phase 0: 2x8 burst coalesced wave-private load of Q and dO into k0/k1, transpose to
        # q_reg/do_reg, then stage O into the freed k1 and compute delta in the transposed layout
        # (2 register-only shuffle_xor steps instead of a 6-step ds_swizzle cascade).
        for r2 in range_constexpr(2):
            r_base = r2 * 8
            qvs = [None] * 8
            dovs = [None] * 8
            for ru in range_constexpr(8):
                h_row = wave * 16 + r_base + ru
                qvs[ru] = fx.generic_load(
                    q_tok + fx.Int64(h_row * D_QK + lane * 8), dtype=fx.BFloat16, count=8, nontemporal=True
                )
                dovs[ru] = fx.generic_load(
                    do_tok + fx.Int64(h_row * D_V + lane * 8), dtype=fx.BFloat16, count=8, nontemporal=True
                )
            for ru in range_constexpr(8):
                h_row = wave * 16 + r_base + ru
                swz_col = (lane * 8) ^ ((h_row & 15) * 8)
                fx.ptr_store(qvs[ru], k0_ptr + (h_row * D_V + swz_col))
                fx.ptr_store(dovs[ru], k1_ptr + (h_row * D_V + swz_col))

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
        # k1 is free now: stage O there in the coalesced wave layout (also used by the epilogue
        # pdp correction) and reduce delta in the do_reg layout.
        for r2 in range_constexpr(2):
            r_base = r2 * 8
            ovs = [None] * 8
            for ru in range_constexpr(8):
                h_row = wave * 16 + r_base + ru
                ovs[ru] = fx.generic_load(
                    o_tok + fx.Int64(h_row * D_V + lane * 8), dtype=fx.BFloat16, count=8, nontemporal=True
                )
            for ru in range_constexpr(8):
                h_row = wave * 16 + r_base + ru
                swz_col = (lane * 8) ^ ((h_row & 15) * 8)
                fx.ptr_store(ovs[ru], k1_ptr + (h_row * D_V + swz_col))
        gpu.barrier()
        p_sum = zero_f
        for ds_i in range_constexpr(16):
            d0 = ds_i * 32 + lane_grp * 8
            ov = fx.ptr_load(k1_ptr + (h_own * D_V + (d0 ^ swz_h_own)), result_type=v8bf_ty)
            for i in range_constexpr(8):
                p_sum = p_sum + ov[i].to(fx.Float32) * do_reg[ds_i][i].to(fx.Float32)
        p_sum = p_sum + fx.gpu.shuffle_xor(p_sum, 16, 64)
        p_sum = p_sum + fx.gpu.shuffle_xor(p_sum, 32, 64)
        delta_h = p_sum
        if lane_grp == 0:
            fx.ptr_store(p_sum, delta_tok + fx.Int64(h_own))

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
        gpu.barrier()  # epi_lds (corr staging below) may still be read by a wave in the last tile
        wave_dq_epi = k0_ptr + wave * (16 * D_V)
        dq_epi_swz = lane_grp * 16
        for d_sub in range_constexpr(32):
            v = final_st[d_sub]
            d_col_swz = (d_sub * 16 + lane_row) ^ dq_epi_swz
            for e in range_constexpr(4):
                h_local = lane_grp * 4 + e
                fx.ptr_store(v[e].to(fx.BFloat16), wave_dq_epi + (h_local * D_V + d_col_swz))
        # delta = rowsum(o * dO) carries the bf16 rounding of o. sum_k P_k dp_k is the same sum in fp32. Their
        # difference times sum_k P_k K_k, which is o, is the error that delta leaves in dQ. o is staged in
        # k1_lds (phase 0) rather than kept in 64 VGPRs across the k-tile loop.
        pdp_h = fx.Float32(final_st[32])
        pdp_h = pdp_h + fx.gpu.shuffle_xor(pdp_h, 16, 64)
        pdp_h = pdp_h + fx.gpu.shuffle_xor(pdp_h, 32, 64)
        corr_lds = p_epi_ptr + wave * 32
        fx.ptr_store(
            Vec.from_elements([zero_f - neg_scale_delta - scale * pdp_h], fx.Float32).bitcast(fx.BFloat16),
            corr_lds + lane_row * 2,
        )
        for r_step in range_constexpr(16):
            r_col_swz = (lane * 8) ^ (((r_step >> 2) & 3) * 16)
            v8 = fx.ptr_load(wave_dq_epi + (r_step * D_V + r_col_swz), result_type=v8bf_ty)
            o8 = fx.ptr_load(
                k1_ptr + ((wave * 16 + r_step) * D_V + ((lane * 8) ^ (r_step * 8))), result_type=v8bf_ty
            )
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
        num_kv: fx.Int32,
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

        dq_tok = fx.get_iter(dQ) + tok64 * (H * D_QK)
        topk_tok = fx.get_iter(TopK) + tok64 * fx.Int64(K_len)
        lse_tok = fx.get_iter(LSE) + tok64 * H
        delta_tok = fx.get_iter(Delta) + tok64 * H
        interm_tok = fx.get_iter(Interm) + fx.Int64(local_t) * fx.Int64(K_len) * D_V

        # Per-token Q/dO/O buffer resources: these rows are read once per token, so they go
        # through the buffer descriptor with the streaming cache policy (keeping KV cached).
        v4i32_ty = Vec.make_type(4, fx.Int32)
        q_tok_bytes = H * D_QK * 2
        d_tok_bytes = H * D_V * 2
        q_rsrc = buffer_ops.create_buffer_resource(
            Q,
            max_size=False,
            num_records_bytes=fx.Int64(q_tok_bytes),
            base_byte_offset=tok64 * fx.Int64(q_tok_bytes),
        )
        do_rsrc = buffer_ops.create_buffer_resource(
            dO,
            max_size=False,
            num_records_bytes=fx.Int64(d_tok_bytes),
            base_byte_offset=tok64 * fx.Int64(d_tok_bytes),
        )
        o_rsrc = buffer_ops.create_buffer_resource(
            O,
            max_size=False,
            num_records_bytes=fx.Int64(d_tok_bytes),
            base_byte_offset=tok64 * fx.Int64(d_tok_bytes),
        )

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
                qvs[ru] = Vec(
                    rocdl.raw_ptr_buffer_load(
                        v4i32_ty, q_rsrc, (h_row * D_QK + lane * 8) * 2, fx.Int32(0), aux=_QDO_AUX
                    )
                ).bitcast(fx.BFloat16)
                dovs[ru] = Vec(
                    rocdl.raw_ptr_buffer_load(
                        v4i32_ty, do_rsrc, (h_row * D_V + lane * 8) * 2, fx.Int32(0), aux=_QDO_AUX
                    )
                ).bitcast(fx.BFloat16)
                ovs[ru] = Vec(
                    rocdl.raw_ptr_buffer_load(
                        v4i32_ty, o_rsrc, (h_row * D_V + lane * 8) * 2, fx.Int32(0), aux=_QDO_AUX
                    )
                ).bitcast(fx.BFloat16)
            p_sums = [None] * 8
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
                p_sums[ru] = p_sum
                delta_h = (lane_row == (r_base + ru)).select(p_sum, delta_h)
            # One exec-guarded store block per r2 half instead of one branch per head: no
            # control-flow edge between the 8 independent shuffle_xor chains, so the
            # scheduler can overlap their ds_swizzle latency and waits.
            if lane == 0:
                for ru in range_constexpr(8):
                    fx.ptr_store(p_sums[ru], delta_tok + fx.Int64(wave * 16 + r_base + ru))

        k_chk0 = fx.Int32(-1)
        if lane < K_len:
            k_chk0 = fx.ptr_load(topk_tok + fx.Int64(lane))
        vmask0 = fx.Int64(rocdl.ballot(T.i64, fx.Boolean(k_chk0 >= 0).ir_value()))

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

        dsp_r_swz = ((lane_row >> 1) & 7) * 8
        dsp_r0_c = (lane_grp * 8) ^ dsp_r_swz
        dsp_r1_c = (32 + lane_grp * 8) ^ dsp_r_swz
        wave_epi = epi_lds_ptr + wave * (16 * 64)
        epi_r_in_8 = lane // 8
        epi_c_in_64 = (lane % 8) * 8

        # K-tile prefetch: async global -> LDS DMA through a bounded buffer resource over the
        # num_kv-row KV tensor. The 16-byte chunk a lane writes is fixed to its lane id, so the
        # 3-bit XOR swizzle the S/dP and dQ readers expect (chunk_lds = chunk_global ^ swz(lk),
        # swz(lk) = ((lk & 3) << 1) ^ ((((lk >> 2) ^ (lk >> 3)) & 1) << 3) ^ ((lk >> 4) & 1)) is
        # applied to the global source column instead. lk = r_step * 4 + wave, so the wave term is
        # loop-invariant and the r_step term is a compile-time constant.
        num_kv_bytes = num_kv * fx.Int32(D_QK * 2)
        kv_rsrc = buffer_ops.create_buffer_resource(KV, max_size=False, num_records_bytes=num_kv_bytes)
        lds_ptr_ty = fx.PointerType.get(fx.Int8.ir_type, fx.AddressSpace.Shared, 16)
        k0_lds_i32 = fx.Int32(fx.ptrtoint(k0_ptr))
        row_bytes_i32 = fx.Int32(D_QK * 2)
        wave_s = fx.Int32(rocdl.readfirstlane(T.i32, wave.ir_value()))
        lane_swz = lane ^ ((wave_s & fx.Int32(3)) << fx.Int32(1))

        def _issue_k_dma(idx_vec):
            # Pre-scale the per-lane slot index once in the vector domain (a negative -1 gives an
            # unsigned byte offset past num_kv_bytes; the hardware zero-fills it and never forms an
            # address from the index), so each of the 16 DMAs only needs a readlane of the finished
            # byte offset instead of a scalar mul/cmp/cselect chain on the issue path.
            soff_lane = (idx_vec >= 0).select(idx_vec * row_bytes_i32, num_kv_bytes)
            for r_step in range_constexpr(16):
                lk = wave_s + r_step * 4
                soff = fx.Int32(rocdl.readlane(T.i32, soff_lane, lk))
                sl = (((r_step ^ (r_step >> 1)) & 1) << 3) ^ ((r_step >> 2) & 1)
                voff = (lane_swz ^ fx.Int32(sl)) << fx.Int32(4)
                dst_p = fx.inttoptr(lds_ptr_ty, k0_lds_i32 + lk * (D_V * 2)).llvm_ptr
                rocdl.raw_ptr_buffer_load_lds(kv_rsrc, dst_p, fx.Int32(16), voff, soff, fx.Int32(0), 1)

        # Prologue: tile 0's K rows (k0_lds is free once Phase 0 has read Q out of it).
        if ((vmask0 != fx.Int64(0)) | (fill_empty != 0)) & (K_len > 0):
            _issue_k_dma(k_chk0)
            rocdl.s_waitcnt(vmcnt=0, lgkmcnt=0)

        dq_init = [zero_v4f for _ in range_constexpr(32)] + [vmask0]
        for kt, st in range(0, num_k64, 1, init=dq_init):
            dq_acc = [st[i] for i in range_constexpr(32)]
            vmask = fx.Int64(st[32])
            tile_start = fx.Int32(kt) * 64
            next_start = tile_start + 64
            # A tile whose slots are all -1 stores zeros when it runs. The closed-form dKV kernels read
            # every slot without reading topk_indices, so their callers set fill_empty.
            will_run = (vmask != fx.Int64(0)) | (fill_empty != 0)
            # 1. This tile's K rows were prefetched into k0_lds at the end of the previous tile (or in
            # the prologue). Counted wait so the 8 dh=1 Interm stores of the previous tile (issued
            # after the DMA) stay in flight; in-order completion guarantees the 16 DMAs landed.
            if will_run:
                rocdl.s_waitcnt(vmcnt=8, lgkmcnt=0)
                rocdl.s_barrier()
            nvmask = fx.Int64(0)

            if will_run:
                full_k = (K_len & fx.Int32(63)) == 0
                idx_next = fx.Int32(-1)
                idx_slot = next_start + lane
                if idx_slot < K_len:
                    idx_next = fx.ptr_load(topk_tok + fx.Int64(idx_slot))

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
                # Next tile's slot mask, computed here (before the dh=0 stores are issued) so the
                # compiler's wait for the topk load only drains ops that are already a third of a
                # tile old instead of the freshly issued dh=1 stores.
                nvmask = fx.Int64(rocdl.ballot(T.i64, fx.Boolean(idx_next >= 0).ir_value()))

                # 4. Interm[64, 512] = dS^T @ Q + P^T @ dO (2 x 64-dim halves/wave).
                # Per-kb loop: the four 16-col tiles of one 16-slot kb are accumulated by 4 groups
                # of 4 independent MFMAs, staged into the wave-private LDS buffer, read back and
                # stored.  The 16 global stores of a tile are thus spread over the 128-MFMA dh
                # stretch (2 stores per 16 MFMAs) instead of issued in two 8-store bursts, and the
                # read-back latency of a kb is hidden behind the next kb's MFMAs (the two v8
                # values stay in registers for one iteration).
                for dh in range_constexpr(2):
                    d_wave_base = wave * 128 + dh * 64
                    h_off1 = 32 * D_V

                    def _load_tr(base_ptr, d_blk, h_off=0, d_wave_base=d_wave_base):
                        col_raw = d_wave_base + d_blk * 16 + tr_c_lane
                        s0_v = fx.make_view(base_ptr + (tr_r0 * D_V + (col_raw ^ tr_swz0) + h_off), tr_layout)
                        d0_v = fx.make_rmem_tensor(tr_layout, fx.BFloat16)
                        fx.copy(tr_atom, s0_v, d0_v)
                        s1_v = fx.make_view(base_ptr + (tr_r1 * D_V + (col_raw ^ tr_swz1) + h_off), tr_layout)
                        d1_v = fx.make_rmem_tensor(tr_layout, fx.BFloat16)
                        fx.copy(tr_atom, s1_v, d1_v)
                        return Vec(d0_v.load()).shuffle(Vec(d1_v.load()), list(range(8)))

                    # Prefetch the first kb's dS/P rows ahead of the Q/dO tr16 burst so the first
                    # MFMA group is not queued behind the 32 tr16 loads.
                    def _ld_dsp(kb):
                        return (
                            fx.ptr_load(
                                ds_lds_ptr + ((kb * 16 + lane_row) * 64 + dsp_r0_c), result_type=v8bf_ty
                            ),
                            fx.ptr_load(
                                p_lds_ptr + ((kb * 16 + lane_row) * 64 + dsp_r0_c), result_type=v8bf_ty
                            ),
                            fx.ptr_load(
                                ds_lds_ptr + ((kb * 16 + lane_row) * 64 + dsp_r1_c), result_type=v8bf_ty
                            ),
                            fx.ptr_load(
                                p_lds_ptr + ((kb * 16 + lane_row) * 64 + dsp_r1_c), result_type=v8bf_ty
                            ),
                        )

                    ds0, p0, ds1, p1 = _ld_dsp(0)
                    # Every Q/dO transpose of this dh is loaded once and kept in registers across
                    # the four kb iterations (32 tr16 instructions per dh, unchanged).
                    qf0 = [_load_tr(k0_ptr, d, 0) for d in range_constexpr(4)]
                    dof0 = [_load_tr(do_lds_ptr, d, 0) for d in range_constexpr(4)]
                    qf1 = [_load_tr(k0_ptr, d, h_off1) for d in range_constexpr(4)]
                    dof1 = [_load_tr(do_lds_ptr, d, h_off1) for d in range_constexpr(4)]

                    if const_expr(dh == 1):
                        # k0_lds (Q) is dead once every wave has its Q transposes in registers:
                        # issue the next tile's K DMA here so it overlaps the whole dh=1 compute.
                        gpu.barrier()
                        if (next_start < K_len) & ((nvmask != fx.Int64(0)) | (fill_empty != 0)):
                            _issue_k_dma(idx_next)

                    def _store_kb_raw(v8_0, v8_1, kb):
                        k0 = tile_start + kb * 16 + epi_r_in_8  # noqa: B023
                        fx.generic_store(
                            interm_tok + fx.Int64(k0 * D_V + d_wave_base + epi_c_in_64),  # noqa: B023
                            v8_0,
                            nontemporal=True,
                        )
                        fx.generic_store(
                            interm_tok + fx.Int64((k0 + 8) * D_V + d_wave_base + epi_c_in_64),  # noqa: B023
                            v8_1,
                            nontemporal=True,
                        )

                    def _store_kb_guarded(v8_0, v8_1, kb):
                        k0 = tile_start + kb * 16 + epi_r_in_8  # noqa: B023
                        if k0 < K_len:
                            fx.generic_store(
                                interm_tok + fx.Int64(k0 * D_V + d_wave_base + epi_c_in_64),  # noqa: B023
                                v8_0,
                                nontemporal=True,
                            )
                        if k0 + 8 < K_len:
                            fx.generic_store(
                                interm_tok + fx.Int64((k0 + 8) * D_V + d_wave_base + epi_c_in_64),  # noqa: B023
                                v8_1,
                                nontemporal=True,
                            )

                    held = [None] * 4
                    # MFMA operands are swapped (A = Q/dO transpose, B = dS/P): for
                    # mfma_f32_16x16x32_bf16 the A and B fragments have the same per-lane
                    # layout (lane r = lane % 16 supplies the M/N row, lane_grp = lane // 16
                    # the 8-wide K chunk), so the accumulator holds the transposed tile:
                    # lane (lane_row, lane_grp) now has 4 consecutive d values
                    # (d_blk*16 + 4*lane_grp + e) for the single slot lane_row instead of
                    # 4 slots at one d.  That lets the epilogue convert with 2 packed
                    # v_cvt_pk_bf16_f32 and stage with one 8-byte ds_write_b64 per tile
                    # (32 instead of 128 ds_write_b16 per wave-tile).
                    for kb in range_constexpr(4):
                        acc = [zero_v4f for _ in range_constexpr(4)]
                        for d_blk in range_constexpr(4):
                            acc[d_blk] = fx.Vector(
                                rocdl.mfma_f32_16x16x32_bf16(T.vec(4, T.f32), [qf0[d_blk], ds0, acc[d_blk]])
                            )
                        for d_blk in range_constexpr(4):
                            acc[d_blk] = fx.Vector(
                                rocdl.mfma_f32_16x16x32_bf16(T.vec(4, T.f32), [dof0[d_blk], p0, acc[d_blk]])
                            )
                        for d_blk in range_constexpr(4):
                            acc[d_blk] = fx.Vector(
                                rocdl.mfma_f32_16x16x32_bf16(T.vec(4, T.f32), [qf1[d_blk], ds1, acc[d_blk]])
                            )
                        for d_blk in range_constexpr(4):
                            acc[d_blk] = fx.Vector(
                                rocdl.mfma_f32_16x16x32_bf16(T.vec(4, T.f32), [dof1[d_blk], p1, acc[d_blk]])
                            )
                        # Prefetch the next kb's dS/P rows BEFORE this kb's LDS staging and
                        # read-back: the LDS pipe is in-order, so loads issued ahead of the 4
                        # ds_write_b64 + 2 ds_read_b128 complete without waiting for them.
                        if const_expr(kb < 3):
                            n_ds0, n_p0, n_ds1, n_p1 = _ld_dsp(kb + 1)
                        for d_blk in range_constexpr(4):
                            v = acc[d_blk]
                            # Logical 8-column chunk 2*d_blk + lane_grp//2 at 4-column half
                            # lane_grp%2, XOR-swizzled by (row>>1)&7: this makes both the
                            # 64-bit staging write (16-lane phases: fixed lane_grp, 16 rows)
                            # and the 128-bit read-back below (8-lane phases: fixed row,
                            # 8 chunks) hit distinct banks of the 64-bank LDS.
                            epi_chunk = (d_blk * 2 + (lane_grp >> 1)) ^ ((lane_row >> 1) & 7)
                            epi_col = epi_chunk * 8 + (lane_grp & 1) * 4
                            fx.ptr_store(
                                Vec.from_elements([v[0], v[1], v[2], v[3]], fx.Float32).to(fx.BFloat16),
                                wave_epi + (lane_row * 64 + epi_col),
                            )
                        v8_0 = fx.ptr_load(
                            wave_epi + (epi_r_in_8 * 64 + (((lane % 8) ^ ((epi_r_in_8 >> 1) & 7)) * 8)),
                            result_type=v8bf_ty,
                        )
                        v8_1 = fx.ptr_load(
                            wave_epi
                            + ((8 + epi_r_in_8) * 64 + (((lane % 8) ^ (((8 + epi_r_in_8) >> 1) & 7)) * 8)),
                            result_type=v8bf_ty,
                        )
                        held[kb] = (v8_0, v8_1)
                        if const_expr(kb < 3):
                            ds0, p0, ds1, p1 = n_ds0, n_p0, n_ds1, n_p1
                    # One uniform branch for all 8 stores of this dh: full K_len (a multiple of
                    # 64 in every dsv4.1 shape) takes the branchless fast path; otherwise the
                    # per-row guards are applied.
                    if full_k:
                        for kb in range_constexpr(4):
                            _store_kb_raw(held[kb][0], held[kb][1], kb)
                    else:
                        for kb in range_constexpr(4):
                            _store_kb_guarded(held[kb][0], held[kb][1], kb)
            else:
                # A skipped tile never reads k0_lds: go straight on to the next tile's prefetch.
                idx_next = fx.Int32(-1)
                idx_slot = next_start + lane
                if idx_slot < K_len:
                    idx_next = fx.ptr_load(topk_tok + fx.Int64(idx_slot))
                nvmask = fx.Int64(rocdl.ballot(T.i64, fx.Boolean(idx_next >= 0).ir_value()))
                if (next_start < K_len) & ((nvmask != fx.Int64(0)) | (fill_empty != 0)):
                    _issue_k_dma(idx_next)
                    rocdl.s_waitcnt(vmcnt=0, lgkmcnt=0)

            final_st = yield dq_acc + [nvmask]

        # Epilogue: bank-conflict-free swizzled wave-private dQ staging -> 128B full-line NT stores
        wave_dq_epi = k0_ptr + wave * (16 * D_V)
        dq_epi_swz = lane_grp * 16
        for d_sub in range_constexpr(32):
            v = final_st[d_sub]
            d_col_swz = (d_sub * 16 + lane_row) ^ dq_epi_swz
            # Pair the four fp32 values into two bf16x2 conversions (v_cvt_pk_bf16_f32)
            # and write the high halves with ds_write_b16_d16_hi: 64 conversions instead of
            # 128 for the wave's 128 dQ values.
            b01 = Vec.from_elements([v[0], v[1]], fx.Float32).to(fx.BFloat16)
            b23 = Vec.from_elements([v[2], v[3]], fx.Float32).to(fx.BFloat16)
            h0 = lane_grp * 4
            fx.ptr_store(b01[0], wave_dq_epi + (h0 * D_V + d_col_swz))
            fx.ptr_store(b01[1], wave_dq_epi + ((h0 + 1) * D_V + d_col_swz))
            fx.ptr_store(b23[0], wave_dq_epi + ((h0 + 2) * D_V + d_col_swz))
            fx.ptr_store(b23[1], wave_dq_epi + ((h0 + 3) * D_V + d_col_swz))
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

    @fx.struct
    class DQSwaShared:
        k_lds: fx.Array[fx.BFloat16, 2 * 64 * D_V, 16]  # 128 KB: K[2 tiles][64,512] (Phase 0: Q and dO)

    @flyc.kernel(known_block_size=[256, 1, 1])
    def _bwd_dq_ds_p_swa_kernel(
        Q: fx.Tensor,
        KV: fx.Tensor,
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
    ):
        """Two-pass window-only (K_len <= 128) dQ/P/dS kernel with an exact fp32 delta.

        Pass 1 computes P and delta = sum_k P_k dP_k in fp32; pass 2 recomputes dP and forms
        dS = P * scale * (dP - delta), so no O load and no O-based correction epilogue are needed.
        """
        v8bf_ty = Vec.make_type(8, fx.BFloat16)
        lds = fx.SharedAllocator().allocate(DQSwaShared).peek()
        k0_ptr = lds.k_lds.ptr
        k1_ptr = lds.k_lds.ptr + 64 * D_V

        tid = fx.Int32(gpu.thread_idx.x)
        local_t = fx.Int32(gpu.block_idx.x)
        tok64 = fx.Int64(t_start + local_t)

        wave = tid // 64
        lane = tid % 64
        lane_row = lane % 16
        lane_grp = lane // 16

        q_tok = fx.get_iter(Q) + tok64 * (H * D_QK)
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

        # Phase 0: Q -> k0, dO -> k1 in 2x8 coalesced bursts, then transpose to q_reg/do_reg.
        for r2 in range_constexpr(2):
            r_base = r2 * 8
            qvs = [None] * 8
            dovs = [None] * 8
            for ru in range_constexpr(8):
                h_row = wave * 16 + r_base + ru
                qvs[ru] = fx.generic_load(
                    q_tok + fx.Int64(h_row * D_QK + lane * 8), dtype=fx.BFloat16, count=8, nontemporal=True
                )
                dovs[ru] = fx.generic_load(
                    do_tok + fx.Int64(h_row * D_V + lane * 8), dtype=fx.BFloat16, count=8, nontemporal=True
                )
            for ru in range_constexpr(8):
                h_row = wave * 16 + r_base + ru
                swz_col = (lane * 8) ^ ((h_row & 15) * 8)
                fx.ptr_store(qvs[ru], k0_ptr + (h_row * D_V + swz_col))
                fx.ptr_store(dovs[ru], k1_ptr + (h_row * D_V + swz_col))

        k_chk0 = fx.Int32(-1)
        if lane < K_len:
            k_chk0 = fx.ptr_load(topk_tok + fx.Int64(lane))
        k_chk1 = fx.Int32(-1)
        if lane + 64 < K_len:
            k_chk1 = fx.ptr_load(topk_tok + fx.Int64(lane + 64))

        h_own = wave * 16 + lane_row
        lse_raw = fx.ptr_load(lse_tok + fx.Int64(h_own))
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
        swz_l0 = (lane * 8) ^ ((wave & 3) * 16)
        lane_k_off = fx.Int64(lane * 8)

        # Load both 64-key K tiles into k0 and k1; -1 slots are zero-filled.
        k_ptrs = [k0_ptr, k1_ptr]
        k_chks = [k_chk0, k_chk1]
        for t in range_constexpr(2):
            k_cur = k_ptrs[t]
            k_chk_t = k_chks[t]
            krs = [
                fx.Int32(rocdl.readlane(T.i32, k_chk_t, r_step * 4 + wave)) for r_step in range_constexpr(16)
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
                dst_k = k_cur + (lk * D_V + (swz_l0 ^ swz_xor))
                if krs[r_step] >= 0:
                    fx.ptr_store(kvs[r_step], dst_k)
                else:
                    fx.ptr_store(zero_v8bf, dst_k)
        gpu.barrier()

        # Pass 1: P = exp2(S*scale - lse) and the exact delta = sum_k P_k dP_k in fp32.
        # dP is kept in registers for pass 2 (32 fp32/lane) instead of recomputing 128 MFMAs.
        pdp_acc = [zero_f]
        dp_keep = []
        p_keep = []
        for t in range_constexpr(2):
            k_cur = k_ptrs[t]
            k_chk_t = k_chks[t]
            vmask = fx.Int64(rocdl.ballot(T.i64, fx.Boolean(k_chk_t >= 0).ir_value()))
            for kh in range_constexpr(2):
                s0, dp0 = zero_v4f, zero_v4f
                s1, dp1 = zero_v4f, zero_v4f
                k_off_kh = kh * 32 * D_V
                kv0_c = fx.ptr_load(k_cur + (s_off0[0] + k_off_kh), result_type=v8bf_ty)
                kv1_c = fx.ptr_load(k_cur + (s_off0[2] + (4 * D_V + k_off_kh)), result_type=v8bf_ty)
                for d_step in range_constexpr(16):
                    if const_expr(d_step < 15):
                        dn = d_step + 1
                        d_hi_off = (dn // 4) * 128 + k_off_kh
                        kv0_n = fx.ptr_load(k_cur + (s_off0[dn % 4] + d_hi_off), result_type=v8bf_ty)
                        kv1_n = fx.ptr_load(
                            k_cur + (s_off0[(dn % 4) ^ 2] + (4 * D_V + d_hi_off)), result_type=v8bf_ty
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
                p_row = [None] * 8
                k_base_g = t * 64 + kh * 32 + lane_grp * 8
                for e in range_constexpr(4):
                    v0_b = (vm8 & (1 << e)) != 0
                    p0_v = v0_b.select(
                        fx.Float32(rocdl.exp2(T.f32, (s0[e] * scale_log2e + neg_lse_log2e).ir_value())),
                        zero_f,
                    )
                    p_row[e] = p0_v.to(fx.BFloat16)
                    v1_b = (vm8 & (1 << (4 + e))) != 0
                    p1_v = v1_b.select(
                        fx.Float32(rocdl.exp2(T.f32, (s1[e] * scale_log2e + neg_lse_log2e).ir_value())),
                        zero_f,
                    )
                    p_row[4 + e] = p1_v.to(fx.BFloat16)
                    pdp_acc[0] = pdp_acc[0] + p0_v * dp0[e] + p1_v * dp1[e]
                # P_out direct from registers: each 2-byte store writes 4 keys x 16 contiguous heads
                # (4 x 32 B sectors); K_len is a multiple of 32 so one guard covers all 8 keys.
                if k_base_g < K_len:
                    p_base = p_tok + fx.Int64(k_base_g * H + h_own)
                    for e in range_constexpr(4):
                        fx.ptr_store(p_row[e], p_base + fx.Int64(e * H))
                        fx.ptr_store(p_row[4 + e], p_base + fx.Int64((4 + e) * H))
                dp_keep.append((dp0, dp1))
                p_keep.append(p_row)

        # Exact fp32 delta: sum the 4 lane groups (shuffle_xor 16 and 32) of the per-lane partials.
        pdp_h = fx.Float32(pdp_acc[0])
        pdp_h = pdp_h + fx.gpu.shuffle_xor(pdp_h, 16, 64)
        pdp_h = pdp_h + fx.gpu.shuffle_xor(pdp_h, 32, 64)
        if lane_grp == 0:
            fx.ptr_store(pdp_h, delta_tok + fx.Int64(h_own))
        neg_scale_delta = (zero_f - scale) * pdp_h

        # Pass 2: dS = P * scale * (dP - delta) from the pass-1 dP registers, dQ += dS @ K.
        dq_acc = [zero_v4f for _ in range_constexpr(32)]
        for t in range_constexpr(2):
            k_cur = k_ptrs[t]
            for kh in range_constexpr(2):
                dp0, dp1 = dp_keep[t * 2 + kh]
                p_row = p_keep[t * 2 + kh]
                k_off_kh = kh * 32 * D_V
                ds_elems = [None] * 8
                k_base_g = t * 64 + kh * 32 + lane_grp * 8
                for e in range_constexpr(4):
                    p0_v = p_row[e].to(fx.Float32)
                    ds_elems[e] = (p0_v * (dp0[e] * scale + neg_scale_delta)).to(fx.BFloat16)
                    p1_v = p_row[4 + e].to(fx.Float32)
                    ds_elems[4 + e] = (p1_v * (dp1[e] * scale + neg_scale_delta)).to(fx.BFloat16)
                ds_a = Vec.from_elements(ds_elems, fx.BFloat16)
                if k_base_g < K_len:
                    ds_base = ds_tok + fx.Int64(k_base_g * H + h_own)
                    for e in range_constexpr(4):
                        fx.ptr_store(ds_elems[e], ds_base + fx.Int64(e * H))
                        fx.ptr_store(ds_elems[4 + e], ds_base + fx.Int64((4 + e) * H))

                def _load_k_tr(d_idx, k_off_kh=k_off_kh, k_cur=k_cur):
                    col_hi_off = (d_idx // 8) * 128 + k_off_kh
                    s0_v = fx.make_view(k_cur + (dq_off0[d_idx % 8] + col_hi_off), tr_layout)
                    d0_v = fx.make_rmem_tensor(tr_layout, fx.BFloat16)
                    fx.copy(tr_atom, s0_v, d0_v)
                    s1_v = fx.make_view(
                        k_cur + (dq_off0[(d_idx % 8) ^ 4] + (4 * D_V + col_hi_off)), tr_layout
                    )
                    d1_v = fx.make_rmem_tensor(tr_layout, fx.BFloat16)
                    fx.copy(tr_atom, s1_v, d1_v)
                    return Vec(d0_v.load()).shuffle(Vec(d1_v.load()), list(range(8)))

                # Depth-6 software pipeline over the 32 dQ MFMAs: 6 pairs of tr16 loads in
                # flight cover the ~30-cycle ds_read_b64_tr_b16 latency without stalling.
                b_pipe = [_load_k_tr(i) for i in range_constexpr(6)]
                for d_blk in range_constexpr(32):
                    b_cur = b_pipe[d_blk % 6]
                    if const_expr(d_blk + 6 < 32):
                        b_pipe[d_blk % 6] = _load_k_tr(d_blk + 6)
                    dq_acc[d_blk] = fx.Vector(
                        rocdl.mfma_f32_16x16x32_bf16(T.vec(4, T.f32), [ds_a, b_cur, dq_acc[d_blk]])
                    )

        # Epilogue: wave-private dQ staging in k0 -> 128 B NT stores; rope columns zeroed.
        wave_dq_epi = k0_ptr + wave * (16 * D_V)
        dq_epi_swz = lane_grp * 16
        for d_sub in range_constexpr(32):
            v = dq_acc[d_sub]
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
        num_kv: fx.Int32,
        stream: fx.Stream = fx.Stream(None),  # noqa: B008
    ):
        _bwd_fused_v2_kernel(
            Q, KV, O, dO, TopK, LSE, Delta, dQ, Interm, t_start, K_len, scale, fill_empty, num_kv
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

    @flyc.jit
    def launch_dq_swa(
        Q: fx.Tensor,
        KV: fx.Tensor,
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
        stream: fx.Stream = fx.Stream(None),  # noqa: B008
    ):
        _bwd_dq_ds_p_swa_kernel(Q, KV, dO, TopK, LSE, Delta, dQ, dS_out, P_out, t_start, K_len, scale).launch(
            grid=(t_chunk, 1, 1), block=(256, 1, 1), stream=stream
        )

    return launch_dq, launch_dq_swa, launch_fused, launch_dkv
