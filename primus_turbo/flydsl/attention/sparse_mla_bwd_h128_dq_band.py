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


def build_dq_band_kernel(H: int, D_V: int, D_QK: int, num_hg: int = 1):
    """The dq, interm and fused dq + interm kernels and their launchers."""
    assert H == 64 and D_V == 512 and D_QK >= D_V and num_hg in (1, 2)
    D_ROPE = D_QK - D_V
    H_TOT = H * num_hg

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
        t_chunk: fx.Int32,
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
        raw_bid = fx.Int32(gpu.block_idx.x)
        hg_id = (raw_bid & 1) if const_expr(num_hg == 2) else fx.Int32(0)
        local_t = (raw_bid >> 1) if const_expr(num_hg == 2) else raw_bid
        tok64 = fx.Int64(t_start + local_t)
        hg_off = hg_id * H

        wave = tid // 64
        lane = tid % 64
        lane_row = lane % 16
        lane_grp = lane // 16

        q_tok = fx.get_iter(Q) + tok64 * (H_TOT * D_QK) + fx.Int64(hg_off * D_QK)
        o_tok = fx.get_iter(O) + tok64 * (H_TOT * D_V) + fx.Int64(hg_off * D_V)
        do_tok = fx.get_iter(dO) + tok64 * (H_TOT * D_V) + fx.Int64(hg_off * D_V)
        dq_tok = fx.get_iter(dQ) + tok64 * (H_TOT * D_QK) + fx.Int64(hg_off * D_QK)
        topk_tok = fx.get_iter(TopK) + tok64 * fx.Int64(K_len)
        lse_tok = fx.get_iter(LSE) + tok64 * H_TOT + fx.Int64(hg_off)
        delta_tok = fx.get_iter(Delta) + tok64 * H_TOT + fx.Int64(hg_off)
        kv_base = fx.get_iter(KV)
        dsp_base_t = (fx.Int64(hg_id) * fx.Int64(t_chunk) + fx.Int64(local_t)) if const_expr(num_hg == 2) else fx.Int64(local_t)
        ds_tok = fx.get_iter(dS_out) + dsp_base_t * fx.Int64(K_len) * H
        p_tok = fx.get_iter(P_out) + dsp_base_t * fx.Int64(K_len) * H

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

    @flyc.jit
    def launch_dq_band(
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
            Q, KV, O, dO, TopK, LSE, Delta, dQ, dS_out, P_out, t_start, t_chunk, K_len, scale, fill_empty
        ).launch(grid=(t_chunk * num_hg, 1, 1), block=(256, 1, 1), stream=stream)

    return launch_dq_band
