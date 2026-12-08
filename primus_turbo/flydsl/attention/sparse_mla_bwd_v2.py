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

"""High-throughput FlyDSL 0.5.x sparse-MLA backward kernels for gfx950 (MI355X, H=64).

Architecture:
1. _bwd_dq_ds_p_kernel: 4 waves (1 wave/SIMD = 512 vector regs/wave, 0 spills, 144 KB LDS), B_K=64.
   Register-resident Q/dO, 2x8 burst coalesced Phase-0 with NT O loads and inline delta,
   1x16 burst K-load via rocdl.readlane SGPR indices, 3-bit XOR swizzle, 16x16x32 MFMAs,
   2-stage LDS software pipelining, and 128B full-line NT stores for P, dS, and dQ.
2. _bwd_dkv_interm_kernel: 8 waves (2 waves/SIMD, 0 spills, 160 KB LDS), B_K=64.
   Permanent XOR-swizzled Q_lds + dO_lds, cooperative 16 KB dsp_lds, 2-stage dS/P prefetch,
   ds_read_b64_tr_b16, and 128B full-line NT stores to Interm.
3. Deterministic zero-atomic segmented gather-reduce (Pass 1 U16+U4 NT gather + Pass 2
   contiguous boundary-span merge) + stream-overlapped stable sort & d_sink reduction.
"""

import math

import flydsl.compiler as flyc
import flydsl.expr as fx
import torch
from flydsl.expr import const_expr, gpu, range_constexpr, rocdl
from flydsl.expr.typing import T
from flydsl.expr.typing import Vector as Vec

_LOG2E = 1.4426950408889634
_KERNEL_CACHE: dict = {}
_AUX_STREAMS: dict = {}

# Cap intermediate workspace to ~68M slots (~68 GiB fused / ~87 GiB split on MI355X).
_MAX_INTERM_SLOTS = 68 * 1024 * 1024


def supports_v2_flydsl() -> bool:
    """True when the installed FlyDSL has the APIs these kernels use (0.3.4.1 and 0.5.4 do)."""
    return (
        hasattr(fx, "struct")
        and hasattr(fx, "SharedAllocator")
        and hasattr(fx, "generic_load")
        and hasattr(fx, "generic_store")
        and hasattr(rocdl, "cdna4")
    )


def _build_split_kernels(H: int, D_V: int, D_QK: int):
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

    @flyc.kernel(known_block_size=[64, 1, 1])
    def _dkv_segmented_gather_kernel(
        Interm: fx.Tensor,
        SortedKV: fx.Tensor,
        InvData: fx.Tensor,
        dKV_f32: fx.Tensor,
        BFirstKV: fx.Tensor,
        BFirstVal: fx.Tensor,
        BLastKV: fx.Tensor,
        BLastVal: fx.Tensor,
        N_total: fx.Int32,
        g_tile: fx.Int32,
        is_first_chunk: fx.Int32,
    ):
        """1-wave deterministic zero-atomic segmented gather-reduce (U16+U4 NT loads).

        Interior KV segments write directly to dKV_f32; boundary segments record partials in
        per-block BFirst/BLast buffers for deterministic ordered reduction in Pass 2.
        """
        v4f_ty = Vec.make_type(4, fx.Float32)

        bid = fx.Int32(gpu.block_idx.x)
        lane = fx.Int32(gpu.thread_idx.x)

        bf_kv_base = fx.get_iter(BFirstKV)
        bl_kv_base = fx.get_iter(BLastKV)
        if lane == 0:
            fx.ptr_store(fx.Int32(-1), bf_kv_base + fx.Int64(bid))
            fx.ptr_store(fx.Int32(-1), bl_kv_base + fx.Int64(bid))

        start = bid * g_tile
        end = start + g_tile
        if end > N_total:
            end = N_total

        if start < end:
            sv_base = fx.get_iter(SortedKV)
            id_base = fx.get_iter(InvData)
            interm_base = fx.get_iter(Interm)
            dkv_base = fx.get_iter(dKV_f32)
            bf_val_base = fx.get_iter(BFirstVal)
            bl_val_base = fx.get_iter(BLastVal)

            last_kv = fx.ptr_load(sv_base + fx.Int64(end - 1))
            if last_kv >= 0:
                prev_kv = fx.Int32(-1)
                if start > 0:
                    prev_kv = fx.ptr_load(sv_base + fx.Int64(start - 1))
                next_kv = fx.Int32(-1)
                if end < N_total:
                    next_kv = fx.ptr_load(sv_base + fx.Int64(end))

                zero_f = fx.Float32(0.0)
                d_off = fx.Int64(lane * 8)

                pos = start
                cur_kv = fx.Int32(-1)
                a0, a1, a2, a3 = zero_f, zero_f, zero_f, zero_f
                a4, a5, a6, a7 = zero_f, zero_f, zero_f, zero_f

                while pos < end:
                    kv0 = fx.ptr_load(sv_base + fx.Int64(pos))
                    if kv0 < 0:
                        pos = pos + 1
                    else:
                        if kv0 != cur_kv:
                            if cur_kv >= 0:
                                # Mid-block flush: cur_kv < kv0 <= last_kv <= next_kv, so cur_kv != next_kv.
                                if cur_kv == prev_kv:
                                    if lane == 0:
                                        fx.ptr_store(cur_kv, bf_kv_base + fx.Int64(bid))
                                    bp = bf_val_base + fx.Int64(bid) * D_V + d_off
                                    fx.ptr_store(Vec.from_elements([a0, a1, a2, a3], fx.Float32), bp)
                                    fx.ptr_store(Vec.from_elements([a4, a5, a6, a7], fx.Float32), bp + 4)
                                else:
                                    row_ptr = dkv_base + fx.Int64(cur_kv) * D_V + d_off
                                    if is_first_chunk != 0:
                                        fx.ptr_store(Vec.from_elements([a0, a1, a2, a3], fx.Float32), row_ptr)
                                        fx.ptr_store(
                                            Vec.from_elements([a4, a5, a6, a7], fx.Float32), row_ptr + 4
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
                            cur_kv = kv0
                            a0, a1, a2, a3 = zero_f, zero_f, zero_f, zero_f
                            a4, a5, a6, a7 = zero_f, zero_f, zero_f, zero_f

                        can16 = fx.Int32(0)
                        if pos + 16 <= end:
                            if fx.ptr_load(sv_base + fx.Int64(pos + 15)) == cur_kv:
                                can16 = fx.Int32(1)
                        if can16 != 0:
                            ss = [fx.ptr_load(id_base + fx.Int64(pos + u)) for u in range_constexpr(16)]
                            rs = [
                                fx.generic_load(
                                    interm_base + fx.Int64(ss[u]) * D_V + d_off,
                                    dtype=fx.BFloat16,
                                    count=8,
                                    nontemporal=True,
                                )
                                for u in range_constexpr(16)
                            ]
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
                            can4 = fx.Int32(0)
                            if pos + 4 <= end:
                                if fx.ptr_load(sv_base + fx.Int64(pos + 3)) == cur_kv:
                                    can4 = fx.Int32(1)
                            if can4 != 0:
                                ss = [fx.ptr_load(id_base + fx.Int64(pos + u)) for u in range_constexpr(4)]
                                rs = [
                                    fx.generic_load(
                                        interm_base + fx.Int64(ss[u]) * D_V + d_off,
                                        dtype=fx.BFloat16,
                                        count=8,
                                        nontemporal=True,
                                    )
                                    for u in range_constexpr(4)
                                ]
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
                                r0 = fx.generic_load(
                                    interm_base + fx.Int64(s0) * D_V + d_off,
                                    dtype=fx.BFloat16,
                                    count=8,
                                    nontemporal=True,
                                )
                                a0 = a0 + r0[0].to(fx.Float32)
                                a1 = a1 + r0[1].to(fx.Float32)
                                a2 = a2 + r0[2].to(fx.Float32)
                                a3 = a3 + r0[3].to(fx.Float32)
                                a4 = a4 + r0[4].to(fx.Float32)
                                a5 = a5 + r0[5].to(fx.Float32)
                                a6 = a6 + r0[6].to(fx.Float32)
                                a7 = a7 + r0[7].to(fx.Float32)
                                pos = pos + 1

                if cur_kv >= 0:
                    if cur_kv == prev_kv:
                        if lane == 0:
                            fx.ptr_store(cur_kv, bf_kv_base + fx.Int64(bid))
                        bp = bf_val_base + fx.Int64(bid) * D_V + d_off
                        fx.ptr_store(Vec.from_elements([a0, a1, a2, a3], fx.Float32), bp)
                        fx.ptr_store(Vec.from_elements([a4, a5, a6, a7], fx.Float32), bp + 4)
                    else:
                        if cur_kv == next_kv:
                            if lane == 0:
                                fx.ptr_store(cur_kv, bl_kv_base + fx.Int64(bid))
                            bp = bl_val_base + fx.Int64(bid) * D_V + d_off
                            fx.ptr_store(Vec.from_elements([a0, a1, a2, a3], fx.Float32), bp)
                            fx.ptr_store(Vec.from_elements([a4, a5, a6, a7], fx.Float32), bp + 4)
                        else:
                            row_ptr = dkv_base + fx.Int64(cur_kv) * D_V + d_off
                            if is_first_chunk != 0:
                                fx.ptr_store(Vec.from_elements([a0, a1, a2, a3], fx.Float32), row_ptr)
                                fx.ptr_store(Vec.from_elements([a4, a5, a6, a7], fx.Float32), row_ptr + 4)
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

    @flyc.kernel(known_block_size=[64, 1, 1])
    def _dkv_boundary_merge_kernel(
        BFirstKV: fx.Tensor,
        BFirstVal: fx.Tensor,
        BLastKV: fx.Tensor,
        BLastVal: fx.Tensor,
        dKV_f32: fx.Tensor,
        n_blocks: fx.Int32,
        is_first_chunk: fx.Int32,
    ):
        """Pass 2: deterministically merge contiguous cross-block KV spans in ascending block order."""
        v4f_ty = Vec.make_type(4, fx.Float32)

        bid = fx.Int32(gpu.block_idx.x)
        lane = fx.Int32(gpu.thread_idx.x)
        bl_kv_base = fx.get_iter(BLastKV)
        kv = fx.ptr_load(bl_kv_base + fx.Int64(bid))

        if kv >= 0:
            bf_kv_base = fx.get_iter(BFirstKV)
            bf_val_base = fx.get_iter(BFirstVal)
            bl_val_base = fx.get_iter(BLastVal)
            dkv_base = fx.get_iter(dKV_f32)
            d_off = fx.Int64(lane * 8)

            bl_ptr = bl_val_base + fx.Int64(bid) * D_V + d_off
            v0 = fx.ptr_load(bl_ptr, result_type=v4f_ty)
            v1 = fx.ptr_load(bl_ptr + 4, result_type=v4f_ty)
            a0, a1, a2, a3 = v0[0], v0[1], v0[2], v0[3]
            a4, a5, a6, a7 = v1[0], v1[1], v1[2], v1[3]

            b = bid + 1
            cont = fx.Int32(1)
            while cont != 0:
                if b < n_blocks:
                    fkv = fx.ptr_load(bf_kv_base + fx.Int64(b))
                    if fkv == kv:
                        bf_ptr = bf_val_base + fx.Int64(b) * D_V + d_off
                        fv0 = fx.ptr_load(bf_ptr, result_type=v4f_ty)
                        fv1 = fx.ptr_load(bf_ptr + 4, result_type=v4f_ty)
                        a0 = a0 + fv0[0]
                        a1 = a1 + fv0[1]
                        a2 = a2 + fv0[2]
                        a3 = a3 + fv0[3]
                        a4 = a4 + fv1[0]
                        a5 = a5 + fv1[1]
                        a6 = a6 + fv1[2]
                        a7 = a7 + fv1[3]
                        b = b + 1
                    else:
                        cont = fx.Int32(0)
                else:
                    cont = fx.Int32(0)

            row_ptr = dkv_base + fx.Int64(kv) * D_V + d_off
            if is_first_chunk != 0:
                fx.ptr_store(Vec.from_elements([a0, a1, a2, a3], fx.Float32), row_ptr)
                fx.ptr_store(Vec.from_elements([a4, a5, a6, a7], fx.Float32), row_ptr + 4)
            else:
                old0 = fx.ptr_load(row_ptr, result_type=v4f_ty)
                old1 = fx.ptr_load(row_ptr + 4, result_type=v4f_ty)
                fx.ptr_store(
                    Vec.from_elements([old0[0] + a0, old0[1] + a1, old0[2] + a2, old0[3] + a3], fx.Float32),
                    row_ptr,
                )
                fx.ptr_store(
                    Vec.from_elements([old1[0] + a4, old1[1] + a5, old1[2] + a6, old1[3] + a7], fx.Float32),
                    row_ptr + 4,
                )

    @flyc.kernel(known_block_size=[256, 1, 1])
    def _dkv_cast_zero_rope_kernel(dKV_f32: fx.Tensor, dKV_out: fx.Tensor):
        v2f_ty = Vec.make_type(2, fx.Float32)
        row = fx.Int64(gpu.block_idx.x)
        tid = fx.Int32(gpu.thread_idx.x)
        src_ptr = fx.get_iter(dKV_f32) + row * D_V + fx.Int64(tid * 2)
        dst_ptr = fx.get_iter(dKV_out) + row * D_QK
        vf = fx.ptr_load(src_ptr, result_type=v2f_ty)
        vbf = Vec.from_elements([vf[0].to(fx.BFloat16), vf[1].to(fx.BFloat16)], fx.BFloat16)
        fx.ptr_store(vbf, dst_ptr + fx.Int64(tid * 2))
        if const_expr(D_ROPE > 0):
            if tid < (D_ROPE // 2):
                zero_v2bf = fx.full(2, 0.0, fx.BFloat16)
                fx.ptr_store(zero_v2bf, dst_ptr + fx.Int64(D_V + tid * 2))

    @fx.struct
    class SinkP1Shared:
        red: fx.Array[fx.Float32, 256, 16]

    @flyc.kernel(known_block_size=[256, 1, 1])
    def _dsink_split_kernel(
        Sink: fx.Tensor,
        LSE: fx.Tensor,
        Delta: fx.Tensor,
        Partial: fx.Tensor,
        T_len: fx.Int32,
    ):
        """Pass 1: 100% coalesced reads of LSE/Delta[t, h] across 64-token blocks -> Partial[b, 64]."""
        lds = fx.SharedAllocator().allocate(SinkP1Shared).peek()
        red_ptr = lds.red.ptr
        b = fx.Int32(gpu.block_idx.x)
        tid = fx.Int32(gpu.thread_idx.x)
        head = tid % H
        sink_h = fx.ptr_load(fx.get_iter(Sink) + fx.Int64(head))
        lse_base = fx.get_iter(LSE)
        delta_base = fx.get_iter(Delta)
        c_log2e = fx.Float32(_LOG2E)
        total_elems = fx.Int64(T_len) * H
        base = fx.Int64(b) * (64 * H) + fx.Int64(tid)

        acc = fx.Float32(0.0)
        for s in range_constexpr(16):  # 64 * 64 / 256 = 16 steps
            g = base + fx.Int64(s * 256)
            if g < total_elems:
                lse_v = fx.ptr_load(lse_base + g)
                del_v = fx.ptr_load(delta_base + g)
                p_s = fx.Float32(rocdl.exp2(T.f32, ((sink_h - lse_v) * c_log2e).ir_value()))
                acc = acc + p_s * del_v

        fx.ptr_store(acc, red_ptr + tid)
        gpu.barrier()
        if tid < H:
            psum = (
                fx.ptr_load(red_ptr + tid)
                + fx.ptr_load(red_ptr + (tid + H))
                + fx.ptr_load(red_ptr + (tid + 2 * H))
                + fx.ptr_load(red_ptr + (tid + 3 * H))
            )
            fx.ptr_store(psum, fx.get_iter(Partial) + fx.Int64(b) * H + fx.Int64(tid))

    @flyc.kernel(known_block_size=[64, 1, 1])
    def _dsink_final_kernel(
        Partial: fx.Tensor,
        dSink: fx.Tensor,
        n_blk: fx.Int32,
    ):
        """Pass 2: reduce Partial[0..n_blk-1, h] -> dSink[h] = -sum."""
        h = fx.Int32(gpu.thread_idx.x)
        part_base = fx.get_iter(Partial)
        acc_init = [fx.Float32(0.0)]
        for b, st in range(0, n_blk, 1, init=acc_init):
            v = fx.ptr_load(part_base + fx.Int64(b) * H + fx.Int64(h))
            acc_final = yield [st[0] + v]
        fx.ptr_store(fx.Float32(0.0) - acc_final, fx.get_iter(dSink) + fx.Int64(h))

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

    @flyc.jit
    def launch_gather(
        Interm: fx.Tensor,
        SortedKV: fx.Tensor,
        InvData: fx.Tensor,
        dKV_f32: fx.Tensor,
        BFirstKV: fx.Tensor,
        BFirstVal: fx.Tensor,
        BLastKV: fx.Tensor,
        BLastVal: fx.Tensor,
        N_total: fx.Int32,
        g_tile: fx.Int32,
        is_first_chunk: fx.Int32,
        stream: fx.Stream = fx.Stream(None),  # noqa: B008
    ):
        n_blocks = (N_total + g_tile - 1) // g_tile
        _dkv_segmented_gather_kernel(
            Interm,
            SortedKV,
            InvData,
            dKV_f32,
            BFirstKV,
            BFirstVal,
            BLastKV,
            BLastVal,
            N_total,
            g_tile,
            is_first_chunk,
        ).launch(grid=(n_blocks, 1, 1), block=(64, 1, 1), stream=stream)

    @flyc.jit
    def launch_bmerge(
        BFirstKV: fx.Tensor,
        BFirstVal: fx.Tensor,
        BLastKV: fx.Tensor,
        BLastVal: fx.Tensor,
        dKV_f32: fx.Tensor,
        n_blocks: fx.Int32,
        is_first_chunk: fx.Int32,
        stream: fx.Stream = fx.Stream(None),  # noqa: B008
    ):
        _dkv_boundary_merge_kernel(
            BFirstKV, BFirstVal, BLastKV, BLastVal, dKV_f32, n_blocks, is_first_chunk
        ).launch(grid=(n_blocks, 1, 1), block=(64, 1, 1), stream=stream)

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

    D_HALF = D_V // 2
    D_QUART = D_V // 4

    @fx.struct
    class SWAD256Shared:
        q_lds: fx.Array[fx.BFloat16, 64 * D_HALF, 16]  # 32 KB
        do_lds: fx.Array[fx.BFloat16, 64 * D_HALF, 16]  # 32 KB
        dsp_lds: fx.Array[fx.BFloat16, 2 * 64 * 64, 16]  # 16 KB -> 80 KB (2 WGs/CU = 8 waves/CU!)

    @flyc.kernel(known_block_size=[256, 1, 1])
    def _bwd_dkv_swa_d256_kernel(
        Q: fx.Tensor,
        dO: fx.Tensor,
        dS_in: fx.Tensor,
        P_in: fx.Tensor,
        dKV_out: fx.Tensor,
        T_len: fx.Int32,
        K_len: fx.Int32,
    ):
        """KV-centric 4-wave 80KB-LDS (2 WGs/CU = 8 waves/CU) SWA dKV kernel for W=128.

        Eliminates the 17.2 GB Interm roundtrip on pure sliding-window (cr=0) shapes:
        - XCD-swizzled flattened grid pairs (bid_kv, bid_d=0/1) and contiguous kv blocks on the same XCD.
        - Rotated 64-token chunk order (G % 3) synchronizes all 3 consumer WGs in the XCD's 4MB L2.
        - Accumulates all 128 queries in fp32 and writes bf16 dKV + zeroed RoPE tail directly.
        """
        v8bf_ty = Vec.make_type(8, fx.BFloat16)

        lds = fx.SharedAllocator().allocate(SWAD256Shared).peek()
        q_lds_ptr = lds.q_lds.ptr
        do_lds_ptr = lds.do_lds.ptr
        ds_lds_ptr = lds.dsp_lds.ptr
        p_lds_ptr = lds.dsp_lds.ptr + 64 * 64

        tid = fx.Int32(gpu.thread_idx.x)
        wg_id = fx.Int32(gpu.block_idx.x)
        n_kv_blk = (T_len + 63) // 64
        total_wgs = n_kv_blk * 2
        q_x = total_wgs // 8
        r_x = total_wgs % 8
        xcd = wg_id % 8
        loc = wg_id // 8
        flat = xcd * q_x + (xcd < r_x).select(xcd, r_x) + loc
        bid_kv = flat // 2
        bid_d = flat % 2

        wave = tid // 64
        lane = tid % 64
        lane_row = lane % 16
        lane_grp = lane // 16

        k0 = bid_kv * 64
        d_chunk_off = bid_d * D_HALF

        q_base = fx.get_iter(Q)
        do_base = fx.get_iter(dO)
        ds_base = fx.get_iter(dS_in)
        p_base = fx.get_iter(P_in)
        dkv_base = fx.get_iter(dKV_out)

        zero_v4f = fx.full(4, 0.0, fx.Float32)
        zero_v8bf = fx.full(8, 0.0, fx.BFloat16)

        h_sub = lane // 32
        c_in_256 = (lane % 32) * 8

        kl_ld0 = wave * 8 + (lane // 8)
        kl_ld1 = 32 + kl_ld0
        hc_ld = (lane % 8) * 8
        dsp_w_off0 = kl_ld0 * 64 + (hc_ld ^ (((kl_ld0 >> 1) & 7) * 8))
        dsp_w_off1 = kl_ld1 * 64 + (hc_ld ^ (((kl_ld1 >> 1) & 7) * 8))

        dsp_r_swz = ((lane_row >> 1) & 7) * 8
        dsp_r0_c = (lane_grp * 8) ^ dsp_r_swz
        dsp_r1_c = (32 + lane_grp * 8) ^ dsp_r_swz

        tr_atom = fx.make_copy_atom(rocdl.cdna4.LDSReadTrans16_64b(), fx.BFloat16)
        tr_layout = fx.make_layout(4, 1)
        tr_c_lane = (lane_row % 4) * 4

        r0_base = lane_grp * 8 + (lane_row // 4)
        r1_base = r0_base + 4
        swz0 = ((r0_base & 3) * 16) ^ (((r0_base >> 3) & 1) * 64) ^ (((r0_base >> 4) & 1) * 8)
        swz1 = swz0 ^ 64

        def _load_tr(base_ptr, d_blk, h_off=0):
            col_raw = wave * 64 + d_blk * 16 + tr_c_lane
            s0_v = fx.make_view(base_ptr + (r0_base * D_HALF + (col_raw ^ swz0) + h_off), tr_layout)
            d0_v = fx.make_rmem_tensor(tr_layout, fx.BFloat16)
            fx.copy(tr_atom, s0_v, d0_v)
            s1_v = fx.make_view(base_ptr + (r1_base * D_HALF + (col_raw ^ swz1) + h_off), tr_layout)
            d1_v = fx.make_rmem_tensor(tr_layout, fx.BFloat16)
            fx.copy(tr_atom, s1_v, d1_v)
            return Vec(d0_v.load()).shuffle(Vec(d1_v.load()), list(range(8)))

        b_mod3 = bid_kv % 3
        acc_start = [zero_v4f for _ in range_constexpr(16)]

        for step, acc_in in range(0, 3, 1, init=acc_start):
            chunk = (fx.Int32(step) + 3 - b_mod3) % 3
            t_chunk_start = k0 + chunk * 64
            chunk_len = (chunk == 2).select(fx.Int32(63), fx.Int32(64))
            t_chunk_end = t_chunk_start + chunk_len
            if t_chunk_end > T_len:
                t_chunk_end = T_len
            n_tok = t_chunk_end - t_chunk_start

            cur_acc = [acc_in[i] for i in range_constexpr(16)]
            if n_tok > 0:
                for dt, st in range(0, n_tok, 1, init=cur_acc):
                    dkv_acc = [
                        [st[kb * 4 + d_blk] for d_blk in range_constexpr(4)] for kb in range_constexpr(4)
                    ]
                    t = t_chunk_start + fx.Int32(dt)
                    r0 = 127 - t + k0

                    q_tok = q_base + fx.Int64(t) * (H * D_QK) + fx.Int64(d_chunk_off + c_in_256)
                    do_tok = do_base + fx.Int64(t) * (H * D_V) + fx.Int64(d_chunk_off + c_in_256)
                    ds_tok = ds_base + fx.Int64(t) * fx.Int64(K_len) * H + fx.Int64(hc_ld)
                    p_tok = p_base + fx.Int64(t) * fx.Int64(K_len) * H + fx.Int64(hc_ld)

                    qvs = [
                        fx.ptr_load(
                            q_tok + fx.Int64((r_step * 8 + wave * 2 + h_sub) * D_QK), result_type=v8bf_ty
                        )
                        for r_step in range_constexpr(8)
                    ]
                    dovs = [
                        fx.ptr_load(
                            do_tok + fx.Int64((r_step * 8 + wave * 2 + h_sub) * D_V), result_type=v8bf_ty
                        )
                        for r_step in range_constexpr(8)
                    ]
                    r_a = r0 + kl_ld0
                    r_b = r0 + kl_ld1
                    dsv0 = zero_v8bf
                    pv0 = zero_v8bf
                    if (r_a >= 0) & (r_a < 128):
                        dsv0 = fx.ptr_load(ds_tok + fx.Int64(r_a * H), result_type=v8bf_ty)
                        pv0 = fx.ptr_load(p_tok + fx.Int64(r_a * H), result_type=v8bf_ty)
                    dsv1 = zero_v8bf
                    pv1 = zero_v8bf
                    if (r_b >= 0) & (r_b < 128):
                        dsv1 = fx.ptr_load(ds_tok + fx.Int64(r_b * H), result_type=v8bf_ty)
                        pv1 = fx.ptr_load(p_tok + fx.Int64(r_b * H), result_type=v8bf_ty)

                    for r_step in range_constexpr(8):
                        h_row = r_step * 8 + wave * 2 + h_sub
                        swz_h = (
                            ((h_row & 3) * 16)
                            ^ ((((h_row >> 2) ^ (h_row >> 3)) & 1) * 64)
                            ^ (((h_row >> 4) & 1) * 8)
                        )
                        swz_col = c_in_256 ^ swz_h
                        fx.ptr_store(qvs[r_step], q_lds_ptr + (h_row * D_HALF + swz_col))
                        fx.ptr_store(dovs[r_step], do_lds_ptr + (h_row * D_HALF + swz_col))

                    fx.ptr_store(dsv0, ds_lds_ptr + dsp_w_off0)
                    fx.ptr_store(pv0, p_lds_ptr + dsp_w_off0)
                    fx.ptr_store(dsv1, ds_lds_ptr + dsp_w_off1)
                    fx.ptr_store(pv1, p_lds_ptr + dsp_w_off1)
                    gpu.barrier()

                    ds0 = [
                        fx.ptr_load(ds_lds_ptr + ((kb * 16 + lane_row) * 64 + dsp_r0_c), result_type=v8bf_ty)
                        for kb in range_constexpr(4)
                    ]
                    p0 = [
                        fx.ptr_load(p_lds_ptr + ((kb * 16 + lane_row) * 64 + dsp_r0_c), result_type=v8bf_ty)
                        for kb in range_constexpr(4)
                    ]
                    q_frag = _load_tr(q_lds_ptr, 0, 0)
                    for d_blk in range_constexpr(4):
                        do_frag = _load_tr(do_lds_ptr, d_blk, 0)
                        for kb in range_constexpr(4):
                            dkv_acc[kb][d_blk] = fx.Vector(
                                rocdl.mfma_f32_16x16x32_bf16(
                                    T.vec(4, T.f32), [ds0[kb], q_frag, dkv_acc[kb][d_blk]]
                                )
                            )
                        if const_expr(d_blk < 3):
                            q_frag = _load_tr(q_lds_ptr, d_blk + 1, 0)
                        for kb in range_constexpr(4):
                            dkv_acc[kb][d_blk] = fx.Vector(
                                rocdl.mfma_f32_16x16x32_bf16(
                                    T.vec(4, T.f32), [p0[kb], do_frag, dkv_acc[kb][d_blk]]
                                )
                            )

                    ds1 = [
                        fx.ptr_load(ds_lds_ptr + ((kb * 16 + lane_row) * 64 + dsp_r1_c), result_type=v8bf_ty)
                        for kb in range_constexpr(4)
                    ]
                    p1 = [
                        fx.ptr_load(p_lds_ptr + ((kb * 16 + lane_row) * 64 + dsp_r1_c), result_type=v8bf_ty)
                        for kb in range_constexpr(4)
                    ]
                    h_off = 32 * D_HALF
                    q_frag = _load_tr(q_lds_ptr, 0, h_off)
                    for d_blk in range_constexpr(4):
                        do_frag = _load_tr(do_lds_ptr, d_blk, h_off)
                        for kb in range_constexpr(4):
                            dkv_acc[kb][d_blk] = fx.Vector(
                                rocdl.mfma_f32_16x16x32_bf16(
                                    T.vec(4, T.f32), [ds1[kb], q_frag, dkv_acc[kb][d_blk]]
                                )
                            )
                        if const_expr(d_blk < 3):
                            q_frag = _load_tr(q_lds_ptr, d_blk + 1, h_off)
                        for kb in range_constexpr(4):
                            dkv_acc[kb][d_blk] = fx.Vector(
                                rocdl.mfma_f32_16x16x32_bf16(
                                    T.vec(4, T.f32), [p1[kb], do_frag, dkv_acc[kb][d_blk]]
                                )
                            )
                    gpu.barrier()

                    acc_next = [
                        dkv_acc[kb][d_blk] for kb in range_constexpr(4) for d_blk in range_constexpr(4)
                    ]
                    acc_dt_out = yield acc_next
                cur_acc = [acc_dt_out[i] for i in range_constexpr(16)]
            acc_final = yield cur_acc

        wave_epi = q_lds_ptr + wave * (16 * 64)
        epi_r_in_8 = lane // 8
        epi_c_in_64 = (lane % 8) * 8
        epi_swz_w = lane_grp * 16
        for kb in range_constexpr(4):
            for d_blk in range_constexpr(4):
                v = acc_final[kb * 4 + d_blk]
                d_col_swz = (d_blk * 16 + lane_row) ^ epi_swz_w
                for e in range_constexpr(4):
                    k_local = lane_grp * 4 + e
                    fx.ptr_store(v[e].to(fx.BFloat16), wave_epi + (k_local * 64 + d_col_swz))
            for rh in range_constexpr(2):
                k_local = rh * 8 + epi_r_in_8
                epi_c_swz = epi_c_in_64 ^ (((k_local >> 2) & 3) * 16)
                v8 = fx.ptr_load(wave_epi + (k_local * 64 + epi_c_swz), result_type=v8bf_ty)
                kv_row = k0 + kb * 16 + k_local
                if kv_row < T_len:
                    fx.generic_store(
                        dkv_base + fx.Int64(kv_row) * D_QK + fx.Int64(d_chunk_off + wave * 64 + epi_c_in_64),
                        v8,
                        nontemporal=True,
                    )

        if const_expr(D_ROPE > 0):
            if bid_d == 1:
                if const_expr(D_ROPE == 64):
                    for r_step in range_constexpr(2):
                        r_k = k0 + (r_step * 256 + tid) // 8
                        r_c = (tid % 8) * 8
                        if r_k < T_len:
                            fx.generic_store(
                                dkv_base + fx.Int64(r_k) * D_QK + fx.Int64(D_V + r_c),
                                zero_v8bf,
                                nontemporal=True,
                            )
                else:
                    zero_bf = fx.BFloat16(0.0)
                    rope_total = 64 * D_ROPE
                    for i in range_constexpr((rope_total + 255) // 256):
                        idx_r = i * 256 + tid
                        if idx_r < rope_total:
                            r_k = k0 + (idx_r // D_ROPE)
                            r_c = idx_r % D_ROPE
                            if r_k < T_len:
                                fx.ptr_store(zero_bf, dkv_base + fx.Int64(r_k) * D_QK + fx.Int64(D_V + r_c))

    @fx.struct
    class SWAD128Shared:
        q_lds: fx.Array[fx.BFloat16, 64 * D_QUART, 16]  # 16 KB
        do_lds: fx.Array[fx.BFloat16, 64 * D_QUART, 16]  # 16 KB
        dsp_lds: fx.Array[fx.BFloat16, 2 * 64 * 64, 16]  # 16 KB -> 48 KB (high WG count for small T <= 8k!)

    @flyc.kernel(known_block_size=[256, 1, 1])
    def _bwd_dkv_swa_d128_kernel(
        Q: fx.Tensor,
        dO: fx.Tensor,
        dS_in: fx.Tensor,
        P_in: fx.Tensor,
        dKV_out: fx.Tensor,
        T_len: fx.Int32,
        K_len: fx.Int32,
    ):
        """KV-centric 4-wave 48KB-LDS D=128-split SWA dKV kernel with 2-stage Q/dO/dS/P prefetch."""
        v8bf_ty = Vec.make_type(8, fx.BFloat16)

        lds = fx.SharedAllocator().allocate(SWAD128Shared).peek()
        q_lds_ptr = lds.q_lds.ptr
        do_lds_ptr = lds.do_lds.ptr
        ds_lds_ptr = lds.dsp_lds.ptr
        p_lds_ptr = lds.dsp_lds.ptr + 64 * 64

        tid = fx.Int32(gpu.thread_idx.x)
        wg_id = fx.Int32(gpu.block_idx.x)
        n_kv_blk = (T_len + 63) // 64
        total_wgs = n_kv_blk * 4
        q_x = total_wgs // 8
        r_x = total_wgs % 8
        xcd = wg_id % 8
        loc = wg_id // 8
        flat = xcd * q_x + (xcd < r_x).select(xcd, r_x) + loc
        bid_kv = flat // 4
        bid_d = flat % 4

        wave = tid // 64
        lane = tid % 64
        lane_row = lane % 16
        lane_grp = lane // 16

        k0 = bid_kv * 64
        d_chunk_off = bid_d * D_QUART

        q_base = fx.get_iter(Q)
        do_base = fx.get_iter(dO)
        ds_base = fx.get_iter(dS_in)
        p_base = fx.get_iter(P_in)
        dkv_base = fx.get_iter(dKV_out)

        zero_v4f = fx.full(4, 0.0, fx.Float32)
        zero_v8bf = fx.full(8, 0.0, fx.BFloat16)

        h_sub = lane // 16
        c_in_128 = (lane % 16) * 8

        kl_ld0 = wave * 8 + (lane // 8)
        kl_ld1 = 32 + kl_ld0
        hc_ld = (lane % 8) * 8
        dsp_w_off0 = kl_ld0 * 64 + (hc_ld ^ (((kl_ld0 >> 1) & 7) * 8))
        dsp_w_off1 = kl_ld1 * 64 + (hc_ld ^ (((kl_ld1 >> 1) & 7) * 8))

        dsp_r_swz = ((lane_row >> 1) & 7) * 8
        dsp_r0_c = (lane_grp * 8) ^ dsp_r_swz
        dsp_r1_c = (32 + lane_grp * 8) ^ dsp_r_swz

        tr_atom = fx.make_copy_atom(rocdl.cdna4.LDSReadTrans16_64b(), fx.BFloat16)
        tr_layout = fx.make_layout(4, 1)
        tr_c_lane = (lane_row % 4) * 4

        r0_base = lane_grp * 8 + (lane_row // 4)
        r1_base = r0_base + 4
        swz0 = ((r0_base & 3) * 16) ^ (((r0_base >> 3) & 1) * 64) ^ (((r0_base >> 4) & 1) * 8)
        swz1 = swz0 ^ 64

        def _load_tr(base_ptr, d_blk, h_off=0):
            col_raw = wave * 32 + d_blk * 16 + tr_c_lane
            s0_v = fx.make_view(base_ptr + (r0_base * D_QUART + (col_raw ^ swz0) + h_off), tr_layout)
            d0_v = fx.make_rmem_tensor(tr_layout, fx.BFloat16)
            fx.copy(tr_atom, s0_v, d0_v)
            s1_v = fx.make_view(base_ptr + (r1_base * D_QUART + (col_raw ^ swz1) + h_off), tr_layout)
            d1_v = fx.make_rmem_tensor(tr_layout, fx.BFloat16)
            fx.copy(tr_atom, s1_v, d1_v)
            return Vec(d0_v.load()).shuffle(Vec(d1_v.load()), list(range(8)))

        def _issue_loads(t_val, r0_val):
            q_tok = q_base + fx.Int64(t_val) * (H * D_QK) + fx.Int64(d_chunk_off + c_in_128)
            do_tok = do_base + fx.Int64(t_val) * (H * D_V) + fx.Int64(d_chunk_off + c_in_128)
            ds_tok = ds_base + fx.Int64(t_val) * fx.Int64(K_len) * H + fx.Int64(hc_ld)
            p_tok = p_base + fx.Int64(t_val) * fx.Int64(K_len) * H + fx.Int64(hc_ld)

            qvs = [
                fx.ptr_load(q_tok + fx.Int64((r_step * 16 + wave * 4 + h_sub) * D_QK), result_type=v8bf_ty)
                for r_step in range_constexpr(4)
            ]
            dovs = [
                fx.ptr_load(do_tok + fx.Int64((r_step * 16 + wave * 4 + h_sub) * D_V), result_type=v8bf_ty)
                for r_step in range_constexpr(4)
            ]
            r_a = r0_val + kl_ld0
            r_b = r0_val + kl_ld1
            dsv0 = zero_v8bf
            pv0 = zero_v8bf
            if (r_a >= 0) & (r_a < 128):
                dsv0 = fx.ptr_load(ds_tok + fx.Int64(r_a * H), result_type=v8bf_ty)
                pv0 = fx.ptr_load(p_tok + fx.Int64(r_a * H), result_type=v8bf_ty)
            dsv1 = zero_v8bf
            pv1 = zero_v8bf
            if (r_b >= 0) & (r_b < 128):
                dsv1 = fx.ptr_load(ds_tok + fx.Int64(r_b * H), result_type=v8bf_ty)
                pv1 = fx.ptr_load(p_tok + fx.Int64(r_b * H), result_type=v8bf_ty)
            return qvs, dovs, dsv0, pv0, dsv1, pv1

        def _store_to_lds(qvs, dovs, dsv0, pv0, dsv1, pv1):
            for r_step in range_constexpr(4):
                h_row = r_step * 16 + wave * 4 + h_sub
                swz_h = (
                    ((h_row & 3) * 16) ^ ((((h_row >> 2) ^ (h_row >> 3)) & 1) * 64) ^ (((h_row >> 4) & 1) * 8)
                )
                swz_col = c_in_128 ^ swz_h
                fx.ptr_store(qvs[r_step], q_lds_ptr + (h_row * D_QUART + swz_col))
                fx.ptr_store(dovs[r_step], do_lds_ptr + (h_row * D_QUART + swz_col))
            fx.ptr_store(dsv0, ds_lds_ptr + dsp_w_off0)
            fx.ptr_store(pv0, p_lds_ptr + dsp_w_off0)
            fx.ptr_store(dsv1, ds_lds_ptr + dsp_w_off1)
            fx.ptr_store(pv1, p_lds_ptr + dsp_w_off1)

        b_mod3 = bid_kv % 3
        acc_start = [zero_v4f for _ in range_constexpr(8)]

        for step, acc_in in range(0, 3, 1, init=acc_start):
            chunk = (fx.Int32(step) + 3 - b_mod3) % 3
            t_chunk_start = k0 + chunk * 64
            chunk_len = (chunk == 2).select(fx.Int32(63), fx.Int32(64))
            t_chunk_end = t_chunk_start + chunk_len
            if t_chunk_end > T_len:
                t_chunk_end = T_len
            n_tok = t_chunk_end - t_chunk_start

            cur_acc = [acc_in[i] for i in range_constexpr(8)]
            if n_tok > 0:
                qvs0, dovs0, dsv0_0, pv0_0, dsv1_0, pv1_0 = _issue_loads(
                    t_chunk_start, 127 - t_chunk_start + k0
                )
                _store_to_lds(qvs0, dovs0, dsv0_0, pv0_0, dsv1_0, pv1_0)
                gpu.barrier()

                for dt, st in range(0, n_tok, 1, init=cur_acc):
                    dkv_acc = [
                        [st[kb * 2 + d_blk] for d_blk in range_constexpr(2)] for kb in range_constexpr(4)
                    ]
                    t = t_chunk_start + fx.Int32(dt)
                    r0 = 127 - t + k0
                    has_next = (fx.Int32(dt) + 1) < n_tok

                    ds0 = [
                        fx.ptr_load(ds_lds_ptr + ((kb * 16 + lane_row) * 64 + dsp_r0_c), result_type=v8bf_ty)
                        for kb in range_constexpr(4)
                    ]
                    p0 = [
                        fx.ptr_load(p_lds_ptr + ((kb * 16 + lane_row) * 64 + dsp_r0_c), result_type=v8bf_ty)
                        for kb in range_constexpr(4)
                    ]
                    q_frag = _load_tr(q_lds_ptr, 0, 0)
                    for d_blk in range_constexpr(2):
                        do_frag = _load_tr(do_lds_ptr, d_blk, 0)
                        for kb in range_constexpr(4):
                            dkv_acc[kb][d_blk] = fx.Vector(
                                rocdl.mfma_f32_16x16x32_bf16(
                                    T.vec(4, T.f32), [ds0[kb], q_frag, dkv_acc[kb][d_blk]]
                                )
                            )
                        if const_expr(d_blk < 1):
                            q_frag = _load_tr(q_lds_ptr, 1, 0)
                        for kb in range_constexpr(4):
                            dkv_acc[kb][d_blk] = fx.Vector(
                                rocdl.mfma_f32_16x16x32_bf16(
                                    T.vec(4, T.f32), [p0[kb], do_frag, dkv_acc[kb][d_blk]]
                                )
                            )

                    nqvs = [zero_v8bf for _ in range_constexpr(4)]
                    ndovs = [zero_v8bf for _ in range_constexpr(4)]
                    ndsv0 = zero_v8bf
                    npv0 = zero_v8bf
                    ndsv1 = zero_v8bf
                    npv1 = zero_v8bf
                    if has_next:
                        nqvs, ndovs, ndsv0, npv0, ndsv1, npv1 = _issue_loads(t + 1, r0 - 1)

                    ds1 = [
                        fx.ptr_load(ds_lds_ptr + ((kb * 16 + lane_row) * 64 + dsp_r1_c), result_type=v8bf_ty)
                        for kb in range_constexpr(4)
                    ]
                    p1 = [
                        fx.ptr_load(p_lds_ptr + ((kb * 16 + lane_row) * 64 + dsp_r1_c), result_type=v8bf_ty)
                        for kb in range_constexpr(4)
                    ]
                    h_off = 32 * D_QUART
                    q_frag = _load_tr(q_lds_ptr, 0, h_off)
                    for d_blk in range_constexpr(2):
                        do_frag = _load_tr(do_lds_ptr, d_blk, h_off)
                        for kb in range_constexpr(4):
                            dkv_acc[kb][d_blk] = fx.Vector(
                                rocdl.mfma_f32_16x16x32_bf16(
                                    T.vec(4, T.f32), [ds1[kb], q_frag, dkv_acc[kb][d_blk]]
                                )
                            )
                        if const_expr(d_blk < 1):
                            q_frag = _load_tr(q_lds_ptr, 1, h_off)
                        for kb in range_constexpr(4):
                            dkv_acc[kb][d_blk] = fx.Vector(
                                rocdl.mfma_f32_16x16x32_bf16(
                                    T.vec(4, T.f32), [p1[kb], do_frag, dkv_acc[kb][d_blk]]
                                )
                            )

                    gpu.barrier()
                    if has_next:
                        _store_to_lds(nqvs, ndovs, ndsv0, npv0, ndsv1, npv1)
                        gpu.barrier()

                    acc_next = [
                        dkv_acc[kb][d_blk] for kb in range_constexpr(4) for d_blk in range_constexpr(2)
                    ]
                    acc_dt_out = yield acc_next
                cur_acc = [acc_dt_out[i] for i in range_constexpr(8)]
            acc_final = yield cur_acc

        for kb in range_constexpr(4):
            for d_blk in range_constexpr(2):
                v = acc_final[kb * 2 + d_blk]
                d_col = wave * 32 + d_blk * 16 + lane_row
                for e in range_constexpr(4):
                    k_loc = kb * 16 + lane_grp * 4 + e
                    fx.ptr_store(
                        v[e].to(fx.BFloat16),
                        q_lds_ptr + (k_loc * D_QUART + (d_col ^ (((k_loc >> 2) & 3) * 16))),
                    )
        gpu.barrier()

        for r_step in range_constexpr(4):
            k_loc = r_step * 16 + wave * 4 + h_sub
            c_swz = c_in_128 ^ (((k_loc >> 2) & 3) * 16)
            v8 = fx.ptr_load(q_lds_ptr + (k_loc * D_QUART + c_swz), result_type=v8bf_ty)
            kv_row = k0 + k_loc
            if kv_row < T_len:
                fx.generic_store(
                    dkv_base + fx.Int64(kv_row) * D_QK + fx.Int64(d_chunk_off + c_in_128),
                    v8,
                    nontemporal=True,
                )

        if const_expr(D_ROPE > 0):
            if bid_d == 3:
                if const_expr(D_ROPE == 64):
                    for r_step in range_constexpr(2):
                        r_k = k0 + (r_step * 256 + tid) // 8
                        r_c = (tid % 8) * 8
                        if r_k < T_len:
                            fx.generic_store(
                                dkv_base + fx.Int64(r_k) * D_QK + fx.Int64(D_V + r_c),
                                zero_v8bf,
                                nontemporal=True,
                            )
                else:
                    zero_bf = fx.BFloat16(0.0)
                    rope_total = 64 * D_ROPE
                    for i in range_constexpr((rope_total + 255) // 256):
                        idx_r = i * 256 + tid
                        if idx_r < rope_total:
                            r_k = k0 + (idx_r // D_ROPE)
                            r_c = idx_r % D_ROPE
                            if r_k < T_len:
                                fx.ptr_store(zero_bf, dkv_base + fx.Int64(r_k) * D_QK + fx.Int64(D_V + r_c))

    @flyc.jit
    def launch_dkv_swa_d256(
        Q: fx.Tensor,
        dO: fx.Tensor,
        dS_in: fx.Tensor,
        P_in: fx.Tensor,
        dKV_out: fx.Tensor,
        T_len: fx.Int32,
        K_len: fx.Int32,
        stream: fx.Stream = fx.Stream(None),  # noqa: B008
    ):
        n_kv_blk = (T_len + 63) // 64
        _bwd_dkv_swa_d256_kernel(Q, dO, dS_in, P_in, dKV_out, T_len, K_len).launch(
            grid=(n_kv_blk * 2, 1, 1), block=(256, 1, 1), stream=stream
        )

    @flyc.jit
    def launch_dkv_swa_d128(
        Q: fx.Tensor,
        dO: fx.Tensor,
        dS_in: fx.Tensor,
        P_in: fx.Tensor,
        dKV_out: fx.Tensor,
        T_len: fx.Int32,
        K_len: fx.Int32,
        stream: fx.Stream = fx.Stream(None),  # noqa: B008
    ):
        n_kv_blk = (T_len + 63) // 64
        _bwd_dkv_swa_d128_kernel(Q, dO, dS_in, P_in, dKV_out, T_len, K_len).launch(
            grid=(n_kv_blk * 4, 1, 1), block=(256, 1, 1), stream=stream
        )

    @flyc.kernel(known_block_size=[256, 1, 1])
    def _bwd_dkv_pool_d256_kernel(
        Q: fx.Tensor,
        dO: fx.Tensor,
        dS_in: fx.Tensor,
        P_in: fx.Tensor,
        Partial: fx.Tensor,
        T_len: fx.Int32,
        K_len: fx.Int32,
        npool: fx.Int32,
        cr_pool: fx.Int32,
        n_splits: fx.Int32,
        t_step: fx.Int32,
    ):
        """KV-centric 4-wave 80KB-LDS (2 WGs/CU) direct causal-pool dKV kernel.

        Each WG owns (t_split s, 64 pool blocks b0..b0+63, D_HALF=256).
        Reverse-order XCD-localized scheduling places all (b_tile, bid_d) of the same t_split
        on the same XCD (up to 8x L2 reuse on Q[t]/dO[t]) while balancing the causal triangle
        across all 8 XCDs and launching heavy splits first to avoid tail effects.
        """
        v8bf_ty = Vec.make_type(8, fx.BFloat16)

        lds = fx.SharedAllocator().allocate(SWAD256Shared).peek()
        q_lds_ptr = lds.q_lds.ptr
        do_lds_ptr = lds.do_lds.ptr
        ds_lds_ptr = lds.dsp_lds.ptr
        p_lds_ptr = lds.dsp_lds.ptr + 64 * 64

        tid = fx.Int32(gpu.thread_idx.x)
        wg_id = fx.Int32(gpu.block_idx.x)
        n_b_tiles = (npool + 63) // 64
        wgs_per_split = n_b_tiles * 2

        xcd = wg_id % 8
        loc = wg_id // 8
        s_loc = loc // wgs_per_split
        rem = loc % wgs_per_split
        s_id = (n_splits - 1) - (s_loc * 8 + xcd)
        b_tile = rem // 2
        bid_d = rem % 2

        b0 = b_tile * 64
        d_chunk_off = bid_d * D_HALF
        t_start = s_id * t_step
        t_end = t_start + t_step
        if t_end > T_len:
            t_end = T_len

        t_first_vis = (b0 + 1) * cr_pool - 1
        if t_start < t_first_vis:
            t_start = t_first_vis

        n_tok = t_end - t_start
        if n_tok > 0:
            wave = tid // 64
            lane = tid % 64
            lane_row = lane % 16
            lane_grp = lane // 16

            q_base = fx.get_iter(Q)
            do_base = fx.get_iter(dO)
            ds_base = fx.get_iter(dS_in)
            p_base = fx.get_iter(P_in)
            part_base = fx.get_iter(Partial)

            zero_v4f = fx.full(4, 0.0, fx.Float32)
            zero_v8bf = fx.full(8, 0.0, fx.BFloat16)

            h_sub = lane // 32
            c_in_256 = (lane % 32) * 8

            kl_ld0 = wave * 8 + (lane // 8)
            kl_ld1 = 32 + kl_ld0
            hc_ld = (lane % 8) * 8
            dsp_w_off0 = kl_ld0 * 64 + (hc_ld ^ (((kl_ld0 >> 1) & 7) * 8))
            dsp_w_off1 = kl_ld1 * 64 + (hc_ld ^ (((kl_ld1 >> 1) & 7) * 8))

            b_ld0 = b0 + kl_ld0
            b_ld1 = b0 + kl_ld1
            t_vis0 = (b_ld0 + 1) * cr_pool - 1
            t_vis1 = (b_ld1 + 1) * cr_pool - 1
            b0_in = b_ld0 < npool
            b1_in = b_ld1 < npool

            dsp_r_swz = ((lane_row >> 1) & 7) * 8
            dsp_r0_c = (lane_grp * 8) ^ dsp_r_swz
            dsp_r1_c = (32 + lane_grp * 8) ^ dsp_r_swz

            tr_atom = fx.make_copy_atom(rocdl.cdna4.LDSReadTrans16_64b(), fx.BFloat16)
            tr_layout = fx.make_layout(4, 1)
            tr_c_lane = (lane_row % 4) * 4

            r0_base = lane_grp * 8 + (lane_row // 4)
            r1_base = r0_base + 4
            swz0 = ((r0_base & 3) * 16) ^ (((r0_base >> 3) & 1) * 64) ^ (((r0_base >> 4) & 1) * 8)
            swz1 = swz0 ^ 64

            def _load_tr(base_ptr, d_blk, h_off=0):
                col_raw = wave * 64 + d_blk * 16 + tr_c_lane
                s0_v = fx.make_view(base_ptr + (r0_base * D_HALF + (col_raw ^ swz0) + h_off), tr_layout)
                d0_v = fx.make_rmem_tensor(tr_layout, fx.BFloat16)
                fx.copy(tr_atom, s0_v, d0_v)
                s1_v = fx.make_view(base_ptr + (r1_base * D_HALF + (col_raw ^ swz1) + h_off), tr_layout)
                d1_v = fx.make_rmem_tensor(tr_layout, fx.BFloat16)
                fx.copy(tr_atom, s1_v, d1_v)
                return Vec(d0_v.load()).shuffle(Vec(d1_v.load()), list(range(8)))

            acc_init = [zero_v4f for _ in range_constexpr(16)]
            for dt, st in range(0, n_tok, 1, init=acc_init):
                dkv_acc = [[st[kb * 4 + d_blk] for d_blk in range_constexpr(4)] for kb in range_constexpr(4)]
                t = t_start + fx.Int32(dt)

                q_tok = q_base + fx.Int64(t) * (H * D_QK) + fx.Int64(d_chunk_off + c_in_256)
                do_tok = do_base + fx.Int64(t) * (H * D_V) + fx.Int64(d_chunk_off + c_in_256)
                ds_tok = ds_base + fx.Int64(t) * fx.Int64(K_len) * H + fx.Int64(hc_ld)
                p_tok = p_base + fx.Int64(t) * fx.Int64(K_len) * H + fx.Int64(hc_ld)

                qvs = [
                    fx.ptr_load(q_tok + fx.Int64((r_step * 8 + wave * 2 + h_sub) * D_QK), result_type=v8bf_ty)
                    for r_step in range_constexpr(8)
                ]
                dovs = [
                    fx.ptr_load(do_tok + fx.Int64((r_step * 8 + wave * 2 + h_sub) * D_V), result_type=v8bf_ty)
                    for r_step in range_constexpr(8)
                ]
                dsv0 = zero_v8bf
                pv0 = zero_v8bf
                if b0_in & (t >= t_vis0):
                    dsv0 = fx.ptr_load(ds_tok + fx.Int64((128 + b_ld0) * H), result_type=v8bf_ty)
                    pv0 = fx.ptr_load(p_tok + fx.Int64((128 + b_ld0) * H), result_type=v8bf_ty)
                dsv1 = zero_v8bf
                pv1 = zero_v8bf
                if b1_in & (t >= t_vis1):
                    dsv1 = fx.ptr_load(ds_tok + fx.Int64((128 + b_ld1) * H), result_type=v8bf_ty)
                    pv1 = fx.ptr_load(p_tok + fx.Int64((128 + b_ld1) * H), result_type=v8bf_ty)

                for r_step in range_constexpr(8):
                    h_row = r_step * 8 + wave * 2 + h_sub
                    swz_h = (
                        ((h_row & 3) * 16)
                        ^ ((((h_row >> 2) ^ (h_row >> 3)) & 1) * 64)
                        ^ (((h_row >> 4) & 1) * 8)
                    )
                    swz_col = c_in_256 ^ swz_h
                    fx.ptr_store(qvs[r_step], q_lds_ptr + (h_row * D_HALF + swz_col))
                    fx.ptr_store(dovs[r_step], do_lds_ptr + (h_row * D_HALF + swz_col))

                fx.ptr_store(dsv0, ds_lds_ptr + dsp_w_off0)
                fx.ptr_store(pv0, p_lds_ptr + dsp_w_off0)
                fx.ptr_store(dsv1, ds_lds_ptr + dsp_w_off1)
                fx.ptr_store(pv1, p_lds_ptr + dsp_w_off1)
                gpu.barrier()

                ds0 = [
                    fx.ptr_load(ds_lds_ptr + ((kb * 16 + lane_row) * 64 + dsp_r0_c), result_type=v8bf_ty)
                    for kb in range_constexpr(4)
                ]
                p0 = [
                    fx.ptr_load(p_lds_ptr + ((kb * 16 + lane_row) * 64 + dsp_r0_c), result_type=v8bf_ty)
                    for kb in range_constexpr(4)
                ]
                q_frag = _load_tr(q_lds_ptr, 0, 0)
                for d_blk in range_constexpr(4):
                    do_frag = _load_tr(do_lds_ptr, d_blk, 0)
                    for kb in range_constexpr(4):
                        dkv_acc[kb][d_blk] = fx.Vector(
                            rocdl.mfma_f32_16x16x32_bf16(
                                T.vec(4, T.f32), [ds0[kb], q_frag, dkv_acc[kb][d_blk]]
                            )
                        )
                    if const_expr(d_blk < 3):
                        q_frag = _load_tr(q_lds_ptr, d_blk + 1, 0)
                    for kb in range_constexpr(4):
                        dkv_acc[kb][d_blk] = fx.Vector(
                            rocdl.mfma_f32_16x16x32_bf16(
                                T.vec(4, T.f32), [p0[kb], do_frag, dkv_acc[kb][d_blk]]
                            )
                        )

                ds1 = [
                    fx.ptr_load(ds_lds_ptr + ((kb * 16 + lane_row) * 64 + dsp_r1_c), result_type=v8bf_ty)
                    for kb in range_constexpr(4)
                ]
                p1 = [
                    fx.ptr_load(p_lds_ptr + ((kb * 16 + lane_row) * 64 + dsp_r1_c), result_type=v8bf_ty)
                    for kb in range_constexpr(4)
                ]
                h_off = 32 * D_HALF
                q_frag = _load_tr(q_lds_ptr, 0, h_off)
                for d_blk in range_constexpr(4):
                    do_frag = _load_tr(do_lds_ptr, d_blk, h_off)
                    for kb in range_constexpr(4):
                        dkv_acc[kb][d_blk] = fx.Vector(
                            rocdl.mfma_f32_16x16x32_bf16(
                                T.vec(4, T.f32), [ds1[kb], q_frag, dkv_acc[kb][d_blk]]
                            )
                        )
                    if const_expr(d_blk < 3):
                        q_frag = _load_tr(q_lds_ptr, d_blk + 1, h_off)
                    for kb in range_constexpr(4):
                        dkv_acc[kb][d_blk] = fx.Vector(
                            rocdl.mfma_f32_16x16x32_bf16(
                                T.vec(4, T.f32), [p1[kb], do_frag, dkv_acc[kb][d_blk]]
                            )
                        )
                gpu.barrier()

                acc_next = [dkv_acc[kb][d_blk] for kb in range_constexpr(4) for d_blk in range_constexpr(4)]
                acc_final = yield acc_next

            part_s = part_base + fx.Int64(s_id) * fx.Int64(npool) * D_V
            for kb in range_constexpr(4):
                for d_blk in range_constexpr(4):
                    v = acc_final[kb * 4 + d_blk]
                    d_col = d_chunk_off + wave * 64 + d_blk * 16 + lane_row
                    for e in range_constexpr(4):
                        b_row = b0 + kb * 16 + lane_grp * 4 + e
                        if b_row < npool:
                            fx.ptr_store(v[e], part_s + fx.Int64(b_row) * D_V + fx.Int64(d_col))

    @flyc.kernel(known_block_size=[64, 1, 1])
    def _dkv_pool_reduce_kernel(
        Partial: fx.Tensor,
        dKV_out: fx.Tensor,
        T_len: fx.Int32,
        npool: fx.Int32,
        cr_pool: fx.Int32,
        s_end: fx.Int32,
        t_step: fx.Int32,
    ):
        """Deterministically reduce Partial[s_first..s_end-1, b, :] -> dKV[T + b, :] bf16 + zero RoPE."""
        v4f_ty = Vec.make_type(4, fx.Float32)
        b = fx.Int32(gpu.block_idx.x)
        lane = fx.Int32(gpu.thread_idx.x)
        d_off = fx.Int64(lane * 8)

        part_base = fx.get_iter(Partial) + fx.Int64(b) * D_V + d_off
        s_stride = fx.Int64(npool) * D_V

        s_first = ((b + 1) * cr_pool - 1) // t_step
        zero_f = fx.Float32(0.0)
        st_init = [zero_f] * 8
        if s_first < s_end:
            for s, st in range(s_first, s_end, 1, init=st_init):
                p = part_base + fx.Int64(s) * s_stride
                v0 = fx.ptr_load(p, result_type=v4f_ty)
                v1 = fx.ptr_load(p + 4, result_type=v4f_ty)
                st_out = yield [
                    st[0] + v0[0],
                    st[1] + v0[1],
                    st[2] + v0[2],
                    st[3] + v0[3],
                    st[4] + v1[0],
                    st[5] + v1[1],
                    st[6] + v1[2],
                    st[7] + v1[3],
                ]
            st_init = [st_out[i] for i in range_constexpr(8)]

        out_v8 = Vec.from_elements([st_init[i].to(fx.BFloat16) for i in range_constexpr(8)], fx.BFloat16)
        dkv_row = fx.get_iter(dKV_out) + fx.Int64(T_len + b) * D_QK
        fx.generic_store(dkv_row + d_off, out_v8, nontemporal=True)
        if const_expr(D_ROPE > 0):
            if const_expr(D_ROPE == 64):
                if lane < 8:
                    zero_v8bf = fx.full(8, 0.0, fx.BFloat16)
                    fx.generic_store(dkv_row + fx.Int64(D_V + lane * 8), zero_v8bf, nontemporal=True)
            else:
                zero_bf = fx.BFloat16(0.0)
                for i in range_constexpr((D_ROPE + 63) // 64):
                    c = i * 64 + lane
                    if c < D_ROPE:
                        fx.ptr_store(zero_bf, dkv_row + fx.Int64(D_V + c))

    @flyc.jit
    def launch_dkv_pool_d256(
        Q: fx.Tensor,
        dO: fx.Tensor,
        dS_in: fx.Tensor,
        P_in: fx.Tensor,
        Partial: fx.Tensor,
        T_len: fx.Int32,
        K_len: fx.Int32,
        npool: fx.Int32,
        cr_pool: fx.Int32,
        n_splits: fx.Int32,
        t_step: fx.Int32,
        stream: fx.Stream = fx.Stream(None),  # noqa: B008
    ):
        n_b_tiles = (npool + 63) // 64
        _bwd_dkv_pool_d256_kernel(
            Q, dO, dS_in, P_in, Partial, T_len, K_len, npool, cr_pool, n_splits, t_step
        ).launch(grid=(n_splits * n_b_tiles * 2, 1, 1), block=(256, 1, 1), stream=stream)

    @flyc.jit
    def launch_dkv_pool_reduce(
        Partial: fx.Tensor,
        dKV_out: fx.Tensor,
        T_len: fx.Int32,
        npool: fx.Int32,
        cr_pool: fx.Int32,
        s_end: fx.Int32,
        t_step: fx.Int32,
        stream: fx.Stream = fx.Stream(None),  # noqa: B008
    ):
        _dkv_pool_reduce_kernel(Partial, dKV_out, T_len, npool, cr_pool, s_end, t_step).launch(
            grid=(npool, 1, 1), block=(64, 1, 1), stream=stream
        )

    @flyc.jit
    def launch_dsink_p1(
        Sink: fx.Tensor,
        LSE: fx.Tensor,
        Delta: fx.Tensor,
        Partial: fx.Tensor,
        T_len: fx.Int32,
        n_blk: fx.Int32,
        stream: fx.Stream = fx.Stream(None),  # noqa: B008
    ):
        _dsink_split_kernel(Sink, LSE, Delta, Partial, T_len).launch(
            grid=(n_blk, 1, 1), block=(256, 1, 1), stream=stream
        )

    @flyc.jit
    def launch_dsink_p2(
        Partial: fx.Tensor,
        dSink: fx.Tensor,
        n_blk: fx.Int32,
        stream: fx.Stream = fx.Stream(None),  # noqa: B008
    ):
        _dsink_final_kernel(Partial, dSink, n_blk).launch(grid=(1, 1, 1), block=(64, 1, 1), stream=stream)

    return (
        launch_dq,
        launch_fused,
        launch_dkv,
        launch_dkv_swa_d256,
        launch_dkv_swa_d128,
        launch_dkv_pool_d256,
        launch_dkv_pool_reduce,
        launch_gather,
        launch_bmerge,
        launch_cast,
        launch_dsink_p1,
        launch_dsink_p2,
    )


def _get_entry(H: int, D_V: int, D_QK: int):
    key = ("v2", H, D_V, D_QK)
    entry = _KERNEL_CACHE.get(key)
    if entry is None:
        (
            launch_dq,
            launch_fused,
            launch_dkv,
            launch_dkv_swa_d256,
            launch_dkv_swa_d128,
            launch_dkv_pool_d256,
            launch_dkv_pool_reduce,
            launch_gather,
            launch_bmerge,
            launch_cast,
            launch_dsink_p1,
            launch_dsink_p2,
        ) = _build_split_kernels(H, D_V, D_QK)
        entry = {
            "launch_dq": launch_dq,
            "launch_fused": launch_fused,
            "launch_dkv": launch_dkv,
            "launch_dkv_swa_d256": launch_dkv_swa_d256,
            "launch_dkv_swa_d128": launch_dkv_swa_d128,
            "launch_dkv_pool_d256": launch_dkv_pool_d256,
            "launch_dkv_pool_reduce": launch_dkv_pool_reduce,
            "launch_gather": launch_gather,
            "launch_bmerge": launch_bmerge,
            "launch_cast": launch_cast,
            "launch_dsink_p1": launch_dsink_p1,
            "launch_dsink_p2": launch_dsink_p2,
            "dq": None,
            "fused": None,
            "dkv": None,
            "dkv_swa_d256": None,
            "dkv_swa_d128": None,
            "dkv_pool_d256": None,
            "dkv_pool_reduce": None,
            "gather": None,
            "bmerge": None,
            "cast": None,
            "dsink_p1": None,
            "dsink_p2": None,
        }
        _KERNEL_CACHE[key] = entry
    return entry


def _run_or_compile(entry: dict, name: str, args: tuple):
    fn = entry[name]
    if fn is None:
        fn = flyc.compile(entry["launch_" + name], *args)
        entry[name] = fn
    fn(*args)


def _run_dsink(entry: dict, attn_sink, lse, delta, T_len: int, H: int, dev, stream):
    d_sink = torch.empty((H,), dtype=torch.float32, device=dev)
    n_blk = (T_len + 63) // 64
    partial = torch.empty((n_blk, H), dtype=torch.float32, device=dev)
    _run_or_compile(entry, "dsink_p1", (attn_sink, lse, delta, partial, T_len, n_blk, stream))
    _run_or_compile(entry, "dsink_p2", (partial, d_sink, n_blk, stream))
    return d_sink


def sparse_mla_bwd_v2_swa(q, kv, o, do, topk_indices, lse, attn_sink=None, kv_lora_rank=512, scale=None):
    """V2 KV-centric SWA backward for pure sliding-window (num_kv == T, topk == 128, H == 64).

    Eliminates the 17.2 GB Interm write+read roundtrip:
    1. _bwd_dq_ds_p_kernel computes dQ, delta, dS[T, 128, 64], P[T, 128, 64] (2.15 GB at T=64k).
    2. KV-centric _bwd_dkv_swa_d{128,256}_kernel accumulates dKV directly in fp32 and stores bf16.
    """
    T_len, H, D_QK = q.shape
    D_V = int(kv_lora_rank)
    K_len = topk_indices.shape[1]
    if scale is None:
        scale = 1.0 / math.sqrt(D_QK)

    kv_2d = kv.reshape(-1, D_QK)
    dev = q.device
    do_lora = do if (do.shape[-1] == D_V and do.is_contiguous()) else do[..., :D_V].contiguous()

    dq = torch.empty_like(q)
    dkv_2d = torch.empty((T_len, D_QK), dtype=kv.dtype, device=dev)
    delta = torch.empty((T_len, H), dtype=torch.float32, device=dev)
    ds_buf = torch.empty((T_len, K_len, H), dtype=torch.bfloat16, device=dev)
    p_buf = torch.empty((T_len, K_len, H), dtype=torch.bfloat16, device=dev)

    stream = fx.Stream(torch.cuda.current_stream(dev))
    entry = _get_entry(H, D_V, D_QK)

    _run_or_compile(
        entry,
        "dq",
        (
            q,
            kv_2d,
            o,
            do_lora,
            topk_indices,
            lse,
            delta,
            dq,
            ds_buf,
            p_buf,
            0,
            T_len,
            K_len,
            float(scale),
            1,
            stream,
        ),
    )
    swa_name = "dkv_swa_d128" if T_len <= 10240 else "dkv_swa_d256"
    _run_or_compile(entry, swa_name, (q, do_lora, ds_buf, p_buf, dkv_2d, T_len, K_len, stream))

    d_sink = (
        _run_dsink(entry, attn_sink, lse, delta, T_len, H, dev, stream) if attn_sink is not None else None
    )
    return dq, dkv_2d.unsqueeze(1), d_sink


def sparse_mla_bwd_v2_cr128(q, kv, o, do, topk_indices, lse, attn_sink=None, kv_lora_rank=512, scale=None):
    """V2 KV-centric SWA + direct causal-pool backward for deterministic HCA (cr>=64, H==64).

    Eliminates Interm, sort, and segmented gather completely:
    1. _bwd_dq_ds_p_kernel computes dQ, delta, dS[T, K, 64], P[T, K, 64].
    2. _bwd_dkv_swa_d{128,256}_kernel writes local window dKV[0:T] directly in bf16.
    3. _bwd_dkv_pool_d256_kernel + _dkv_pool_reduce_kernel writes pool dKV[T:T+npool] deterministically.
    """
    T_len, H, D_QK = q.shape
    D_V = int(kv_lora_rank)
    K_len = topk_indices.shape[1]
    if scale is None:
        scale = 1.0 / math.sqrt(D_QK)

    kv_2d = kv.reshape(-1, D_QK)
    num_kv = kv_2d.shape[0]
    npool = num_kv - T_len
    cr_pool = T_len // npool
    dev = q.device
    do_lora = do if (do.shape[-1] == D_V and do.is_contiguous()) else do[..., :D_V].contiguous()

    dq = torch.empty_like(q)
    dkv_2d = torch.empty((num_kv, D_QK), dtype=kv.dtype, device=dev)
    delta = torch.empty((T_len, H), dtype=torch.float32, device=dev)
    ds_buf = torch.empty((T_len, K_len, H), dtype=torch.bfloat16, device=dev)
    p_buf = torch.empty((T_len, K_len, H), dtype=torch.bfloat16, device=dev)

    # Choose n_splits (multiple of 8 for balanced XCD assignment) to keep tail effect tiny
    n_splits = 512 if T_len >= 49152 else (256 if T_len >= 12288 else 128)
    max_splits = max(8, ((T_len // 64) // 8) * 8)
    n_splits = min(n_splits, max_splits)
    t_step = (T_len + n_splits - 1) // n_splits
    s_end = (T_len + t_step - 1) // t_step
    partial = torch.empty((n_splits, npool, D_V), dtype=torch.float32, device=dev)

    stream = fx.Stream(torch.cuda.current_stream(dev))
    entry = _get_entry(H, D_V, D_QK)

    _run_or_compile(
        entry,
        "dq",
        (
            q,
            kv_2d,
            o,
            do_lora,
            topk_indices,
            lse,
            delta,
            dq,
            ds_buf,
            p_buf,
            0,
            T_len,
            K_len,
            float(scale),
            1,
            stream,
        ),
    )
    swa_name = "dkv_swa_d128" if T_len <= 10240 else "dkv_swa_d256"
    _run_or_compile(entry, swa_name, (q, do_lora, ds_buf, p_buf, dkv_2d, T_len, K_len, stream))
    _run_or_compile(
        entry,
        "dkv_pool_d256",
        (q, do_lora, ds_buf, p_buf, partial, T_len, K_len, npool, cr_pool, n_splits, t_step, stream),
    )
    _run_or_compile(
        entry,
        "dkv_pool_reduce",
        (partial, dkv_2d, T_len, npool, cr_pool, s_end, t_step, stream),
    )

    d_sink = (
        _run_dsink(entry, attn_sink, lse, delta, T_len, H, dev, stream) if attn_sink is not None else None
    )
    return dq, dkv_2d.unsqueeze(1), d_sink


def run_fused_dq_interm(q, kv, o, do, topk_indices, lse, delta, dq, interm, scale, stream):
    """Run the V2 fused dQ + dKV_interm kernel (producing dq, delta, and interm in one pass)."""
    T_len, H, D_QK = q.shape
    D_V = interm.shape[-1]
    K_len = topk_indices.shape[1]
    kv_2d = kv.reshape(-1, D_QK)
    do_lora = do if (do.shape[-1] == D_V and do.is_contiguous()) else do[..., :D_V].contiguous()
    entry = _get_entry(H, D_V, D_QK)
    _run_or_compile(
        entry,
        "fused",
        (
            q,
            kv_2d,
            o,
            do_lora,
            topk_indices,
            lse,
            delta,
            dq,
            interm,
            0,
            T_len,
            K_len,
            float(scale),
            1,
            fx.Stream(stream),
        ),
    )


def sparse_mla_bwd_v2_split(
    q, kv, o, do, topk_indices, lse, attn_sink=None, kv_lora_rank=512, scale=None, use_fused=False
):
    """V2 backward (split or fused dQ+Interm) + deterministic segmented gather for H=64, D_V=512."""
    T_len, H, D_QK = q.shape
    D_V = int(kv_lora_rank)
    K_len = topk_indices.shape[1]
    if scale is None:
        scale = 1.0 / math.sqrt(D_QK)

    kv_2d = kv.reshape(-1, D_QK)
    num_kv = kv_2d.shape[0]
    dev = q.device
    do_lora = do if (do.shape[-1] == D_V and do.is_contiguous()) else do[..., :D_V].contiguous()

    dq = torch.empty_like(q)
    dkv_f32 = torch.empty((num_kv, D_V), dtype=torch.float32, device=dev)
    dkv_2d = torch.empty((num_kv, D_QK), dtype=kv.dtype, device=dev)
    delta = torch.empty((T_len, H), dtype=torch.float32, device=dev)

    t_chunk_max = max(1, min(T_len, _MAX_INTERM_SLOTS // max(K_len, 1)))
    interm = torch.empty((t_chunk_max, K_len, D_V), dtype=torch.bfloat16, device=dev)
    if not use_fused:
        ds_buf = torch.empty((t_chunk_max, K_len, H), dtype=torch.bfloat16, device=dev)
        p_buf = torch.empty((t_chunk_max, K_len, H), dtype=torch.bfloat16, device=dev)

    main_s = torch.cuda.current_stream(dev)
    aux_s = _AUX_STREAMS.get(dev)
    if aux_s is None:
        aux_s = torch.cuda.Stream(device=dev)
        _AUX_STREAMS[dev] = aux_s

    stream = fx.Stream(main_s)
    entry = _get_entry(H, D_V, D_QK)

    use_i16_sort = num_kv <= 32767

    max_n_total = t_chunk_max * K_len
    max_g_tile = 2048 if max_n_total >= 4 * 1024 * 1024 else (1024 if max_n_total >= 1024 * 1024 else 256)
    max_n_blocks = (max_n_total + max_g_tile - 1) // max_g_tile
    b_first_kv = torch.empty((max_n_blocks,), dtype=torch.int32, device=dev)
    b_last_kv = torch.empty((max_n_blocks,), dtype=torch.int32, device=dev)
    b_first_val = torch.empty((max_n_blocks, D_V), dtype=torch.float32, device=dev)
    b_last_val = torch.empty((max_n_blocks, D_V), dtype=torch.float32, device=dev)

    for chunk_idx, t_start in enumerate(range(0, T_len, t_chunk_max)):
        t_chunk = min(t_chunk_max, T_len - t_start)
        interm_slice = interm[:t_chunk]

        n_total = t_chunk * K_len
        use_ovl = n_total >= 512 * 1024

        if use_ovl:
            aux_s.wait_stream(main_s)
            with torch.cuda.stream(aux_s):
                if chunk_idx == 0:
                    dkv_f32.zero_()
                flat_topk = topk_indices[t_start : t_start + t_chunk].reshape(-1)
                if use_i16_sort:
                    sv16, si64 = torch.sort(flat_topk.to(torch.int16), stable=True)
                    sorted_kv = sv16.to(torch.int32)
                else:
                    sorted_kv, si64 = torch.sort(flat_topk, stable=True)
                inv_data = si64.to(torch.int32)
            if chunk_idx == 0:
                dkv_f32.record_stream(aux_s)
        elif chunk_idx == 0:
            dkv_f32.zero_()

        if use_fused:
            _run_or_compile(
                entry,
                "fused",
                (
                    q,
                    kv_2d,
                    o,
                    do_lora,
                    topk_indices,
                    lse,
                    delta,
                    dq,
                    interm_slice,
                    t_start,
                    t_chunk,
                    K_len,
                    float(scale),
                    0,
                    stream,
                ),
            )
        else:
            ds_slice = ds_buf[:t_chunk]
            p_slice = p_buf[:t_chunk]
            _run_or_compile(
                entry,
                "dq",
                (
                    q,
                    kv_2d,
                    o,
                    do_lora,
                    topk_indices,
                    lse,
                    delta,
                    dq,
                    ds_slice,
                    p_slice,
                    t_start,
                    t_chunk,
                    K_len,
                    float(scale),
                    0,
                    stream,
                ),
            )
            _run_or_compile(
                entry,
                "dkv",
                (q, do_lora, topk_indices, ds_slice, p_slice, interm_slice, t_start, t_chunk, K_len, stream),
            )

        if use_ovl:
            main_s.wait_stream(aux_s)
            sorted_kv.record_stream(main_s)
            inv_data.record_stream(main_s)
        else:
            flat_topk = topk_indices[t_start : t_start + t_chunk].reshape(-1)
            if use_i16_sort:
                sv16, si64 = torch.sort(flat_topk.to(torch.int16), stable=True)
                sorted_kv = sv16.to(torch.int32)
            else:
                sorted_kv, si64 = torch.sort(flat_topk, stable=True)
            inv_data = si64.to(torch.int32)

        g_tile = 2048 if n_total >= 4 * 1024 * 1024 else (1024 if n_total >= 1024 * 1024 else 256)
        n_blocks = (n_total + g_tile - 1) // g_tile
        if n_blocks > b_first_kv.shape[0]:
            b_first_kv = torch.empty((n_blocks,), dtype=torch.int32, device=dev)
            b_last_kv = torch.empty((n_blocks,), dtype=torch.int32, device=dev)
            b_first_val = torch.empty((n_blocks, D_V), dtype=torch.float32, device=dev)
            b_last_val = torch.empty((n_blocks, D_V), dtype=torch.float32, device=dev)

        is_first = 1 if chunk_idx == 0 else 0
        _run_or_compile(
            entry,
            "gather",
            (
                interm_slice,
                sorted_kv,
                inv_data,
                dkv_f32,
                b_first_kv,
                b_first_val,
                b_last_kv,
                b_last_val,
                n_total,
                g_tile,
                is_first,
                stream,
            ),
        )
        _run_or_compile(
            entry,
            "bmerge",
            (b_first_kv, b_first_val, b_last_kv, b_last_val, dkv_f32, n_blocks, is_first, stream),
        )

    _run_or_compile(entry, "cast", (dkv_f32, dkv_2d, num_kv, stream))
    d_sink = (
        _run_dsink(entry, attn_sink, lse, delta, T_len, H, dev, stream) if attn_sink is not None else None
    )
    return dq, dkv_2d.unsqueeze(1), d_sink
