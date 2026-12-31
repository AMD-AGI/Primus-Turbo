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

"""Two-kernel 2-WG/CU split of the window-only (K_len <= 128) dQ/P/dS work of the 64-head DeepSeek-V4
sparse-MLA backward (sparse_mla_bwd_v2.py).

Kernel A (_bwd_dq_swa_dsp_kernel: 4 waves x 16 heads, 64 KB LDS) computes P = exp2(S*scale - lse), the exact
fp32 delta = sum_k P_k dP_k, and dS = P * scale * (dP - delta).  Kernel B (_bwd_dq_swa_dq_kernel: 4 waves =
2 head groups x 2 d halves, 72 KB LDS) accumulates dQ = dS @ K.  Both gather K[64, 512] one 64-key tile at a
time through a bounded buffer resource with buffer_load_lds DMA; kernel B stages dS[64, 64] in 8 KB LDS and
reads both operands through ds_read_tr16.  Both fit 2 workgroups per CU (8 waves/CU, 2 waves/SIMD)."""

import flydsl.compiler as flyc
import flydsl.expr as fx
from flydsl.expr import const_expr, gpu, range_constexpr, rocdl
from flydsl.expr.typing import T
from flydsl.expr.typing import Vector as Vec

from primus_turbo.flydsl.utils import buffer_ops

_LOG2E = 1.4426950408889634


def build_swa_kernels(H: int, D_V: int, D_QK: int, num_hg: int = 1):
    """The two window-only (K_len <= 128) dQ/P/dS kernels and their launchers."""
    assert H == 64 and D_V == 512 and D_QK >= D_V and num_hg in (1, 2)
    D_ROPE = D_QK - D_V
    H_TOT = H * num_hg

    @fx.struct
    class DSPShared:
        k_lds: fx.Array[fx.BFloat16, 64 * D_V, 16]  # 64 KB: K[64, 512]

    @fx.struct
    class DQShared:
        k_lds: fx.Array[fx.BFloat16, 64 * D_V, 16]  # 64 KB: K[64, 512] (epilogue: dQ staging)
        ds_lds: fx.Array[fx.BFloat16, 64 * H, 16]  # 8 KB: dS[64, 64]

    @flyc.kernel(known_block_size=[256, 1, 1])
    def _bwd_dq_swa_dsp_kernel(
        Q: fx.Tensor,
        KV: fx.Tensor,
        dO: fx.Tensor,
        TopK: fx.Tensor,
        LSE: fx.Tensor,
        Delta: fx.Tensor,
        dS_out: fx.Tensor,
        P_out: fx.Tensor,
        t_start: fx.Int32,
        t_chunk: fx.Int32,
        K_len: fx.Int32,
        num_kv: fx.Int32,
        scale: fx.Float32,
    ):
        """P, dS and the exact fp32 delta for K_len <= 128 (64 KB LDS, 4 waves x 16 heads)."""
        v8bf_ty = Vec.make_type(8, fx.BFloat16)
        lds = fx.SharedAllocator().allocate(DSPShared).peek()
        k0_ptr = lds.k_lds.ptr
        k0_lds_i32 = fx.Int32(fx.ptrtoint(k0_ptr))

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
        do_tok = fx.get_iter(dO) + tok64 * (H_TOT * D_V) + fx.Int64(hg_off * D_V)
        topk_tok = fx.get_iter(TopK) + tok64 * fx.Int64(K_len)
        lse_tok = fx.get_iter(LSE) + tok64 * H_TOT + fx.Int64(hg_off)
        delta_tok = fx.get_iter(Delta) + tok64 * H_TOT + fx.Int64(hg_off)
        dsp_base_t = (fx.Int64(hg_id) * fx.Int64(t_chunk) + fx.Int64(local_t)) if const_expr(num_hg == 2) else fx.Int64(local_t)
        ds_tok = fx.get_iter(dS_out) + dsp_base_t * fx.Int64(K_len) * H
        p_tok = fx.get_iter(P_out) + dsp_base_t * fx.Int64(K_len) * H

        zero_f = fx.Float32(0.0)
        zero_v4f = fx.full(4, 0.0, fx.Float32)
        c_log2e = fx.Float32(_LOG2E)
        lse_floor = fx.Float32(-3.0e38)

        h_own = wave * 16 + lane_row
        # topk indices and LSE are independent of everything in Phase 0: issue them first so their
        # latency hides behind the Q/dO loads and LDS staging instead of showing before the K gather.
        k_chk0 = fx.Int32(-1)
        if lane < K_len:
            k_chk0 = fx.ptr_load(topk_tok + fx.Int64(lane))
        k_chk1 = fx.Int32(-1)
        if 64 + lane < K_len:
            k_chk1 = fx.ptr_load(topk_tok + fx.Int64(64 + lane))
        lse_raw = fx.ptr_load(lse_tok + fx.Int64(h_own))
        lse_h = (lse_raw > lse_floor).select(lse_raw, lse_floor)

        # Phase 0: issue all 16 Q and 16 dO global loads before the first LDS store, then stage Q and
        # dO through the 64 KB K buffer with 2x8 full-row coalesced bursts and a 3-bit XOR swizzle.
        # Each wave writes and reads only rows [wave*16, wave*16+16), so the LDS store->load pairs need
        # only s_waitcnt lgkmcnt(0), not a workgroup barrier; one barrier before the K gather covers
        # the cross-wave LDS reuse (the K DMA writes rows round-robin across the four waves).
        swz_h_own = (h_own & 15) * 8
        qvs = [None] * 16
        dovs = [None] * 16
        for r2 in range_constexpr(2):
            r_base = r2 * 8
            for ru in range_constexpr(8):
                h_row = wave * 16 + r_base + ru
                qvs[r_base + ru] = fx.generic_load(
                    q_tok + fx.Int64(h_row * D_QK + lane * 8),
                    dtype=fx.BFloat16,
                    count=8,
                    nontemporal=True,
                )
        for r2 in range_constexpr(2):
            r_base = r2 * 8
            for ru in range_constexpr(8):
                h_row = wave * 16 + r_base + ru
                dovs[r_base + ru] = fx.generic_load(
                    do_tok + fx.Int64(h_row * D_V + lane * 8),
                    dtype=fx.BFloat16,
                    count=8,
                    nontemporal=True,
                )
        for r2 in range_constexpr(2):
            r_base = r2 * 8
            for ru in range_constexpr(8):
                h_row = wave * 16 + r_base + ru
                swz_col = (lane * 8) ^ ((h_row & 15) * 8)
                fx.ptr_store(qvs[r_base + ru], k0_ptr + (h_row * D_V + swz_col))
        rocdl.s_waitcnt(lgkmcnt=0)
        q_reg = [None] * 16
        for ds_i in range_constexpr(16):
            d0 = ds_i * 32 + lane_grp * 8
            q_reg[ds_i] = fx.ptr_load(k0_ptr + (h_own * D_V + (d0 ^ swz_h_own)), result_type=v8bf_ty)
        rocdl.s_waitcnt(lgkmcnt=0)
        for r2 in range_constexpr(2):
            r_base = r2 * 8
            for ru in range_constexpr(8):
                h_row = wave * 16 + r_base + ru
                swz_col = (lane * 8) ^ ((h_row & 15) * 8)
                fx.ptr_store(dovs[r_base + ru], k0_ptr + (h_row * D_V + swz_col))
        rocdl.s_waitcnt(lgkmcnt=0)
        do_reg = [None] * 16
        for ds_i in range_constexpr(16):
            d0 = ds_i * 32 + lane_grp * 8
            do_reg[ds_i] = fx.ptr_load(k0_ptr + (h_own * D_V + (d0 ^ swz_h_own)), result_type=v8bf_ty)
        rocdl.s_waitcnt(lgkmcnt=0)
        gpu.barrier()

        # K gather: one 64-key x 512-dim tile per pass through a bounded buffer resource; a -1 slot's
        # unsigned byte offset is past num_kv_bytes, so the hardware zero-fills it.
        num_kv_bytes = num_kv * fx.Int32(D_QK * 2)
        kv_rsrc = buffer_ops.create_buffer_resource(KV, max_size=False, num_records_bytes=num_kv_bytes)
        lds_ptr_ty = fx.PointerType.get(fx.Int8.ir_type, fx.AddressSpace.Shared, 16)
        row_bytes_i32 = fx.Int32(D_QK * 2)
        wave_s = fx.Int32(rocdl.readfirstlane(T.i32, wave.ir_value()))
        lane_swz = lane ^ ((wave_s & fx.Int32(3)) << fx.Int32(1))

        def _issue_k_dma(soff_vec):
            for r_step in range_constexpr(16):
                lk = wave_s + r_step * 4
                soff = fx.Int32(rocdl.readlane(T.i32, soff_vec, lk))
                sl = (((r_step ^ (r_step >> 1)) & 1) << 3) ^ ((r_step >> 2) & 1)
                voff = (lane_swz ^ fx.Int32(sl)) << fx.Int32(4)
                dst_p = fx.inttoptr(lds_ptr_ty, k0_lds_i32 + lk * fx.Int32(D_V * 2)).llvm_ptr
                rocdl.raw_ptr_buffer_load_lds(kv_rsrc, dst_p, fx.Int32(16), voff, soff, fx.Int32(0), 0)

        k_r0 = (lane_row // 4) * 8 + (lane_row % 4)
        swz_k0 = ((k_r0 & 3) * 16) ^ (((k_r0 >> 3) & 1) * 64) ^ (((k_r0 >> 4) & 1) * 8)
        s_off0 = [k_r0 * D_V + ((s * 32 + lane_grp * 8) ^ swz_k0) for s in range_constexpr(4)]
        scale_log2e = scale * c_log2e
        neg_lse_log2e = (zero_f - lse_h) * c_log2e

        pdp_acc = [zero_f]
        dp_keep = []
        p_keep = []
        k_chks = [k_chk0, k_chk1]
        # Per-row byte offsets for the K gather precomputed once across the 64 lanes (one
        # multiply/select for all rows, then one readlane per DMA instruction).
        soff_vs = [(k_chk >= 0).select(k_chk * row_bytes_i32, num_kv_bytes) for k_chk in k_chks]
        for t in range_constexpr(2):
            k_chk_t = k_chks[t]
            vmask = fx.Int64(rocdl.ballot(T.i64, fx.Boolean(k_chk_t >= 0).ir_value()))
            _issue_k_dma(soff_vs[t])
            rocdl.s_waitcnt(vmcnt=0, lgkmcnt=0)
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
                # P_out direct from registers: each 2-byte store writes 4 keys x 16 contiguous heads.
                if k_base_g < K_len:
                    p_base = p_tok + fx.Int64(k_base_g * H + h_own)
                    for e in range_constexpr(4):
                        fx.ptr_store(p_row[e], p_base + fx.Int64(e * H))
                        fx.ptr_store(p_row[4 + e], p_base + fx.Int64((4 + e) * H))
                dp_keep.append((dp0, dp1))
                p_keep.append(p_row)

            if const_expr(t == 0):
                gpu.barrier()  # all waves are done with this K tile before the next DMA overwrites it

        # Exact fp32 delta: sum the 4 lane groups (shuffle_xor 16 and 32) of the per-lane partials.
        pdp_h = fx.Float32(pdp_acc[0])
        pdp_h = pdp_h + fx.gpu.shuffle_xor(pdp_h, 16, 64)
        pdp_h = pdp_h + fx.gpu.shuffle_xor(pdp_h, 32, 64)
        if lane_grp == 0:
            fx.ptr_store(pdp_h, delta_tok + fx.Int64(h_own))
        neg_scale_delta = (zero_f - scale) * pdp_h

        # dS = P * scale * (dP - delta) from the pass-1 dP registers.
        for t in range_constexpr(2):
            for kh in range_constexpr(2):
                dp0, dp1 = dp_keep[t * 2 + kh]
                p_row = p_keep[t * 2 + kh]
                ds_elems = [None] * 8
                k_base_g = t * 64 + kh * 32 + lane_grp * 8
                for e in range_constexpr(4):
                    p0_v = p_row[e].to(fx.Float32)
                    ds_elems[e] = (p0_v * (dp0[e] * scale + neg_scale_delta)).to(fx.BFloat16)
                    p1_v = p_row[4 + e].to(fx.Float32)
                    ds_elems[4 + e] = (p1_v * (dp1[e] * scale + neg_scale_delta)).to(fx.BFloat16)
                if k_base_g < K_len:
                    ds_base = ds_tok + fx.Int64(k_base_g * H + h_own)
                    for e in range_constexpr(4):
                        fx.ptr_store(ds_elems[e], ds_base + fx.Int64(e * H))
                        fx.ptr_store(ds_elems[4 + e], ds_base + fx.Int64((4 + e) * H))

    @flyc.jit
    def launch_dq_swa_dsp(
        Q: fx.Tensor,
        KV: fx.Tensor,
        dO: fx.Tensor,
        TopK: fx.Tensor,
        LSE: fx.Tensor,
        Delta: fx.Tensor,
        dS_out: fx.Tensor,
        P_out: fx.Tensor,
        t_start: fx.Int32,
        t_chunk: fx.Int32,
        K_len: fx.Int32,
        num_kv: fx.Int32,
        scale: fx.Float32,
        stream: fx.Stream = fx.Stream(None),  # noqa: B008
    ):
        _bwd_dq_swa_dsp_kernel(
            Q, KV, dO, TopK, LSE, Delta, dS_out, P_out, t_start, t_chunk, K_len, num_kv, scale
        ).launch(grid=(t_chunk * num_hg, 1, 1), block=(256, 1, 1), stream=stream)

    # Keep the LDS prefetch schedule in the MFMA loops instead of the high-register-pressure
    # reschedule pass, which serialized the kh=1 K reads behind s_waitcnt lgkmcnt(0).
    launch_dq_swa_dsp.compile_hints["llvm_options"] = {
        "amdgpu-disable-unclustered-high-rp-reschedule": True,
    }

    @flyc.kernel(known_block_size=[256, 1, 1])
    def _bwd_dq_swa_dq_kernel(
        KV: fx.Tensor,
        TopK: fx.Tensor,
        dS_in: fx.Tensor,
        dQ: fx.Tensor,
        t_start: fx.Int32,
        t_chunk: fx.Int32,
        K_len: fx.Int32,
        num_kv: fx.Int32,
    ):
        """dQ = dS @ K for K_len <= 128: 4 waves = 2 head groups x 2 d halves, 72 KB LDS."""
        v8bf_ty = Vec.make_type(8, fx.BFloat16)
        lds = fx.SharedAllocator().allocate(DQShared).peek()
        k0_ptr = lds.k_lds.ptr
        ds_lds_ptr = lds.ds_lds.ptr
        k0_lds_i32 = fx.Int32(fx.ptrtoint(k0_ptr))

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
        hg = wave // 2  # head group (32 heads each)
        dh = wave % 2  # d half (256 latent columns each)

        topk_tok = fx.get_iter(TopK) + tok64 * fx.Int64(K_len)
        dsp_base_t = (fx.Int64(hg_id) * fx.Int64(t_chunk) + fx.Int64(local_t)) if const_expr(num_hg == 2) else fx.Int64(local_t)
        ds_tok = fx.get_iter(dS_in) + dsp_base_t * fx.Int64(K_len) * H
        dq_tok = fx.get_iter(dQ) + tok64 * (H_TOT * D_QK) + fx.Int64(hg_off * D_QK)

        zero_v4f = fx.full(4, 0.0, fx.Float32)
        zero_v8bf = fx.full(8, 0.0, fx.BFloat16)

        k_chk0 = fx.Int32(-1)
        if lane < K_len:
            k_chk0 = fx.ptr_load(topk_tok + fx.Int64(lane))
        k_chk1 = fx.Int32(-1)
        if 64 + lane < K_len:
            k_chk1 = fx.ptr_load(topk_tok + fx.Int64(64 + lane))
        # dQ's rope columns are always zero: issue their stores up front so they drain while the
        # K gather / MFMAs run instead of extending the epilogue's dQ store burst.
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

        num_kv_bytes = num_kv * fx.Int32(D_QK * 2)
        kv_rsrc = buffer_ops.create_buffer_resource(KV, max_size=False, num_records_bytes=num_kv_bytes)
        lds_ptr_ty = fx.PointerType.get(fx.Int8.ir_type, fx.AddressSpace.Shared, 16)
        row_bytes_i32 = fx.Int32(D_QK * 2)
        wave_s = fx.Int32(rocdl.readfirstlane(T.i32, wave.ir_value()))
        lane_swz = lane ^ ((wave_s & fx.Int32(3)) << fx.Int32(1))

        def _issue_k_dma(soff_vec):
            for r_step in range_constexpr(16):
                lk = wave_s + r_step * 4
                soff = fx.Int32(rocdl.readlane(T.i32, soff_vec, lk))
                sl = (((r_step ^ (r_step >> 1)) & 1) << 3) ^ ((r_step >> 2) & 1)
                voff = (lane_swz ^ fx.Int32(sl)) << fx.Int32(4)
                dst_p = fx.inttoptr(lds_ptr_ty, k0_lds_i32 + lk * fx.Int32(D_V * 2)).llvm_ptr
                rocdl.raw_ptr_buffer_load_lds(kv_rsrc, dst_p, fx.Int32(16), voff, soff, fx.Int32(0), 0)

        tr_atom = fx.make_copy_atom(rocdl.cdna4.LDSReadTrans16_64b(), fx.BFloat16)
        tr_layout = fx.make_layout(4, 1)
        tr_r0 = lane_grp * 8 + (lane_row // 4)
        tr_c_lane = (lane_row % 4) * 4
        tr_swz0 = ((tr_r0 & 3) * 16) ^ (((tr_r0 >> 3) & 1) * 64) ^ (((tr_r0 >> 4) & 1) * 8)
        dq_off0 = [tr_r0 * D_V + ((d * 16 + tr_c_lane) ^ tr_swz0) for d in range_constexpr(8)]

        def _load_k_tr(dt, k_off_kh):
            # d_idx = dh * 16 + dt: dt is a compile-time constant, so the 16-dim tile's column chunk
            # (dt % 8) indexes dq_off0 statically and the d-half offset stays a dynamic constant.
            col_hi_off = (dh * 2 + dt // 8) * 128 + k_off_kh
            s0_v = fx.make_view(k0_ptr + (dq_off0[dt % 8] + col_hi_off), tr_layout)
            d0_v = fx.make_rmem_tensor(tr_layout, fx.BFloat16)
            fx.copy(tr_atom, s0_v, d0_v)
            s1_v = fx.make_view(k0_ptr + (dq_off0[(dt % 8) ^ 4] + (4 * D_V + col_hi_off)), tr_layout)
            d1_v = fx.make_rmem_tensor(tr_layout, fx.BFloat16)
            fx.copy(tr_atom, s1_v, d1_v)
            return Vec(d0_v.load()).shuffle(Vec(d1_v.load()), list(range(8)))

        def _load_ds_tr(hb, kh):
            # dS[64 keys, 64 heads] in 8 KB LDS: the row swizzle cancels the write swizzle, so the
            # 16x16 ds_read_tr16 tiles yield A[16 heads x 32 keys] with keys 8*g..8*g+7 per lane.
            row0 = kh * 32 + tr_r0
            swz0 = (((row0 >> 1) ^ (row0 >> 3)) & 7) * 8
            s0_v = fx.make_view(ds_lds_ptr + (row0 * H + ((hb * 16 + tr_c_lane) ^ swz0)), tr_layout)
            d0_v = fx.make_rmem_tensor(tr_layout, fx.BFloat16)
            fx.copy(tr_atom, s0_v, d0_v)
            row1 = row0 + 4
            swz1 = (((row1 >> 1) ^ (row1 >> 3)) & 7) * 8
            s1_v = fx.make_view(ds_lds_ptr + (row1 * H + ((hb * 16 + tr_c_lane) ^ swz1)), tr_layout)
            d1_v = fx.make_rmem_tensor(tr_layout, fx.BFloat16)
            fx.copy(tr_atom, s1_v, d1_v)
            return Vec(d0_v.load()).shuffle(Vec(d1_v.load()), list(range(8)))

        ds_r_in8 = tid // 8  # 0..31
        ds_c64 = (tid % 8) * 8  # 0, 8, ..., 56

        acc = [zero_v4f for _ in range_constexpr(32)]
        k_chks = [k_chk0, k_chk1]
        # Per-row byte offsets for the K gather precomputed once across the 64 lanes (one
        # multiply/select for all rows, then one readlane per DMA instruction), as in kernel A.
        soff_vs = [(k_chk >= 0).select(k_chk * row_bytes_i32, num_kv_bytes) for k_chk in k_chks]
        for t in range_constexpr(2):
            _issue_k_dma(soff_vs[t])
            # Issue both dS global loads before storing either, so the second HBM load is not
            # serialized behind the K gather by the first ds_write's waitcnt.
            dsv = [None] * 2
            for r2 in range_constexpr(2):
                row = r2 * 32 + ds_r_in8
                g_row = t * 64 + row
                v = zero_v8bf
                if g_row < K_len:
                    v = fx.generic_load(
                        ds_tok + fx.Int64(g_row * H + ds_c64), dtype=fx.BFloat16, count=8, nontemporal=True
                    )
                dsv[r2] = v
            # Stage this 64-key x 64-head dS tile in 8 KB LDS (8-element chunk swizzle by row).
            for r2 in range_constexpr(2):
                row = r2 * 32 + ds_r_in8
                swz_ds = (((row >> 1) ^ (row >> 3)) & 7) * 8
                fx.ptr_store(dsv[r2], ds_lds_ptr + (row * H + (ds_c64 ^ swz_ds)))
            rocdl.s_waitcnt(vmcnt=0, lgkmcnt=0)
            gpu.barrier()

            for kh in range_constexpr(2):
                k_off_kh = kh * 32 * D_V
                # dQ^T = K^T @ dS^T: the K block [16 dims x 32 keys] is the A operand and the dS block
                # [32 keys x 16 heads] the B operand, so a lane's 4 accumulators are 4 consecutive dims
                # of one head (D[4*g + e][lane16]) instead of 4 consecutive heads of one dim.
                b0 = _load_ds_tr(2 * hg, kh)
                b1 = _load_ds_tr(2 * hg + 1, kh)
                a_cur = _load_k_tr(0, k_off_kh)
                for dt in range_constexpr(16):
                    if const_expr(dt < 15):
                        a_nxt = _load_k_tr(dt + 1, k_off_kh)
                    acc[dt] = fx.Vector(rocdl.mfma_f32_16x16x32_bf16(T.vec(4, T.f32), [a_cur, b0, acc[dt]]))
                    acc[16 + dt] = fx.Vector(
                        rocdl.mfma_f32_16x16x32_bf16(T.vec(4, T.f32), [a_cur, b1, acc[16 + dt]])
                    )
                    if const_expr(dt < 15):
                        a_cur = a_nxt

            gpu.barrier()  # all waves are done with k_lds/ds_lds before the next tile overwrites them

        # Epilogue: each wave stages its 32-head x 256-dim quadrant (16 KB) in the reused 64 KB k_lds,
        # then all lanes store 512-byte full rows with 128-bit non-temporal stores; rope columns zeroed.
        # With dQ^T the lane's 4 accumulators are 4 consecutive dims of one head, so they pack into one
        # bf16x4 ds_write_b64 (32 writes/thread instead of 128 ds_write_b16).
        # LDS swizzle: 8-byte chunk c of row r -> c ^ (2*(r & 15)); the 16-byte reads use
        # p = c_chunk ^ (r & 15), so each 32-lane b64 write and each 16-lane b128 read covers all
        # 64 banks exactly once.
        wave_epi = k0_ptr + wave * (32 * 256)
        for ht in range_constexpr(2):
            for dt in range_constexpr(16):
                v = acc[ht * 16 + dt]
                h_local = ht * 16 + lane_row
                c_chunk8 = (dt * 4 + lane_grp) ^ (lane_row * 2)
                v4 = Vec.from_elements([v[0], v[1], v[2], v[3]], fx.Float32).to(fx.BFloat16)
                fx.ptr_store(v4, wave_epi + (h_local * 256 + c_chunk8 * 4))
        gpu.barrier()
        for r_step in range_constexpr(16):
            h_local = r_step * 2 + lane // 32
            c_chunk = lane % 32
            p_chunk = c_chunk ^ (h_local & 15)
            v8 = fx.ptr_load(wave_epi + (h_local * 256 + p_chunk * 8), result_type=v8bf_ty)
            fx.generic_store(
                dq_tok + fx.Int64((hg * 32 + h_local) * D_QK + dh * 256 + c_chunk * 8),
                v8,
                nontemporal=True,
            )

    @flyc.jit
    def launch_dq_swa_dq(
        KV: fx.Tensor,
        TopK: fx.Tensor,
        dS_in: fx.Tensor,
        dQ: fx.Tensor,
        t_start: fx.Int32,
        t_chunk: fx.Int32,
        K_len: fx.Int32,
        num_kv: fx.Int32,
        stream: fx.Stream = fx.Stream(None),  # noqa: B008
    ):
        _bwd_dq_swa_dq_kernel(KV, TopK, dS_in, dQ, t_start, t_chunk, K_len, num_kv).launch(
            grid=(t_chunk * num_hg, 1, 1), block=(256, 1, 1), stream=stream
        )

    return launch_dq_swa_dsp, launch_dq_swa_dq
