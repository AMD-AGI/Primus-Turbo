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

"""The closed-form dkv kernels of the 64-head DeepSeek-V4 sparse-MLA backward (sparse_mla_bwd_v2.py): the
window-only layers and the window plus a cr=128 pool."""

import flydsl.compiler as flyc
import flydsl.expr as fx
from flydsl.expr import const_expr, gpu, range_constexpr, rocdl
from flydsl.expr.typing import T
from flydsl.expr.typing import Vector as Vec

from primus_turbo.flydsl.utils import buffer_ops


def build_band_kernels(H: int, D_V: int, D_QK: int, num_hg: int = 1):
    """The window (swa) and pool dkv kernels and their launchers."""
    assert H == 64 and D_V == 512 and D_QK >= D_V and num_hg in (1, 2)
    D_ROPE = D_QK - D_V
    H_TOT = H * num_hg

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

        dkv_base = fx.get_iter(dKV_out)

        zero_v4f = fx.full(4, 0.0, fx.Float32)
        zero_v8bf = fx.full(8, 0.0, fx.BFloat16)

        h_sub = lane // 32

        kl_ld0 = wave * 8 + (lane // 8)
        kl_ld1 = 32 + kl_ld0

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

        # LDS byte bases + per-lane loop-invariant DMA source offsets (bytes).
        q_lds_i32 = fx.Int32(fx.ptrtoint(q_lds_ptr))
        do_lds_i32 = fx.Int32(fx.ptrtoint(do_lds_ptr))
        ds_lds_i32 = fx.Int32(fx.ptrtoint(ds_lds_ptr))
        p_lds_i32 = fx.Int32(fx.ptrtoint(p_lds_ptr))
        c_chunk = lane % 32

        def _swz_chunk(h):
            return ((h & 3) * 2) ^ ((((h >> 2) ^ (h >> 3)) & 1) * 8) ^ ((h >> 4) & 1)

        q_voffs = []
        do_voffs = []
        for r_step in range_constexpr(8):
            h_row = r_step * 8 + wave * 2 + h_sub
            ch = c_chunk ^ _swz_chunk(h_row)
            q_voffs.append(fx.Int32((h_row * D_QK + d_chunk_off + ch * 8) * 2))
            do_voffs.append(fx.Int32((h_row * D_V + d_chunk_off + ch * 8) * 2))
        dsp_col0 = ((lane % 8) ^ ((kl_ld0 >> 1) & 7)) * 8
        dsp_col1 = ((lane % 8) ^ ((kl_ld1 >> 1) & 7)) * 8

        def _dma(rsrc, lds_addr_i32, voff_bytes, soff_bytes, aux=0):
            lds_lane0 = rocdl.readfirstlane(T.i64, fx.Int64(lds_addr_i32).ir_value())
            lds_p = buffer_ops.create_llvm_ptr(lds_lane0, address_space=3)
            rocdl.raw_ptr_buffer_load_lds(rsrc, lds_p, fx.Int32(16), voff_bytes, soff_bytes, fx.Int32(0), aux)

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
                for hg_i in range_constexpr(num_hg):
                    q_rsrc = buffer_ops.create_buffer_resource(
                        Q,
                        max_size=False,
                        num_records_bytes=fx.Int64(n_tok) * fx.Int64(H_TOT * D_QK * 2)
                        - fx.Int64(hg_i * H * D_QK * 2),
                        base_byte_offset=fx.Int64(t_chunk_start) * fx.Int64(H_TOT * D_QK * 2)
                        + fx.Int64(hg_i * H * D_QK * 2),
                    )
                    do_rsrc = buffer_ops.create_buffer_resource(
                        dO,
                        max_size=False,
                        num_records_bytes=fx.Int64(n_tok) * fx.Int64(H_TOT * D_V * 2)
                        - fx.Int64(hg_i * H * D_V * 2),
                        base_byte_offset=fx.Int64(t_chunk_start) * fx.Int64(H_TOT * D_V * 2)
                        + fx.Int64(hg_i * H * D_V * 2),
                    )
                    dsp_hg_off = (fx.Int64(hg_i) * fx.Int64(T_len) + fx.Int64(t_chunk_start)) * fx.Int64(
                        K_len * H * 2
                    )
                    ds_rsrc = buffer_ops.create_buffer_resource(
                        dS_in,
                        max_size=False,
                        num_records_bytes=fx.Int64(n_tok) * fx.Int64(K_len * H * 2),
                        base_byte_offset=dsp_hg_off,
                    )
                    p_rsrc = buffer_ops.create_buffer_resource(
                        P_in,
                        max_size=False,
                        num_records_bytes=fx.Int64(n_tok) * fx.Int64(K_len * H * 2),
                        base_byte_offset=dsp_hg_off,
                    )
                    for dt, st in range(0, n_tok, 1, init=cur_acc):
                        dkv_acc = [
                            [st[kb * 4 + d_blk] for d_blk in range_constexpr(4)] for kb in range_constexpr(4)
                        ]
                        t = t_chunk_start + fx.Int32(dt)
                        t_loc = fx.Int32(dt)
                        r0 = 127 - t + k0

                        for r_step in range_constexpr(8):
                            _dma(
                                q_rsrc,
                                q_lds_i32 + (r_step * 8 + wave * 2) * 512,
                                q_voffs[r_step],
                                t_loc * fx.Int32(H_TOT * D_QK * 2),
                                1,
                            )
                        for r_step in range_constexpr(8):
                            _dma(
                                do_rsrc,
                                do_lds_i32 + (r_step * 8 + wave * 2) * 512,
                                do_voffs[r_step],
                                t_loc * fx.Int32(H_TOT * D_V * 2),
                                1,
                            )
                        r_a = r0 + kl_ld0
                        r_b = r0 + kl_ld1
                        ok_a = (r_a >= 0) & (r_a < 128)
                        ok_b = (r_b >= 0) & (r_b < 128)
                        voff_a = ok_a.select(fx.Int32((r_a * H + dsp_col0) * 2), fx.Int32(0x40000000))
                        voff_b = ok_b.select(fx.Int32((r_b * H + dsp_col1) * 2), fx.Int32(0x40000000))
                        dsp_soff = t_loc * fx.Int32(K_len * H * 2)
                        _dma(ds_rsrc, ds_lds_i32 + wave * 1024, voff_a, dsp_soff, 1)
                        _dma(p_rsrc, p_lds_i32 + wave * 1024, voff_a, dsp_soff, 1)
                        _dma(ds_rsrc, ds_lds_i32 + 4096 + wave * 1024, voff_b, dsp_soff, 1)
                        _dma(p_rsrc, p_lds_i32 + 4096 + wave * 1024, voff_b, dsp_soff, 1)
                        rocdl.s_waitcnt(vmcnt=0, lgkmcnt=0)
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

        dkv_base = fx.get_iter(dKV_out)

        zero_v4f = fx.full(4, 0.0, fx.Float32)
        zero_v8bf = fx.full(8, 0.0, fx.BFloat16)

        h_sub = lane // 16
        c_in_128 = (lane % 16) * 8

        kl_ld0 = wave * 8 + (lane // 8)
        kl_ld1 = 32 + kl_ld0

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

        # LDS byte bases + per-lane loop-invariant DMA source offsets (bytes).
        q_lds_i32 = fx.Int32(fx.ptrtoint(q_lds_ptr))
        do_lds_i32 = fx.Int32(fx.ptrtoint(do_lds_ptr))
        ds_lds_i32 = fx.Int32(fx.ptrtoint(ds_lds_ptr))
        p_lds_i32 = fx.Int32(fx.ptrtoint(p_lds_ptr))
        c_chunk = lane % 16

        def _swz_chunk(h):
            return ((h & 3) * 2) ^ ((((h >> 2) ^ (h >> 3)) & 1) * 8) ^ ((h >> 4) & 1)

        q_voffs = []
        do_voffs = []
        for r_step in range_constexpr(4):
            h_row = r_step * 16 + wave * 4 + h_sub
            ch = c_chunk ^ _swz_chunk(h_row)
            q_voffs.append(fx.Int32((h_row * D_QK + d_chunk_off + ch * 8) * 2))
            do_voffs.append(fx.Int32((h_row * D_V + d_chunk_off + ch * 8) * 2))
        dsp_col0 = ((lane % 8) ^ ((kl_ld0 >> 1) & 7)) * 8
        dsp_col1 = ((lane % 8) ^ ((kl_ld1 >> 1) & 7)) * 8

        def _dma(rsrc, lds_addr_i32, voff_bytes, soff_bytes, aux=0):
            lds_lane0 = rocdl.readfirstlane(T.i64, fx.Int64(lds_addr_i32).ir_value())
            lds_p = buffer_ops.create_llvm_ptr(lds_lane0, address_space=3)
            rocdl.raw_ptr_buffer_load_lds(rsrc, lds_p, fx.Int32(16), voff_bytes, soff_bytes, fx.Int32(0), aux)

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
                h_off = 32 * D_QUART
                for hg_i in range_constexpr(num_hg):
                    q_rsrc = buffer_ops.create_buffer_resource(
                        Q,
                        max_size=False,
                        num_records_bytes=fx.Int64(n_tok) * fx.Int64(H_TOT * D_QK * 2)
                        - fx.Int64(hg_i * H * D_QK * 2),
                        base_byte_offset=fx.Int64(t_chunk_start) * fx.Int64(H_TOT * D_QK * 2)
                        + fx.Int64(hg_i * H * D_QK * 2),
                    )
                    do_rsrc = buffer_ops.create_buffer_resource(
                        dO,
                        max_size=False,
                        num_records_bytes=fx.Int64(n_tok) * fx.Int64(H_TOT * D_V * 2)
                        - fx.Int64(hg_i * H * D_V * 2),
                        base_byte_offset=fx.Int64(t_chunk_start) * fx.Int64(H_TOT * D_V * 2)
                        + fx.Int64(hg_i * H * D_V * 2),
                    )
                    dsp_hg_off = (fx.Int64(hg_i) * fx.Int64(T_len) + fx.Int64(t_chunk_start)) * fx.Int64(
                        K_len * H * 2
                    )
                    ds_rsrc = buffer_ops.create_buffer_resource(
                        dS_in,
                        max_size=False,
                        num_records_bytes=fx.Int64(n_tok) * fx.Int64(K_len * H * 2),
                        base_byte_offset=dsp_hg_off,
                    )
                    p_rsrc = buffer_ops.create_buffer_resource(
                        P_in,
                        max_size=False,
                        num_records_bytes=fx.Int64(n_tok) * fx.Int64(K_len * H * 2),
                        base_byte_offset=dsp_hg_off,
                    )
                    for r_step in range_constexpr(4):
                        _dma(
                            q_rsrc,
                            q_lds_i32 + (r_step * 16 + wave * 4) * 256,
                            q_voffs[r_step],
                            fx.Int32(0),
                            1,
                        )
                    for r_step in range_constexpr(4):
                        _dma(
                            do_rsrc,
                            do_lds_i32 + (r_step * 16 + wave * 4) * 256,
                            do_voffs[r_step],
                            fx.Int32(0),
                            1,
                        )
                    r0_p = 127 - t_chunk_start + k0
                    r_a_p = r0_p + kl_ld0
                    r_b_p = r0_p + kl_ld1
                    ok_a_p = (r_a_p >= 0) & (r_a_p < 128)
                    ok_b_p = (r_b_p >= 0) & (r_b_p < 128)
                    voff_a_p = ok_a_p.select(fx.Int32((r_a_p * H + dsp_col0) * 2), fx.Int32(0x40000000))
                    voff_b_p = ok_b_p.select(fx.Int32((r_b_p * H + dsp_col1) * 2), fx.Int32(0x40000000))
                    _dma(ds_rsrc, ds_lds_i32 + wave * 1024, voff_a_p, fx.Int32(0), 1)
                    _dma(p_rsrc, p_lds_i32 + wave * 1024, voff_a_p, fx.Int32(0), 1)
                    _dma(ds_rsrc, ds_lds_i32 + 4096 + wave * 1024, voff_b_p, fx.Int32(0), 1)
                    _dma(p_rsrc, p_lds_i32 + 4096 + wave * 1024, voff_b_p, fx.Int32(0), 1)
                    for dt, st in range(0, n_tok, 1, init=cur_acc):
                        dkv_acc = [
                            [st[kb * 2 + d_blk] for d_blk in range_constexpr(2)] for kb in range_constexpr(4)
                        ]
                        rocdl.s_waitcnt(vmcnt=0, lgkmcnt=0)
                        gpu.barrier()
                        ds0 = [
                            fx.ptr_load(ds_lds_ptr + ((kb * 16 + lane_row) * 64 + dsp_r0_c), result_type=v8bf_ty)
                            for kb in range_constexpr(4)
                        ]
                        p0 = [
                            fx.ptr_load(p_lds_ptr + ((kb * 16 + lane_row) * 64 + dsp_r0_c), result_type=v8bf_ty)
                            for kb in range_constexpr(4)
                        ]
                        ds1 = [
                            fx.ptr_load(ds_lds_ptr + ((kb * 16 + lane_row) * 64 + dsp_r1_c), result_type=v8bf_ty)
                            for kb in range_constexpr(4)
                        ]
                        p1 = [
                            fx.ptr_load(p_lds_ptr + ((kb * 16 + lane_row) * 64 + dsp_r1_c), result_type=v8bf_ty)
                            for kb in range_constexpr(4)
                        ]
                        qf0 = _load_tr(q_lds_ptr, 0, 0)
                        qf1 = _load_tr(q_lds_ptr, 1, 0)
                        df0 = _load_tr(do_lds_ptr, 0, 0)
                        df1 = _load_tr(do_lds_ptr, 1, 0)
                        qf0h = _load_tr(q_lds_ptr, 0, h_off)
                        qf1h = _load_tr(q_lds_ptr, 1, h_off)
                        df0h = _load_tr(do_lds_ptr, 0, h_off)
                        df1h = _load_tr(do_lds_ptr, 1, h_off)
                        gpu.barrier()
                        t_loc_n = fx.Int32(dt) + fx.Int32(1)
                        for r_step in range_constexpr(4):
                            _dma(
                                q_rsrc,
                                q_lds_i32 + (r_step * 16 + wave * 4) * 256,
                                q_voffs[r_step],
                                t_loc_n * fx.Int32(H_TOT * D_QK * 2),
                                1,
                            )
                        for r_step in range_constexpr(4):
                            _dma(
                                do_rsrc,
                                do_lds_i32 + (r_step * 16 + wave * 4) * 256,
                                do_voffs[r_step],
                                t_loc_n * fx.Int32(H_TOT * D_V * 2),
                                1,
                            )
                        r0_n = 127 - (t_chunk_start + t_loc_n) + k0
                        r_a_n = r0_n + kl_ld0
                        r_b_n = r0_n + kl_ld1
                        ok_a_n = (r_a_n >= 0) & (r_a_n < 128)
                        ok_b_n = (r_b_n >= 0) & (r_b_n < 128)
                        voff_a_n = ok_a_n.select(fx.Int32((r_a_n * H + dsp_col0) * 2), fx.Int32(0x40000000))
                        voff_b_n = ok_b_n.select(fx.Int32((r_b_n * H + dsp_col1) * 2), fx.Int32(0x40000000))
                        dsp_soff_n = t_loc_n * fx.Int32(K_len * H * 2)
                        _dma(ds_rsrc, ds_lds_i32 + wave * 1024, voff_a_n, dsp_soff_n, 1)
                        _dma(p_rsrc, p_lds_i32 + wave * 1024, voff_a_n, dsp_soff_n, 1)
                        _dma(ds_rsrc, ds_lds_i32 + 4096 + wave * 1024, voff_b_n, dsp_soff_n, 1)
                        _dma(p_rsrc, p_lds_i32 + 4096 + wave * 1024, voff_b_n, dsp_soff_n, 1)
                        for d_blk in range_constexpr(2):
                            q_frag = qf0 if const_expr(d_blk == 0) else qf1
                            do_frag = df0 if const_expr(d_blk == 0) else df1
                            for kb in range_constexpr(4):
                                dkv_acc[kb][d_blk] = fx.Vector(
                                    rocdl.mfma_f32_16x16x32_bf16(
                                        T.vec(4, T.f32), [ds0[kb], q_frag, dkv_acc[kb][d_blk]]
                                    )
                                )
                            for kb in range_constexpr(4):
                                dkv_acc[kb][d_blk] = fx.Vector(
                                    rocdl.mfma_f32_16x16x32_bf16(
                                        T.vec(4, T.f32), [p0[kb], do_frag, dkv_acc[kb][d_blk]]
                                    )
                                )
                        for d_blk in range_constexpr(2):
                            q_frag = qf0h if const_expr(d_blk == 0) else qf1h
                            do_frag = df0h if const_expr(d_blk == 0) else df1h
                            for kb in range_constexpr(4):
                                dkv_acc[kb][d_blk] = fx.Vector(
                                    rocdl.mfma_f32_16x16x32_bf16(
                                        T.vec(4, T.f32), [ds1[kb], q_frag, dkv_acc[kb][d_blk]]
                                    )
                                )
                            for kb in range_constexpr(4):
                                dkv_acc[kb][d_blk] = fx.Vector(
                                    rocdl.mfma_f32_16x16x32_bf16(
                                        T.vec(4, T.f32), [p1[kb], do_frag, dkv_acc[kb][d_blk]]
                                    )
                                )
                        acc_next = [
                            dkv_acc[kb][d_blk] for kb in range_constexpr(4) for d_blk in range_constexpr(2)
                        ]
                        acc_dt_out = yield acc_next
                    rocdl.s_waitcnt(vmcnt=0, lgkmcnt=0)
                    gpu.barrier()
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

                for hg_i in range_constexpr(num_hg):
                    q_tok = (
                        q_base
                        + fx.Int64(t) * (H_TOT * D_QK)
                        + fx.Int64(hg_i * H * D_QK + d_chunk_off + c_in_256)
                    )
                    do_tok = (
                        do_base
                        + fx.Int64(t) * (H_TOT * D_V)
                        + fx.Int64(hg_i * H * D_V + d_chunk_off + c_in_256)
                    )
                    dsp_t = fx.Int64(hg_i) * fx.Int64(T_len) + fx.Int64(t)
                    ds_tok = ds_base + dsp_t * fx.Int64(K_len) * H + fx.Int64(hc_ld)
                    p_tok = p_base + dsp_t * fx.Int64(K_len) * H + fx.Int64(hc_ld)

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

    return launch_dkv_swa_d256, launch_dkv_swa_d128, launch_dkv_pool_d256, launch_dkv_pool_reduce
