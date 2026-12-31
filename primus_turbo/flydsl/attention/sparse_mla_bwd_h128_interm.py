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

"""1-WG-per-token 128-head Interm kernel v4 (interm_h128_v3) for MI355X (gfx950) — HBM3E SoL design.

Upgrades over v3 (3.67 ms -> target ~2.6-2.8 ms @ 8k, approaching 2.44 ms HBM3E SoL):
  1. 128 KiB LDS union (1 WG/CU = 8 waves/CU = MAX occupancy at ~196 VGPRs anyway!):
     - Phase 0 stages ALL 128 rows of Q in 1 pass, then ALL 128 rows of dO in 1 pass (4 barriers vs 8).
     - Main loop uses 2-stage PING-PONG dsp_lds[2] (2 x 32 KiB = 64 KiB) + 16 KiB epi_lds = 80 KiB ->
       DELETES the tail s_barrier (ONLY 1 s_barrier per 64-slot tile!).
  2. Depth-1 software-pipelined (ds_b, p_b) across hs=0..3: hides tr16 latency behind the 8 MFMAs of hs!
  3. 0-BC XOR-swizzled wave_epi: removes 4-way bank conflicts on ds_write_b64 / ds_read_b128.
  4. need_topk skip (for tokens t >= K_len - 1, all slots are valid -> skips topk global load + ballot).
"""

import flydsl.compiler as flyc
import flydsl.expr as fx
from flydsl.expr import const_expr, gpu, range_constexpr, rocdl
from flydsl.expr.typing import T
from flydsl.expr.typing import Vector as Vec


def build_interm_h128_v3_kernel(D_V: int = 512, D_QK: int = 576):
    H = 128
    assert D_V == 512 and D_QK >= 512

    @fx.struct
    class IntermH128V4Shared:
        # 128 KiB union:
        #   Phase 0: Q[128, 512] (128 KiB) -> hoisted to 64 VGPRs; then dO[128, 512] -> 64 VGPRs!
        #   Main loop:
        #     [0..16384)     (32 KiB): dsp_lds stage 0 (dS/P for hg=0, hg=1)
        #     [16384..32768) (32 KiB): dsp_lds stage 1 (ping-pong -> ONLY 1 barrier per tile!)
        #     [32768..40960) (16 KiB): 8 waves x [16, 64] wave-private 0-BC swizzled epi_lds
        buf: fx.Array[fx.BFloat16, H * D_V, 16]  # 128 KiB

    @flyc.kernel(known_block_size=[512, 1, 1])
    def _bwd_dkv_interm_h128_v3_kernel(
        Q: fx.Tensor,
        dO: fx.Tensor,
        TopK: fx.Tensor,
        dS_in: fx.Tensor,
        P_in: fx.Tensor,
        Interm: fx.Tensor,
        t_start: fx.Int32,
        t_chunk: fx.Int32,
        K_len: fx.Int32,
    ):
        v8bf_ty = Vec.make_type(8, fx.BFloat16)
        lds = fx.SharedAllocator().allocate(IntermH128V4Shared).peek()
        buf_ptr = lds.buf.ptr
        dsp_ptr = buf_ptr
        epi_ptr = buf_ptr + 32768  # 16 KiB, completely disjoint from both ping-pong dsp stages!

        tid = fx.Int32(gpu.thread_idx.x)
        bid = fx.Int32(gpu.block_idx.x)
        local_t = t_chunk - 1 - bid
        tok_idx = t_start + local_t
        tok64 = fx.Int64(tok_idx)

        wave = fx.Int32(rocdl.readfirstlane(T.i32, (tid >> 6).ir_value()))  # 0..7
        lane = tid & 63
        lane_row = lane & 15
        lane_grp = lane >> 4

        num_k64 = (K_len + 63) // 64
        num_k32 = (K_len + 31) // 32
        q_tok = fx.get_iter(Q) + tok64 * (H * D_QK)
        do_tok = fx.get_iter(dO) + tok64 * (H * D_V)
        topk_tok = fx.get_iter(TopK) + tok64 * fx.Int64(K_len)
        ds_tok = fx.get_iter(dS_in) + fx.Int64(local_t) * fx.Int64(num_k32) * 4096
        p_tok = fx.get_iter(P_in) + fx.Int64(local_t) * fx.Int64(num_k32) * 4096
        interm_tok = fx.get_iter(Interm) + fx.Int64(local_t) * fx.Int64(K_len) * D_V

        tr_atom = fx.make_copy_atom(rocdl.cdna4.LDSReadTrans16_64b(), fx.BFloat16)
        tr_layout = fx.make_layout(4, 1)
        tr_c_lane = (lane_row & 3) * 4
        r0_base = lane_grp * 8 + (lane_row >> 2)
        r1_base = r0_base + 4
        swz0 = ((r0_base & 3) * 16) ^ (((r0_base >> 3) & 1) * 64) ^ (((r0_base >> 4) & 1) * 8)
        swz1 = swz0 ^ 64
        d_wave = wave * 64

        def _stage_128rows(src_tok, stride_row):
            # 2 bursts of 8 rows/wave = all 128 rows x 512 bf16 into 128 KiB buf in ONE barrier!
            for b2 in range_constexpr(2):
                vals = [
                    fx.generic_load(
                        src_tok + fx.Int64((b2 * 64 + s * 8 + wave) * stride_row + lane * 8),
                        dtype=fx.BFloat16, count=8, nontemporal=True,
                    )
                    for s in range_constexpr(8)
                ]
                for s in range_constexpr(8):
                    h_row = b2 * 64 + s * 8 + wave
                    swz_h = (
                        ((h_row & 3) * 16)
                        ^ ((((h_row >> 2) ^ (h_row >> 3)) & 1) * 64)
                        ^ (((h_row >> 4) & 1) * 8)
                    )
                    fx.ptr_store(vals[s], buf_ptr + (h_row * D_V + ((lane * 8) ^ swz_h)))

        def _hoist_4hs():
            out = [[None] * 4 for _ in range_constexpr(4)]
            for hs in range_constexpr(4):
                h_off = hs * 32 * D_V
                for d_blk in range_constexpr(4):
                    col_raw = d_wave + d_blk * 16 + tr_c_lane
                    d0 = fx.make_rmem_tensor(tr_layout, fx.BFloat16)
                    d1 = fx.make_rmem_tensor(tr_layout, fx.BFloat16)
                    fx.copy(tr_atom, fx.make_view(buf_ptr + (r0_base * D_V + (col_raw ^ swz0) + h_off), tr_layout), d0)
                    fx.copy(tr_atom, fx.make_view(buf_ptr + (r1_base * D_V + (col_raw ^ swz1) + h_off), tr_layout), d1)
                    out[hs][d_blk] = Vec(d0.load()).shuffle(Vec(d1.load()), list(range(8)))
            return out

        # Phase 0: 1-pass Q[128,512] -> 64 VGPRs, 1-pass dO[128,512] -> 64 VGPRs (only 4 barriers total!)
        _stage_128rows(q_tok, D_QK)
        gpu.barrier()
        q_reg = _hoist_4hs()
        gpu.barrier()
        _stage_128rows(do_tok, D_V)
        gpu.barrier()
        do_reg = _hoist_4hs()
        gpu.barrier()

        # 0-BC swizzled wave_epi: row r (0..15) XORs col by ((r & 3) * 16) -> 0 conflicts on b64 write & b128 read!
        wave_epi = epi_ptr + wave * (16 * 64)
        epi_r8 = lane >> 3  # 0..7
        epi_c64 = (lane & 7) * 8
        epi_swz_w = (lane_row & 3) * 16
        epi_c_rd0 = epi_c64 ^ ((epi_r8 & 3) * 16)  # (epi_r8 + 8) & 3 == epi_r8 & 3 -> SAME swizzle!

        kh_ld = tid >> 8
        in_256 = tid & 255
        hgrp_ld = in_256 >> 6
        grp_ld = (in_256 >> 4) & 3
        lo_ld = in_256 & 15
        h_ld = hgrp_ld * 16 + lo_ld
        k_lo = kh_ld * 32 + grp_ld * 4
        k_hi = k_lo + 16
        swz_dsp_w = ((h_ld & 3) * 16) ^ (((h_ld >> 2) & 1) * 8)
        dsp_w_lo = h_ld * 64 + (k_lo ^ swz_dsp_w)
        dsp_w_hi = h_ld * 64 + (k_hi ^ swz_dsp_w)

        g_off_hg0 = fx.Int64(kh_ld * 4096 + in_256 * 8)
        g_off_hg1 = fx.Int64(kh_ld * 4096 + 2048 + in_256 * 8)

        swz_dsp_tr0 = (r0_base & 3) * 16
        swz_dsp_tr1 = swz_dsp_tr0 ^ 8
        zero_v4f = fx.full(4, 0.0, fx.Float32)
        zero_v8bf = fx.full(8, 0.0, fx.BFloat16)

        def _store_sw16_to_dsp(v8, stage_base, off):
            v_lo4 = Vec.from_elements([v8[i] for i in range_constexpr(4)], fx.BFloat16)
            v_hi4 = Vec.from_elements([v8[4 + i] for i in range_constexpr(4)], fx.BFloat16)
            fx.ptr_store(v_lo4, dsp_ptr + (stage_base + off + dsp_w_lo))
            fx.ptr_store(v_hi4, dsp_ptr + (stage_base + off + dsp_w_hi))

        def _load_dsp_tr(stage_base, base_off, kb, h_off):
            col_k = kb * 16 + tr_c_lane
            d0 = fx.make_rmem_tensor(tr_layout, fx.BFloat16)
            d1 = fx.make_rmem_tensor(tr_layout, fx.BFloat16)
            fx.copy(tr_atom, fx.make_view(dsp_ptr + (stage_base + base_off + r0_base * 64 + (col_k ^ swz_dsp_tr0) + h_off), tr_layout), d0)
            fx.copy(tr_atom, fx.make_view(dsp_ptr + (stage_base + base_off + r1_base * 64 + (col_k ^ swz_dsp_tr1) + h_off), tr_layout), d1)
            return Vec(d0.load()).shuffle(Vec(d1.load()), list(range(8)))

        # Always check topk validity per 64-slot tile (1 int32 load overlapped with barrier -> safe on any mask!)
        k0_val = fx.Int32(-1)
        if lane < K_len:
            k0_val = fx.generic_load(topk_tok + fx.Int64(lane), dtype=fx.Int32, count=1, nontemporal=True)
        vm0 = fx.Int64(rocdl.ballot(T.i64, fx.Boolean(k0_val >= 0).ir_value()))
        ds0_0, p0_0, ds1_0, p1_0 = zero_v8bf, zero_v8bf, zero_v8bf, zero_v8bf
        if vm0 != fx.Int64(0):
            ds0_0 = fx.generic_load(ds_tok + g_off_hg0, dtype=fx.BFloat16, count=8, nontemporal=True)
            p0_0 = fx.generic_load(p_tok + g_off_hg0, dtype=fx.BFloat16, count=8, nontemporal=True)
            ds1_0 = fx.generic_load(ds_tok + g_off_hg1, dtype=fx.BFloat16, count=8, nontemporal=True)
            p1_0 = fx.generic_load(p_tok + g_off_hg1, dtype=fx.BFloat16, count=8, nontemporal=True)

        # Ping-pong stage flips between 0 and 16384 -> ONLY ONE s_barrier PER TILE!
        for kt, st in range(0, num_k64, 1, init=[vm0, ds0_0, p0_0, ds1_0, p1_0]):
            vmask = fx.Int64(st[0])
            c_ds0, c_p0, c_ds1, c_p1 = st[1], st[2], st[3], st[4]
            k_base = fx.Int32(kt) * 64
            nxt_kt = fx.Int32(kt) + 1
            nxt_base = nxt_kt * 64
            stage_base = (fx.Int32(kt) & 1) * 16384

            nvm = fx.Int64(0)
            n_ds0, n_p0, n_ds1, n_p1 = zero_v8bf, zero_v8bf, zero_v8bf, zero_v8bf

            if vmask != fx.Int64(0):
                _store_sw16_to_dsp(c_ds0, stage_base, 0)
                _store_sw16_to_dsp(c_p0, stage_base, 4096)
                _store_sw16_to_dsp(c_ds1, stage_base, 8192)
                _store_sw16_to_dsp(c_p1, stage_base, 12288)

                nk_val = fx.Int32(-1)
                if nxt_kt < num_k64:
                    nk_slot = nxt_base + lane
                    if nk_slot < K_len:
                        nk_val = fx.generic_load(topk_tok + fx.Int64(nk_slot), dtype=fx.Int32, count=1, nontemporal=True)
                # ONLY ONE BARRIER PER 64-SLOT TILE (ping-pong dsp_lds eliminates tail barrier!)
                rocdl.s_barrier()

                if nxt_kt < num_k64:
                    nvm = fx.Int64(rocdl.ballot(T.i64, fx.Boolean(nk_val >= 0).ir_value()))
                    if nvm != fx.Int64(0):
                        n_base_off = fx.Int64(nxt_kt) * 8192
                        n_ds0 = fx.generic_load(ds_tok + n_base_off + g_off_hg0, dtype=fx.BFloat16, count=8, nontemporal=True)
                        n_p0 = fx.generic_load(p_tok + n_base_off + g_off_hg0, dtype=fx.BFloat16, count=8, nontemporal=True)
                        n_ds1 = fx.generic_load(ds_tok + n_base_off + g_off_hg1, dtype=fx.BFloat16, count=8, nontemporal=True)
                        n_p1 = fx.generic_load(p_tok + n_base_off + g_off_hg1, dtype=fx.BFloat16, count=8, nontemporal=True)

                # Depth-1 software-pipelined (ds_b, p_b) across hs=0..3 + 0-BC swizzled wave_epi!
                full_t = (k_base + 64) <= K_len
                for kb in range_constexpr(4):
                    acc = [zero_v4f for _ in range_constexpr(4)]
                    ds_c = _load_dsp_tr(stage_base, 0, kb, 0)
                    p_c = _load_dsp_tr(stage_base, 4096, kb, 0)
                    for hs in range_constexpr(4):
                        if const_expr(hs < 3):
                            nh = hs + 1
                            nds_base = (nh >> 1) * 8192
                            nh_off = (nh & 1) * 32 * 64
                            ds_n = _load_dsp_tr(stage_base, nds_base, kb, nh_off)
                            p_n = _load_dsp_tr(stage_base, nds_base + 4096, kb, nh_off)
                        for d_blk in range_constexpr(4):
                            acc[d_blk] = fx.Vector(
                                rocdl.mfma_f32_16x16x32_bf16(T.vec(4, T.f32), [q_reg[hs][d_blk], ds_c, acc[d_blk]])
                            )
                        for d_blk in range_constexpr(4):
                            acc[d_blk] = fx.Vector(
                                rocdl.mfma_f32_16x16x32_bf16(T.vec(4, T.f32), [do_reg[hs][d_blk], p_c, acc[d_blk]])
                            )
                        rocdl.sched_dsrd(4)
                        rocdl.sched_mfma(8)
                        if const_expr(hs < 3):
                            ds_c, p_c = ds_n, p_n

                    for d_blk in range_constexpr(4):
                        v = acc[d_blk]
                        v4b = Vec.from_elements(
                            [v[0].to(fx.BFloat16), v[1].to(fx.BFloat16), v[2].to(fx.BFloat16), v[3].to(fx.BFloat16)],
                            fx.BFloat16,
                        )
                        c_swz = (d_blk * 16 + lane_grp * 4) ^ epi_swz_w
                        fx.ptr_store(v4b, wave_epi + (lane_row * 64 + c_swz))
                    v8_0 = fx.ptr_load(wave_epi + (epi_r8 * 64 + epi_c_rd0), result_type=v8bf_ty)
                    v8_1 = fx.ptr_load(wave_epi + ((epi_r8 + 8) * 64 + epi_c_rd0), result_type=v8bf_ty)
                    k_out0 = k_base + kb * 16 + epi_r8
                    if full_t:
                        fx.generic_store(interm_tok + fx.Int64(k_out0 * D_V + d_wave + epi_c64), v8_0, nontemporal=True)
                        fx.generic_store(interm_tok + fx.Int64((k_out0 + 8) * D_V + d_wave + epi_c64), v8_1, nontemporal=True)
                    else:
                        if k_out0 < K_len:
                            fx.generic_store(interm_tok + fx.Int64(k_out0 * D_V + d_wave + epi_c64), v8_0, nontemporal=True)
                        if (k_out0 + 8) < K_len:
                            fx.generic_store(interm_tok + fx.Int64((k_out0 + 8) * D_V + d_wave + epi_c64), v8_1, nontemporal=True)
            else:
                if nxt_kt < num_k64:
                    nk_val = fx.Int32(-1)
                    nk_slot = nxt_base + lane
                    if nk_slot < K_len:
                        nk_val = fx.generic_load(topk_tok + fx.Int64(nk_slot), dtype=fx.Int32, count=1, nontemporal=True)
                    nvm = fx.Int64(rocdl.ballot(T.i64, fx.Boolean(nk_val >= 0).ir_value()))
                    if nvm != fx.Int64(0):
                        n_base_off = fx.Int64(nxt_kt) * 8192
                        n_ds0 = fx.generic_load(ds_tok + n_base_off + g_off_hg0, dtype=fx.BFloat16, count=8, nontemporal=True)
                        n_p0 = fx.generic_load(p_tok + n_base_off + g_off_hg0, dtype=fx.BFloat16, count=8, nontemporal=True)
                        n_ds1 = fx.generic_load(ds_tok + n_base_off + g_off_hg1, dtype=fx.BFloat16, count=8, nontemporal=True)
                        n_p1 = fx.generic_load(p_tok + n_base_off + g_off_hg1, dtype=fx.BFloat16, count=8, nontemporal=True)

            _ = yield [nvm, n_ds0, n_p0, n_ds1, n_p1]

    @flyc.jit
    def launch_interm_h128_v3(
        Q: fx.Tensor, dO: fx.Tensor, TopK: fx.Tensor, dS_in: fx.Tensor, P_in: fx.Tensor,
        Interm: fx.Tensor, t_start: fx.Int32, t_chunk: fx.Int32, K_len: fx.Int32,
        stream: fx.Stream = fx.Stream(None),  # noqa: B008
    ):
        _bwd_dkv_interm_h128_v3_kernel(
            Q, dO, TopK, dS_in, P_in, Interm, t_start, t_chunk, K_len,
            value_attrs={"rocdl.waves_per_eu": 2, "rocdl.flat_work_group_size": "512,512"},
        ).launch(grid=(t_chunk, 1, 1), block=(512, 1, 1), stream=stream)

    return launch_interm_h128_v3
