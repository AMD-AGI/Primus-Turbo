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

"""2-kernel 2-WG/CU (8 waves/CU = 2w/SIMD, 0 AGPRs, 0 spills, sw16 0-BC) Stage-1 backward (dsp + dq)
for BOTH GLM-5.3 / DeepSeek-V3.2 (H=64, has_rope=True) AND DeepSeek-V4 Pro (H=128, has_rope=False) on MI355X.

Why splitting Stage 1 into 2 kernels unlocks MI355X's ~1,050-1,112 TFLOPS sustained attention SoL:
  - Single-kernel dq holds Q(64) + dO(64) + dq_acc(128) = 256+ regs -> 402 regs, 144 KB LDS -> 1 WG/CU (4 waves/CU).
    Every barrier, vmcnt(0), and 16x exp2 stalls all 4 SIMDs dead -> only 620-780 TFLOPS.
  - Kernel A (_bwd_dsp_2wg): holds ONLY Q(64) + dO(64) -> ~190 VGPRs, 72 KB LDS (64 KB without RoPE) -> 2 WGs/CU!
    Uses rope_fwd's empirically 0-BC sw16(r)=(r&7)<<1, ZERO tr16 (only ds_read_b128, each K load feeds 2 MFMAs:
    S and dP!), snake XCD chunk=8 swizzle (~88% L2 hit!), shuffle_xor delta, and exact fp32 RoPE corr_h.
  - Kernel B (_bwd_dq_2wg): holds ONLY dq_acc(128) (+32 RoPE) -> ~230 VGPRs, 72 KB LDS -> 2 WGs/CU!
    Zero Q, zero dO, zero Softmax/exp2, zero ds_lds! Loads dS (and P for RoPE) directly into v8bf MFMA operand
    registers via 128-bit coalesced loads and runs pure grouped-2 depth-2 sw16 0-BC tr16 MFMAs.
"""

import math

import flydsl.compiler as flyc
import flydsl.expr as fx
from flydsl._mlir import ir
from flydsl.expr import const_expr, gpu, range_constexpr, rocdl
from flydsl.expr import math as fmath
from flydsl.expr.typing import T
from flydsl.expr.typing import Vector as Vec

from primus_turbo.flydsl.utils import buffer_ops

_LOG2E = 1.4426950408889634
_D_V = 512
_D_ROPE = 64
_BN = 32
_KV_TILE_ELEMS = _BN * _D_V  # 16384 bf16 = 32 KB
_KV_LDS_ELEMS = 2 * _KV_TILE_ELEMS  # 32768 bf16 = 64 KB
_KPE_TILE_ELEMS = _BN * _D_ROPE  # 2048 bf16 = 4 KB
_KPE_LDS_ELEMS = 2 * _KPE_TILE_ELEMS  # 4096 bf16 = 8 KB
_XCD_COUNT = 8
_VMCNT_0_ONLY = 0x3F70
_PV_DEPTH = 2


def _raw(v):
    return v.ir_value() if hasattr(v, "ir_value") else v


@fx.struct
class _Shared64K:
    kv: fx.Array[fx.BFloat16, _KV_LDS_ELEMS, 16]  # 64 KB -> 2 WGs/CU (128 KB <= 160 KB)
    aux: fx.Array[fx.Float32, 64, 16]  # 256 B: delta handoff + 2nd addrspace(3) guard


@fx.struct
class _Shared72K:
    kv: fx.Array[fx.BFloat16, _KV_LDS_ELEMS, 16]  # 64 KB
    kpe: fx.Array[fx.BFloat16, _KPE_LDS_ELEMS, 16]  # 8 KB -> 72 KB (2 WGs/CU = 144 KB <= 160 KB)


def build_dq_2k_kernels(
    num_heads: int = 64,
    d_v: int = 512,
    d_qk: int = 576,
    has_rope: bool = True,
    xcd_chunk: int = 8,
    kv_aux: int = 1,
):
    assert num_heads in (64, 128) and d_v == 512 and d_qk >= 512
    NUM_HEADS = int(num_heads)
    NUM_HG = NUM_HEADS // 64  # 1 for H=64, 2 for H=128
    HAS_ROPE = bool(has_rope)
    D_V = int(d_v)
    D_QK = int(d_qk)
    D_ROPE = D_QK - D_V
    BN = _BN
    KV_AUX = int(kv_aux)
    XCD_GROUP = _XCD_COUNT * int(xcd_chunk)
    GRP_SHIFT = int(math.log2(XCD_GROUP))
    CHUNK_SHIFT = int(math.log2(int(xcd_chunk)))
    Q_WG_BYTES = 64 * D_QK * 2
    O_WG_BYTES = 64 * D_V * 2

    # ------------------------------------------------------------------
    # Kernel A: _bwd_dsp_2wg (2 WGs/CU, ZERO tr16, 2x K reuse across S & dP!)
    # Writes dS_out / P_out in sw16-native layout:
    #   [t_chunk, num_k32, NUM_HG, 2048] bf16 (each lane writes 8 bf16: [keys grp*4..+3, keys 16+grp*4..+3])
    # ------------------------------------------------------------------
    @flyc.kernel(known_block_size=[256, 1, 1])
    def _bwd_dsp_2wg_kernel(
        Q: fx.Tensor,
        KV: fx.Tensor,
        O: fx.Tensor,
        dO: fx.Tensor,
        TopK: fx.Tensor,
        LSE: fx.Tensor,
        Delta: fx.Tensor,
        Corr: fx.Tensor,
        dS_out: fx.Tensor,
        P_out: fx.Tensor,
        t_start: fx.Int32,
        t_chunk: fx.Int32,
        K_len: fx.Int32,
        num_kv_bytes: fx.Int32,
        scale: fx.Float32,
    ):
        f32, bf16, i32, i64 = fx.Float32, fx.BFloat16, fx.Int32, fx.Int64
        v8bf_ty = Vec.make_type(8, bf16)
        k_layout = fx.make_layout(8, 1)
        f4_layout = fx.make_layout(4, 1)
        mma_atom = fx.make_mma_atom(rocdl.MFMA(16, 16, 32, bf16))

        tid = i32(gpu.thread_idx.x)
        raw_bid = i32(gpu.block_idx.x)
        hg = (raw_bid & i32(1)) if const_expr(NUM_HG == 2) else i32(0)
        bid = (raw_bid >> i32(1)) if const_expr(NUM_HG == 2) else raw_bid

        # Snake XCD-aware chunk swizzle (exact bijection matching rope_fwd's 88.2% L2 hit rate!)
        full_tokens = (t_chunk >> i32(GRP_SHIFT)) << i32(GRP_SHIFT)
        in_full = bid < full_tokens
        grp_b = bid >> i32(GRP_SHIFT)
        rem_b = bid & i32(XCD_GROUP - 1)
        xcd_raw = rem_b & i32(7)
        xcd = ((grp_b & i32(1)) != i32(0)).select(i32(7) - xcd_raw, xcd_raw)
        loc = rem_b >> i32(3)
        mapped = in_full.select((grp_b << i32(GRP_SHIFT)) + (xcd << i32(CHUNK_SHIFT)) + loc, bid)
        local_t = t_chunk - i32(1) - mapped
        tok64 = i64(t_start + local_t)
        hg_off = hg * i32(64)

        wave_id = i32(rocdl.readfirstlane(T.i32, _raw(tid >> i32(6))))  # 0..3
        lid = tid & i32(63)
        lo = lid & i32(15)
        grp = lid >> i32(4)
        lane_k32 = lid & i32(31)

        if const_expr(HAS_ROPE):
            lds = fx.SharedAllocator().allocate(_Shared72K).peek()
            kv_smem_ptr = lds.kv.ptr
            kpe_smem_ptr = lds.kpe.ptr
            kpe_lds_base_i32 = i32(rocdl.readfirstlane(T.i32, _raw(i32(fx.ptrtoint(kpe_smem_ptr)))))
            del_f32_ptr = fx.inttoptr(
                fx.PointerType.get(f32.ir_type, fx.AddressSpace.Shared, 16), kpe_lds_base_i32
            )
        else:
            lds = fx.SharedAllocator().allocate(_Shared64K).peek()
            kv_smem_ptr = lds.kv.ptr
            kpe_smem_ptr = lds.kv.ptr
            kpe_lds_base_i32 = i32(0)
            del_f32_ptr = lds.aux.ptr
        kv_lds_base_i32 = i32(rocdl.readfirstlane(T.i32, _raw(i32(fx.ptrtoint(kv_smem_ptr)))))

        def _mfma(a_vec, b_vec, c_vec):
            a_f = fx.make_rmem_tensor(k_layout, bf16)
            b_f = fx.make_rmem_tensor(k_layout, bf16)
            d_f = fx.make_rmem_tensor(f4_layout, f32)
            a_f.store(Vec(a_vec))
            b_f.store(Vec(b_vec))
            d_f.store(Vec(c_vec))
            fx.gemm(mma_atom, d_f, a_f, b_f, d_f)
            return Vec(d_f.load())

        def _raw_dma_16(rsrc, lds_addr_i32, voff_elems, soff_elems, aux_val):
            lds_lane0 = rocdl.readfirstlane(i64.ir_type, i64(lds_addr_i32).ir_value())
            lds_p = buffer_ops.create_llvm_ptr(lds_lane0, address_space=3)
            rocdl.raw_ptr_buffer_load_lds(
                rsrc, lds_p, i32(16), voff_elems << i32(1), soff_elems << i32(1), i32(0), int(aux_val)
            )

        q_tok = fx.get_iter(Q) + tok64 * (NUM_HEADS * D_QK) + i64(hg_off * D_QK)
        o_tok = fx.get_iter(O) + tok64 * (NUM_HEADS * D_V) + i64(hg_off * D_V)
        do_tok = fx.get_iter(dO) + tok64 * (NUM_HEADS * D_V) + i64(hg_off * D_V)
        lse_tok = fx.get_iter(LSE) + tok64 * NUM_HEADS + i64(hg_off)
        delta_tok = fx.get_iter(Delta) + tok64 * NUM_HEADS + i64(hg_off)
        topk_tok = fx.get_iter(TopK) + tok64 * i64(K_len)

        num_k32 = (K_len + i32(31)) // i32(32)
        pds_stride_k32 = i32(2048 * NUM_HG)
        ds_tok = fx.get_iter(dS_out) + i64(local_t) * i64(num_k32) * i64(pds_stride_k32) + i64(hg * i32(2048))
        p_tok = fx.get_iter(P_out) + i64(local_t) * i64(num_k32) * i64(pds_stride_k32) + i64(hg * i32(2048))

        sw_lo = (lo & i32(7)) << i32(1)
        k_base0 = lo * i32(D_V) + (grp ^ sw_lo) * i32(8)
        kpe_base0 = lo * i32(_D_ROPE) + (grp ^ (lo >> i32(1))) * i32(8)
        q_wave_off = wave_id * i32(16 * D_V)
        dma_src_base = lid * i32(8)

        # Phase 0a: Load Q[64, 512] via NT buffer_load_lds into 64 KB kv LDS -> q_regs[0..15] (0-BC sw16!)
        q_rsrc = buffer_ops.create_buffer_resource(
            Q, max_size=False, num_records_bytes=i64(Q_WG_BYTES),
            base_byte_offset=tok64 * i64(NUM_HEADS * D_QK * 2) + i64(hg * Q_WG_BYTES),
        )
        q_dma_row0 = wave_id * i32(16)
        q_dma_lds_base = kv_lds_base_i32 + q_dma_row0 * i32(D_V * 2)
        for r_loc_c in range_constexpr(16):
            sw_q = (r_loc_c & 7) << 1
            soff_q = (q_dma_row0 + i32(r_loc_c)) * i32(D_QK)
            _raw_dma_16(q_rsrc, q_dma_lds_base + i32(r_loc_c * D_V * 2), dma_src_base ^ i32(sw_q * 8), soff_q, 3)

        # Prefetch Q_pe (if RoPE) and tile 0/1 topk while Q DMA flies!
        z8 = fx.full(8, bf16(0.0), bf16)
        q_pe0, q_pe1 = z8, z8
        h_own = wave_id * i32(16) + lo
        if const_expr(HAS_ROPE):
            q_pe_off = i64(h_own * i32(D_QK) + i32(D_V) + grp * i32(8))
            q_pe0 = fx.generic_load(q_tok + q_pe_off, dtype=bf16, count=8, nontemporal=True)
            q_pe1 = fx.generic_load(q_tok + q_pe_off + i64(32), dtype=bf16, count=8, nontemporal=True)
        idx_0 = i32(-1)
        if lane_k32 < K_len:
            idx_0 = fx.generic_load(topk_tok + i64(lane_k32), dtype=i32, count=1, nontemporal=True)
        idx_1 = i32(-1)
        if (i32(BN) + lane_k32) < K_len:
            idx_1 = fx.generic_load(topk_tok + i64(i32(BN) + lane_k32), dtype=i32, count=1, nontemporal=True)

        rocdl.s_waitcnt(_VMCNT_0_ONLY)
        rocdl.s_barrier()

        q_regs = []
        for ks in range_constexpr(16):
            blk, sub = ks // 4, ks % 4
            off_sub = k_base0 if const_expr(sub == 0) else (k_base0 ^ i32(sub * 32))
            q_regs.append(Vec(fx.make_view(fx.add_offset(kv_smem_ptr, fx.make_int_tuple(q_wave_off + off_sub + i32(blk * 128))), k_layout).load()))
        rocdl.s_barrier()

        # Phase 0b: NT load dO & O (2x8 bursts) -> compute shuffle_xor delta AND stage dO in sw16 kv LDS -> do_regs[0..15]!
        zero_f = f32(0.0)
        for r2 in range_constexpr(2):
            r_base = r2 * 8
            dovs = [fx.generic_load(do_tok + i64((wave_id * i32(16) + i32(r_base + ru)) * i32(D_V) + dma_src_base), dtype=bf16, count=8, nontemporal=True) for ru in range_constexpr(8)]
            ovs = [fx.generic_load(o_tok + i64((wave_id * i32(16) + i32(r_base + ru)) * i32(D_V) + dma_src_base), dtype=bf16, count=8, nontemporal=True) for ru in range_constexpr(8)]
            psums = [zero_f] * 8
            for ru in range_constexpr(8):
                h_row = wave_id * i32(16) + i32(r_base + ru)
                sw_r = ((r_base + ru) & 7) << 1
                fx.ptr_store(dovs[ru], kv_smem_ptr + (h_row * i32(D_V) + (dma_src_base ^ i32(sw_r * 8))))
                ps = zero_f
                for i in range_constexpr(8):
                    ps = fx.fma(ovs[ru][i].to(f32), dovs[ru][i].to(f32), ps)
                psums[ru] = ps
            for xor_s in range_constexpr(6):
                sh = 32 >> xor_s
                for ru in range_constexpr(8):
                    psums[ru] = psums[ru] + gpu.shuffle_xor(psums[ru], sh, 64)
            if lid == i32(0):
                for ru in range_constexpr(8):
                    h_row = wave_id * i32(16) + i32(r_base + ru)
                    fx.ptr_store(psums[ru], delta_tok + i64(h_row))
                    fx.ptr_store(psums[ru], del_f32_ptr + h_row)

        rocdl.s_waitcnt(lgkmcnt=0)
        lse_raw = fx.ptr_load(lse_tok + i64(h_own))
        lse_h = (lse_raw > f32(-3.0e38)).select(lse_raw, zero_f)
        delta_h = fx.ptr_load(del_f32_ptr + h_own)
        do_regs = []
        for ks in range_constexpr(16):
            blk, sub = ks // 4, ks % 4
            off_sub = k_base0 if const_expr(sub == 0) else (k_base0 ^ i32(sub * 32))
            do_regs.append(Vec(fx.make_view(fx.add_offset(kv_smem_ptr, fx.make_int_tuple(q_wave_off + off_sub + i32(blk * 128))), k_layout).load()))
        rocdl.s_barrier()

        # KV DMA setup (exact rope_fwd sw16 + sw_pe 0-BC!)
        kv_rsrc = buffer_ops.create_buffer_resource(KV, max_size=False, num_records_bytes=num_kv_bytes)
        dma_wave_row0 = wave_id * i32(8)
        dma_lds_wave_base = kv_lds_base_i32 + dma_wave_row0 * i32(D_V * 2)
        kpe_lds_wave_base = kpe_lds_base_i32 + dma_wave_row0 * i32(_D_ROPE * 2)
        pe_lane_r = lid >> i32(3)
        pe_lane_c = lid & i32(7)
        pe_bperm_addr = (dma_wave_row0 + pe_lane_r) << i32(2)
        sw_pe_dma = ((wave_id & i32(1)) << i32(2)) | (pe_lane_r >> i32(1))
        pe_sw_col = i32(D_V) + (pe_lane_c ^ sw_pe_dma) * i32(8)

        def _issue_kv_dma(idx_vec, lds_stage_base, lds_pe_stage_base):
            row_id_pe = i32(0)
            if const_expr(HAS_ROPE):
                row_id_pe = i32(rocdl.ds_bpermute(T.i32, _raw(pe_bperm_addr), _raw(idx_vec)))
            soffs = []
            for r_loc in range_constexpr(8):
                row_id = i32(rocdl.readlane(T.i32, _raw(idx_vec), _raw(dma_wave_row0 + i32(r_loc))))
                soffs.append(row_id * i32(D_QK))
            for r_loc in range_constexpr(8):
                _raw_dma_16(kv_rsrc, lds_stage_base + i32(r_loc * D_V * 2), dma_src_base ^ i32(r_loc * 16), soffs[r_loc], KV_AUX)
            if const_expr(HAS_ROPE):
                _raw_dma_16(kv_rsrc, lds_pe_stage_base, row_id_pe * i32(D_QK) + pe_sw_col, i32(0), KV_AUX)

        # Prologue: launch tile 0 KV DMA into stage 0
        vmask_0 = i32(rocdl.ballot(T.i64, _raw(idx_0 >= i32(0))))
        if vmask_0 != i32(0):
            _issue_kv_dma(idx_0, dma_lds_wave_base, kpe_lds_wave_base)

        scale_log2e = scale * f32(_LOG2E)
        neg_lse_log2e = (zero_f - lse_h) * f32(_LOG2E)
        neg_scale_delta = (zero_f - scale) * delta_h
        scale_v4 = fx.full(4, scale, f32)
        scale_l2e_v4 = fx.full(4, scale_log2e, f32)
        neg_lse_v4 = fx.full(4, neg_lse_log2e, f32)
        neg_sd_v4 = fx.full(4, neg_scale_delta, f32)
        z4 = fx.full(4, zero_f, f32)
        grp_sh2 = grp * i32(4)

        init_st = [i32(0), vmask_0, idx_1, zero_f]
        for tile_idx, state in range(i32(0), num_k32, i32(1), init=init_st):
            stage_s = i32(rocdl.readfirstlane(T.i32, _raw(state[0])))
            vmask_cur = i32(rocdl.readfirstlane(T.i32, _raw(state[1])))
            idx_next = state[2]
            pdp_acc = state[3]
            cur_nonempty = vmask_cur != i32(0)

            if cur_nonempty:
                rocdl.s_waitcnt(_VMCNT_0_ONLY)
                rocdl.sched_barrier(0)
                rocdl.s_barrier()
                rocdl.sched_barrier(0)

            next_stage = cur_nonempty.select(stage_s ^ i32(1), stage_s)
            has_next = (i32(tile_idx) + i32(1)) < num_k32
            vmask_next = has_next.select(i32(rocdl.ballot(T.i64, _raw(idx_next >= i32(0)))), i32(0))
            if vmask_next != i32(0):
                ns = i32(rocdl.readfirstlane(T.i32, _raw(next_stage)))
                _issue_kv_dma(
                    idx_next,
                    dma_lds_wave_base + ns * i32(_KV_TILE_ELEMS * 2),
                    kpe_lds_wave_base + ns * i32(_KPE_TILE_ELEMS * 2),
                )

            kt_next2 = (i32(tile_idx) + i32(2)) * i32(BN) + lane_k32
            idx_next2 = i32(-1)
            if kt_next2 < K_len:
                idx_next2 = fx.generic_load(topk_tok + i64(kt_next2), dtype=i32, count=1, nontemporal=True)

            if cur_nonempty:
                stage_elem = stage_s * i32(_KV_TILE_ELEMS)
                k_stage0 = k_base0 + stage_elem
                kpe_stage0 = kpe_base0 + stage_s * i32(_KPE_TILE_ELEMS)

                def _load_k(ks, hi):
                    if const_expr(ks < 16):
                        blk, sub = ks // 4, ks % 4
                        off_sub = k_stage0 if const_expr(sub == 0) else (k_stage0 ^ i32(sub * 32))
                        return fx.make_view(fx.add_offset(kv_smem_ptr, fx.make_int_tuple(off_sub + i32(blk * 128 + hi * 16 * D_V))), k_layout).load()
                    pe_sub = ks - 16
                    off_pe = kpe_stage0 if const_expr(pe_sub == 0) else (kpe_stage0 ^ i32(32))
                    return fx.make_view(fx.add_offset(kpe_smem_ptr, fx.make_int_tuple(off_pe + i32(hi * 16 * _D_ROPE))), k_layout).load()

                # ZERO tr16! Every K ds_read_b128 feeds BOTH S=Q@K^T AND dP=dO@V^T (2x K reuse!)
                s_lo, dp_lo, s_hi, dp_hi = z4, z4, z4, z4
                k0, k1 = _load_k(0, 0), _load_k(0, 1)
                rocdl.sched_barrier(0)
                for ks in range_constexpr(15):
                    kn0 = _load_k(ks + 1, 0)
                    s_lo = _mfma(k0, q_regs[ks], s_lo)
                    dp_lo = _mfma(k0, do_regs[ks], dp_lo)
                    rocdl.sched_dsrd(1)
                    rocdl.sched_mfma(2)
                    kn1 = _load_k(ks + 1, 1)
                    s_hi = _mfma(k1, q_regs[ks], s_hi)
                    dp_hi = _mfma(k1, do_regs[ks], dp_hi)
                    rocdl.sched_dsrd(1)
                    rocdl.sched_mfma(2)
                    k0, k1 = kn0, kn1
                if const_expr(HAS_ROPE):
                    kr0 = _load_k(16, 0)
                    kr1 = _load_k(16, 1)
                s_lo = _mfma(k0, q_regs[15], s_lo)
                dp_lo = _mfma(k0, do_regs[15], dp_lo)
                s_hi = _mfma(k1, q_regs[15], s_hi)
                dp_hi = _mfma(k1, do_regs[15], dp_hi)
                if const_expr(HAS_ROPE):
                    kr2 = _load_k(17, 0)
                    kr3 = _load_k(17, 1)
                    s_lo = _mfma(kr0, q_pe0, s_lo)
                    s_hi = _mfma(kr1, q_pe0, s_hi)
                    s_lo = _mfma(kr2, q_pe1, s_lo)
                    s_hi = _mfma(kr3, q_pe1, s_hi)
                rocdl.sched_barrier(0)

                # Softmax -> P and dS (128-bit coalesced NT stores!)
                arg_lo = fmath.fma(s_lo, scale_l2e_v4, neg_lse_v4)
                arg_hi = fmath.fma(s_hi, scale_l2e_v4, neg_lse_v4)
                dd_lo = fmath.fma(dp_lo, scale_v4, neg_sd_v4)
                dd_hi = fmath.fma(dp_hi, scale_v4, neg_sd_v4)
                vm_sh = vmask_cur >> grp_sh2
                p_lo_e, p_hi_e, ds_lo_e, ds_hi_e = [None] * 4, [None] * 4, [None] * 4, [None] * 4
                for e in range_constexpr(4):
                    v0 = ((vm_sh >> i32(e)) & i32(1)) != i32(0)
                    p0 = v0.select(f32(rocdl.exp2(f32.ir_type, _raw(arg_lo[e]))), zero_f)
                    p_lo_e[e] = p0.to(bf16)
                    ds_lo_e[e] = (p0 * dd_lo[e]).to(bf16)

                    v1 = ((vm_sh >> i32(16 + e)) & i32(1)) != i32(0)
                    p1 = v1.select(f32(rocdl.exp2(f32.ir_type, _raw(arg_hi[e]))), zero_f)
                    p_hi_e[e] = p1.to(bf16)
                    ds_hi_e[e] = (p1 * dd_hi[e]).to(bf16)
                    if const_expr(HAS_ROPE):
                        pdp_acc = fx.fma(p0, dp_lo[e], fx.fma(p1, dp_hi[e], pdp_acc))

                p_a = Vec.from_elements(p_lo_e + p_hi_e, bf16)
                ds_a = Vec.from_elements(ds_lo_e + ds_hi_e, bf16)
                pds_off = i64(tile_idx) * i64(pds_stride_k32) + i64(wave_id * i32(512) + lid * i32(8))
                fx.generic_store(p_tok + pds_off, p_a, nontemporal=True)
                fx.generic_store(ds_tok + pds_off, ds_a, nontemporal=True)
            else:
                pds_off = i64(tile_idx) * i64(pds_stride_k32) + i64(wave_id * i32(512) + lid * i32(8))
                fx.generic_store(p_tok + pds_off, z8, nontemporal=True)
                fx.generic_store(ds_tok + pds_off, z8, nontemporal=True)

            final_st = yield [next_stage, vmask_next, idx_next2, pdp_acc]

        if const_expr(HAS_ROPE):
            pdp_h = f32(final_st[3])
            pdp_h = pdp_h + gpu.shuffle_xor(pdp_h, 16, 64)
            pdp_h = pdp_h + gpu.shuffle_xor(pdp_h, 32, 64)
            corr_h = zero_f - neg_scale_delta - scale * pdp_h
            if grp == i32(0):
                corr_tok = fx.get_iter(Corr) + i64(local_t) * i64(NUM_HEADS) + i64(hg_off)
                fx.ptr_store(corr_h, corr_tok + i64(h_own))

    # ------------------------------------------------------------------
    # Kernel B: _bwd_dq_2wg (2 WGs/CU, ZERO Q/dO/Softmax/ds_lds! Pure dQ = dS @ K!)
    # ------------------------------------------------------------------
    @flyc.kernel(known_block_size=[256, 1, 1])
    def _bwd_dq_2wg_kernel(
        KV: fx.Tensor,
        TopK: fx.Tensor,
        dS_in: fx.Tensor,
        P_in: fx.Tensor,
        Corr: fx.Tensor,
        dQ: fx.Tensor,
        t_start: fx.Int32,
        t_chunk: fx.Int32,
        K_len: fx.Int32,
        num_kv_bytes: fx.Int32,
    ):
        f32, bf16, i32, i64 = fx.Float32, fx.BFloat16, fx.Int32, fx.Int64
        v8bf_ty = Vec.make_type(8, bf16)
        k_layout = fx.make_layout(8, 1)
        tr_layout = fx.make_layout(4, 1)
        f4_layout = fx.make_layout(4, 1)
        tr16_atom = fx.make_copy_atom(rocdl.cdna4.LDSReadTrans16_64b(), bf16)
        mma_atom = fx.make_mma_atom(rocdl.MFMA(16, 16, 32, bf16))

        tid = i32(gpu.thread_idx.x)
        raw_bid = i32(gpu.block_idx.x)
        hg = (raw_bid & i32(1)) if const_expr(NUM_HG == 2) else i32(0)
        bid = (raw_bid >> i32(1)) if const_expr(NUM_HG == 2) else raw_bid

        full_tokens = (t_chunk >> i32(GRP_SHIFT)) << i32(GRP_SHIFT)
        in_full = bid < full_tokens
        grp_b = bid >> i32(GRP_SHIFT)
        rem_b = bid & i32(XCD_GROUP - 1)
        xcd_raw = rem_b & i32(7)
        xcd = ((grp_b & i32(1)) != i32(0)).select(i32(7) - xcd_raw, xcd_raw)
        loc = rem_b >> i32(3)
        mapped = in_full.select((grp_b << i32(GRP_SHIFT)) + (xcd << i32(CHUNK_SHIFT)) + loc, bid)
        local_t = t_chunk - i32(1) - mapped
        tok64 = i64(t_start + local_t)
        hg_off = hg * i32(64)

        wave_id = i32(rocdl.readfirstlane(T.i32, _raw(tid >> i32(6))))
        lid = tid & i32(63)
        lo = lid & i32(15)
        grp = lid >> i32(4)
        lane_k32 = lid & i32(31)

        if const_expr(HAS_ROPE):
            lds = fx.SharedAllocator().allocate(_Shared72K).peek()
            kv_smem_ptr = lds.kv.ptr
            kpe_smem_ptr = lds.kpe.ptr
            kpe_lds_base_i32 = i32(rocdl.readfirstlane(T.i32, _raw(i32(fx.ptrtoint(kpe_smem_ptr)))))
        else:
            lds = fx.SharedAllocator().allocate(_Shared64K).peek()
            kv_smem_ptr = lds.kv.ptr
            kpe_smem_ptr = lds.kv.ptr
            kpe_lds_base_i32 = i32(0)
            if tid == i32(0):
                fx.make_view(lds.aux.ptr, fx.make_layout(1, 1)).store(Vec.from_elements([f32(0.0)], f32))
        kv_lds_base_i32 = i32(rocdl.readfirstlane(T.i32, _raw(i32(fx.ptrtoint(kv_smem_ptr)))))

        def _mfma(a_vec, b_vec, c_vec):
            a_f = fx.make_rmem_tensor(k_layout, bf16)
            b_f = fx.make_rmem_tensor(k_layout, bf16)
            d_f = fx.make_rmem_tensor(f4_layout, f32)
            a_f.store(Vec(a_vec))
            b_f.store(Vec(b_vec))
            d_f.store(Vec(c_vec))
            fx.gemm(mma_atom, d_f, a_f, b_f, d_f)
            return Vec(d_f.load())

        def _raw_dma_16(rsrc, lds_addr_i32, voff_elems, soff_elems, aux_val):
            lds_lane0 = rocdl.readfirstlane(i64.ir_type, i64(lds_addr_i32).ir_value())
            lds_p = buffer_ops.create_llvm_ptr(lds_lane0, address_space=3)
            rocdl.raw_ptr_buffer_load_lds(
                rsrc, lds_p, i32(16), voff_elems << i32(1), soff_elems << i32(1), i32(0), int(aux_val)
            )

        topk_tok = fx.get_iter(TopK) + tok64 * i64(K_len)
        num_k32 = (K_len + i32(31)) // i32(32)
        pds_stride_k32 = i32(2048 * NUM_HG)
        ds_tok = fx.get_iter(dS_in) + i64(local_t) * i64(num_k32) * i64(pds_stride_k32) + i64(hg * i32(2048))
        p_tok = fx.get_iter(P_in) + i64(local_t) * i64(num_k32) * i64(pds_stride_k32) + i64(hg * i32(2048))
        dq_tok = fx.get_iter(dQ) + tok64 * (NUM_HEADS * D_QK) + i64(hg_off * D_QK)
        kv_rsrc = buffer_ops.create_buffer_resource(KV, max_size=False, num_records_bytes=num_kv_bytes)

        dma_wave_row0 = wave_id * i32(8)
        dma_lds_wave_base = kv_lds_base_i32 + dma_wave_row0 * i32(D_V * 2)
        kpe_lds_wave_base = kpe_lds_base_i32 + dma_wave_row0 * i32(_D_ROPE * 2)
        dma_src_base = lid * i32(8)
        pe_lane_r = lid >> i32(3)
        pe_lane_c = lid & i32(7)
        pe_bperm_addr = (dma_wave_row0 + pe_lane_r) << i32(2)
        sw_pe_dma = ((wave_id & i32(1)) << i32(2)) | (pe_lane_r >> i32(1))
        pe_sw_col = i32(D_V) + (pe_lane_c ^ sw_pe_dma) * i32(8)

        def _issue_kv_dma(idx_vec, lds_stage_base, lds_pe_stage_base):
            row_id_pe = i32(0)
            if const_expr(HAS_ROPE):
                row_id_pe = i32(rocdl.ds_bpermute(T.i32, _raw(pe_bperm_addr), _raw(idx_vec)))
            soffs = []
            for r_loc in range_constexpr(8):
                row_id = i32(rocdl.readlane(T.i32, _raw(idx_vec), _raw(dma_wave_row0 + i32(r_loc))))
                soffs.append(row_id * i32(D_QK))
            for r_loc in range_constexpr(8):
                _raw_dma_16(kv_rsrc, lds_stage_base + i32(r_loc * D_V * 2), dma_src_base ^ i32(r_loc * 16), soffs[r_loc], KV_AUX)
            if const_expr(HAS_ROPE):
                _raw_dma_16(kv_rsrc, lds_pe_stage_base, row_id_pe * i32(D_QK) + pe_sw_col, i32(0), KV_AUX)

        # sw16 V^T / K^T tr16 addressing (exact match to rope_fwd 0-BC!)
        lo_d4 = lo >> i32(2)
        lo_m4 = lo & i32(3)
        v_r = grp * i32(4) + lo_d4  # 0..15
        sw_v = (v_r & i32(7)) << i32(1)
        v_c0_bit = lo_m4 >> i32(1)
        v_rem4 = (lo_m4 & i32(1)) * i32(4)
        v_base0 = v_r * i32(D_V) + v_rem4 + (v_c0_bit ^ sw_v) * i32(8)
        # K_pe tr16 addressing (sw_pe(r) = (r >> 1) & 7 -> 0-BC!)
        sw_vpe = (v_r >> i32(1)) & i32(7)
        vpe_base0 = v_r * i32(_D_ROPE) + v_rem4 + (v_c0_bit ^ sw_vpe) * i32(8)

        # Prologue: tile 0 topk + KV DMA + tile 0 dS/P prefetch!
        idx_0 = i32(-1)
        if lane_k32 < K_len:
            idx_0 = fx.generic_load(topk_tok + i64(lane_k32), dtype=i32, count=1, nontemporal=True)
        idx_1 = i32(-1)
        if (i32(BN) + lane_k32) < K_len:
            idx_1 = fx.generic_load(topk_tok + i64(i32(BN) + lane_k32), dtype=i32, count=1, nontemporal=True)

        vmask_0 = i32(rocdl.ballot(T.i64, _raw(idx_0 >= i32(0))))
        z8 = fx.full(8, bf16(0.0), bf16)
        ds_0, p_0 = z8, z8
        pds_lane_off = i64(wave_id * i32(512) + lid * i32(8))
        if vmask_0 != i32(0):
            _issue_kv_dma(idx_0, dma_lds_wave_base, kpe_lds_wave_base)
            ds_0 = fx.generic_load(ds_tok + pds_lane_off, dtype=bf16, count=8, nontemporal=True)
            if const_expr(HAS_ROPE):
                p_0 = fx.generic_load(p_tok + pds_lane_off, dtype=bf16, count=8, nontemporal=True)

        z4 = fx.full(4, f32(0.0), f32)
        n_accs = 40 if const_expr(HAS_ROPE) else 32
        init_st = [i32(0), vmask_0, idx_1, ds_0, p_0] + [z4 for _ in range_constexpr(n_accs)]

        for tile_idx, state in range(i32(0), num_k32, i32(1), init=init_st):
            stage_s = i32(rocdl.readfirstlane(T.i32, _raw(state[0])))
            vmask_cur = i32(rocdl.readfirstlane(T.i32, _raw(state[1])))
            idx_next = state[2]
            ds_a = state[3]
            p_a = state[4]
            dq_acc = [state[5 + i] for i in range_constexpr(32)]
            dq_rope = [state[37 + i] for i in range_constexpr(4)] if const_expr(HAS_ROPE) else []
            pk_rope = [state[41 + i] for i in range_constexpr(4)] if const_expr(HAS_ROPE) else []

            cur_nonempty = vmask_cur != i32(0)
            if cur_nonempty:
                rocdl.s_waitcnt(_VMCNT_0_ONLY)
                rocdl.sched_barrier(0)
                rocdl.s_barrier()
                rocdl.sched_barrier(0)

            next_stage = cur_nonempty.select(stage_s ^ i32(1), stage_s)
            has_next = (i32(tile_idx) + i32(1)) < num_k32
            vmask_next = has_next.select(i32(rocdl.ballot(T.i64, _raw(idx_next >= i32(0)))), i32(0))
            ds_nxt, p_nxt = z8, z8
            if vmask_next != i32(0):
                ns = i32(rocdl.readfirstlane(T.i32, _raw(next_stage)))
                _issue_kv_dma(
                    idx_next,
                    dma_lds_wave_base + ns * i32(_KV_TILE_ELEMS * 2),
                    kpe_lds_wave_base + ns * i32(_KPE_TILE_ELEMS * 2),
                )
                nxt_pds_off = i64(i32(tile_idx) + i32(1)) * i64(pds_stride_k32) + pds_lane_off
                ds_nxt = fx.generic_load(ds_tok + nxt_pds_off, dtype=bf16, count=8, nontemporal=True)
                if const_expr(HAS_ROPE):
                    p_nxt = fx.generic_load(p_tok + nxt_pds_off, dtype=bf16, count=8, nontemporal=True)

            kt_next2 = (i32(tile_idx) + i32(2)) * i32(BN) + lane_k32
            idx_next2 = i32(-1)
            if kt_next2 < K_len:
                idx_next2 = fx.generic_load(topk_tok + i64(kt_next2), dtype=i32, count=1, nontemporal=True)

            if cur_nonempty:
                stage_elem = stage_s * i32(_KV_TILE_ELEMS)
                v_stage0 = v_base0 + stage_elem
                vpe_stage0 = vpe_base0 + stage_s * i32(_KPE_TILE_ELEMS)

                def _load_k32(dt):
                    blk, sub = dt // 8, dt % 8
                    base_e = v_stage0 if const_expr(sub == 0) else (v_stage0 ^ i32(sub * 16))
                    p0 = fx.add_offset(kv_smem_ptr, fx.make_int_tuple(base_e + i32(blk * 128)))
                    p1 = fx.add_offset(kv_smem_ptr, fx.make_int_tuple(base_e + i32(blk * 128 + 16 * D_V)))
                    d0_t, d1_t = fx.make_rmem_tensor(tr_layout, bf16), fx.make_rmem_tensor(tr_layout, bf16)
                    fx.copy(tr16_atom, fx.make_view(p0, tr_layout), d0_t)
                    fx.copy(tr16_atom, fx.make_view(p1, tr_layout), d1_t)
                    return Vec(d0_t.load()).shuffle(Vec(d1_t.load()), [0, 1, 2, 3, 4, 5, 6, 7])

                def _load_kpe32(dt):
                    base_e = vpe_stage0 if const_expr(dt == 0) else (vpe_stage0 ^ i32(dt * 16))
                    p0 = fx.add_offset(kpe_smem_ptr, fx.make_int_tuple(base_e))
                    p1 = fx.add_offset(kpe_smem_ptr, fx.make_int_tuple(base_e + i32(16 * _D_ROPE)))
                    d0_t, d1_t = fx.make_rmem_tensor(tr_layout, bf16), fx.make_rmem_tensor(tr_layout, bf16)
                    fx.copy(tr16_atom, fx.make_view(p0, tr_layout), d0_t)
                    fx.copy(tr16_atom, fx.make_view(p1, tr_layout), d1_t)
                    return Vec(d0_t.load()).shuffle(Vec(d1_t.load()), [0, 1, 2, 3, 4, 5, 6, 7])

                # Grouped-2 pipelined dQ = dS @ K (32 MFMAs nope + 8 MFMAs rope, 0-BC!)
                v_pipe = [_load_k32(0), _load_k32(1)]
                rocdl.sched_barrier(0)
                for dt2 in range_constexpr((32 - _PV_DEPTH) // 2):
                    dt = dt2 * 2
                    vn0 = _load_k32(dt + _PV_DEPTH)
                    vn1 = _load_k32(dt + 1 + _PV_DEPTH)
                    dq_acc[dt] = _mfma(v_pipe[0], ds_a, dq_acc[dt])
                    dq_acc[dt + 1] = _mfma(v_pipe[1], ds_a, dq_acc[dt + 1])
                    rocdl.sched_dsrd(4)
                    rocdl.sched_mfma(2)
                    v_pipe = v_pipe[2:] + [vn0, vn1]
                if const_expr(HAS_ROPE):
                    vr_pipe = [_load_kpe32(0), _load_kpe32(1)]
                dq_acc[30] = _mfma(v_pipe[0], ds_a, dq_acc[30])
                dq_acc[31] = _mfma(v_pipe[1], ds_a, dq_acc[31])
                if const_expr(HAS_ROPE):
                    for dt in range_constexpr(4):
                        if const_expr(dt < 2):
                            vr_n = _load_kpe32(dt + 2)
                        dq_rope[dt] = _mfma(vr_pipe[0], ds_a, dq_rope[dt])
                        pk_rope[dt] = _mfma(vr_pipe[0], p_a, pk_rope[dt])
                        rocdl.sched_dsrd(2)
                        rocdl.sched_mfma(2)
                        if const_expr(dt < 2):
                            vr_pipe = vr_pipe[1:] + [vr_n]
                        elif const_expr(dt == 2):
                            vr_pipe = [vr_pipe[1]]
                rocdl.sched_barrier(0)

            res = yield [next_stage, vmask_next, idx_next2, ds_nxt, p_nxt] + dq_acc + dq_rope + pk_rope

        # Epilogue: 0-BC swizzled 128-bit coalesced NT store of dQ_nope (exact rope_fwd O-epilogue!)
        acc_f = [res[5 + dt] for dt in range_constexpr(32)]
        fx.gpu.barrier()
        head_ep = wave_id * i32(16) + lo
        sw_lo = (lo & i32(7)) << i32(1)
        grp_hi = grp >> i32(1)
        grp_lo4 = (grp & i32(1)) * i32(4)
        o_lds_row = head_ep * i32(D_V) + grp_lo4
        sw_o_wr = sw_lo | ((lo >> i32(3)) & i32(1))
        o_c8 = [((i32(dt * 2) + grp_hi) ^ sw_o_wr) * i32(8) for dt in range_constexpr(8)]
        for blk in range_constexpr(4):
            for sub in range_constexpr(8):
                dt = blk * 8 + sub
                o_p = fx.add_offset(kv_smem_ptr, fx.make_int_tuple(o_lds_row + o_c8[sub] + i32(blk * 128)))
                fx.make_view(o_p, tr_layout).store(acc_f[dt].to(bf16))
            rocdl.sched_barrier(0)
        rocdl.sched_barrier(0)
        fx.gpu.barrier()

        o_st_row0 = wave_id * i32(16)
        for r_loc_c in range_constexpr(16):
            sw_o = ((r_loc_c & 7) << 1) | ((r_loc_c >> 3) & 1)
            h_row = o_st_row0 + i32(r_loc_c)
            v8 = Vec(fx.make_view(fx.add_offset(kv_smem_ptr, fx.make_int_tuple(h_row * i32(D_V) + (lid ^ i32(sw_o)) * i32(8))), k_layout).load())
            fx.generic_store(dq_tok + i64(h_row * i32(D_QK) + lid * i32(8)), v8, nontemporal=True)

        if const_expr(HAS_ROPE):
            corr_tok = fx.get_iter(Corr) + i64(local_t) * i64(NUM_HEADS) + i64(hg_off)
            corr_h = fx.ptr_load(corr_tok + i64(head_ep))
            corr_v4 = fx.full(4, corr_h, f32)
            # Note: In _mfma(v_tr, ds_a, dq_rope), output has lane_row = head (lo), grp*4 + e = col (exact O-layout!)
            # So every lane's 4 elements belong to the SINGLE head head_ep -> corr_v4 applies directly (NO bpermute!)
            r_in8 = lid >> i32(3)
            c_in64 = (lid & i32(7)) * i32(8)
            for dt in range_constexpr(4):
                v_corr = fmath.fma(corr_v4, res[41 + dt], res[37 + dt]).to(bf16)
                c_off = i32(dt * 16) + grp * i32(4)
                fx.make_view(fx.add_offset(kpe_smem_ptr, fx.make_int_tuple(head_ep * i32(_D_ROPE) + c_off)), tr_layout).store(v_corr)
            fx.gpu.barrier()
            for r2 in range_constexpr(2):
                h_loc = wave_id * i32(16) + i32(r2 * 8) + r_in8
                vr8 = fx.ptr_load(kpe_smem_ptr + (h_loc * i32(_D_ROPE) + c_in64), result_type=v8bf_ty)
                fx.generic_store(dq_tok + i64(h_loc * i32(D_QK) + i32(D_V) + c_in64), vr8, nontemporal=True)
        elif const_expr(D_ROPE == 64):
            for r_step in range_constexpr(2):
                r_h = (i32(r_step * 256) + tid) >> i32(3)
                r_c = (tid & i32(7)) * i32(8)
                fx.generic_store(dq_tok + i64(r_h * i32(D_QK) + i32(D_V) + r_c), z8, nontemporal=True)

    @flyc.jit
    def launch_dsp_2wg(
        Q: fx.Tensor, KV: fx.Tensor, O: fx.Tensor, dO: fx.Tensor, TopK: fx.Tensor,
        LSE: fx.Tensor, Delta: fx.Tensor, Corr: fx.Tensor, dS_out: fx.Tensor, P_out: fx.Tensor,
        t_start: fx.Int32, t_chunk: fx.Int32, K_len: fx.Int32, num_kv_bytes: fx.Int32,
        scale: fx.Float32, stream: fx.Stream = fx.Stream(None),  # noqa: B008
    ):
        _bwd_dsp_2wg_kernel(
            Q, KV, O, dO, TopK, LSE, Delta, Corr, dS_out, P_out,
            t_start, t_chunk, K_len, num_kv_bytes, scale,
            value_attrs={"rocdl.waves_per_eu": 2, "rocdl.flat_work_group_size": "256,256"},
        ).launch(grid=(t_chunk * NUM_HG, 1, 1), block=(256, 1, 1), stream=stream)

    @flyc.jit
    def launch_dq_2wg(
        KV: fx.Tensor, TopK: fx.Tensor, dS_in: fx.Tensor, P_in: fx.Tensor, Corr: fx.Tensor,
        dQ: fx.Tensor, t_start: fx.Int32, t_chunk: fx.Int32, K_len: fx.Int32, num_kv_bytes: fx.Int32,
        stream: fx.Stream = fx.Stream(None),  # noqa: B008
    ):
        _bwd_dq_2wg_kernel(
            KV, TopK, dS_in, P_in, Corr, dQ, t_start, t_chunk, K_len, num_kv_bytes,
            value_attrs={"rocdl.waves_per_eu": 2, "rocdl.flat_work_group_size": "256,256"},
        ).launch(grid=(t_chunk * NUM_HG, 1, 1), block=(256, 1, 1), stream=stream)

    return launch_dsp_2wg, launch_dq_2wg
