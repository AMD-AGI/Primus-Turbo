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

"""128-head DeepSeek-V4 Pro sparse-MLA forward variants for MI355X (gfx950):
  1. build_h128_1wg(bn=32, kv_aux=0): 1 WG/token (8 waves, 128 KB LDS, BN=32, L1-cached KV)
  2. build_h128_1wg_bn64(kv_aux=0):   1 WG/token (8 waves, 128 KB LDS, BN=64 -> HALF the barriers!)
  3. build_h128_2wg():                2 WGs/token (grid=(T, 2), 4 waves/WG, 64 KB LDS -> 2 WGs/CU!)
"""

import math

import flydsl.compiler as flyc
import flydsl.expr as fx
import torch
from flydsl._mlir import ir
from flydsl._mlir.dialects import arith, llvm
from flydsl.expr import const_expr, range_constexpr, rocdl
from flydsl.expr import math as fmath
from flydsl.expr.typing import T
from flydsl.expr.typing import Vector as Vec

from primus_turbo.flydsl.utils import buffer_ops

_LOG2E = 1.4426950408889634
_LN2 = 0.6931471805599453
_D_LATENT = 512
_LAZY_THRESH = 32.0
_XCD_COUNT = 8
_XCD_CHUNK = 32
_PV_DEPTH = 4
_PV_EARLY = 2
_VMCNT_0_ONLY = 0x3F70


def _raw(v):
    return v.ir_value() if hasattr(v, "ir_value") else v


@fx.struct
class _SharedMem64K:
    kv: fx.Array[fx.BFloat16, 2 * 32 * _D_LATENT, 16]  # 64 KB -> 2 WGs/CU
    guard: fx.Array[fx.Int32, 4, 16]


def build_h128_2wg(has_sink: bool, d_qk: int, kv_aux: int = 0):
    """2 WGs per token (grid=(T, 2), 4 waves/WG, 64 KB LDS -> 2 WGs/CU = 8 waves/CU, independent barriers!)."""
    HAS_SINK = bool(has_sink)
    D_QK = int(d_qk)
    D_V = _D_LATENT
    BN = 32
    KV_TILE_ELEMS = BN * D_V
    KV_AUX = int(kv_aux)
    NUM_HEADS = 128
    STRIDE_Q_T = NUM_HEADS * D_QK
    STRIDE_O_T = NUM_HEADS * D_V
    Q_HG_BYTES = 64 * D_QK * 2
    O_HG_BYTES = 64 * D_V * 2
    LSE_HG_BYTES = 64 * 4
    XCD_GROUP = _XCD_COUNT * _XCD_CHUNK
    GRP_SHIFT = int(math.log2(XCD_GROUP))
    CHUNK_SHIFT = int(math.log2(_XCD_CHUNK))

    @flyc.kernel(known_block_size=[256, 1, 1])
    def _h128_2wg_kernel(
        Q: fx.Tensor,
        KV: fx.Tensor,
        TopK: fx.Tensor,
        Sink: fx.Tensor,
        O: fx.Tensor,
        LSE: fx.Tensor,
        num_tokens: fx.Int32,
        num_kv: fx.Int32,
        topk_k: fx.Int32,
        scale_log2e: fx.Float32,
    ):
        f32 = fx.Float32
        bf16 = fx.BFloat16
        i32 = fx.Int32
        i64 = fx.Int64

        tid = i32(fx.gpu.thread_idx.x)
        # Put hg inside block_idx.x (bid = tok_swz * 2 + hg) so BOTH head-groups of the same token
        # land on the SAME XCD and share the SAME 4 MB L2 cache slice!
        raw_bid = i32(fx.gpu.block_idx.x)
        hg = raw_bid & i32(1)
        bid = raw_bid >> i32(1)

        full_tokens = (num_tokens >> i32(GRP_SHIFT)) << i32(GRP_SHIFT)
        in_full = bid < full_tokens
        grp_b = bid >> i32(GRP_SHIFT)
        rem_b = bid & i32(XCD_GROUP - 1)
        xcd = rem_b & i32(_XCD_COUNT - 1)
        loc = rem_b >> i32(3)
        tok = in_full.select((grp_b << i32(GRP_SHIFT)) + (xcd << i32(CHUNK_SHIFT)) + loc, bid)

        wave_id = i32(rocdl.readfirstlane(T.i32, _raw(tid >> i32(6))))  # 0..3
        lid = tid & i32(63)
        lo = lid & i32(15)
        grp = lid >> i32(4)

        lds = fx.SharedAllocator().allocate(_SharedMem64K).peek()
        kv_smem_ptr = lds.kv.ptr
        kv_lds_base_i32 = i32(rocdl.readfirstlane(T.i32, _raw(i32(fx.ptrtoint(kv_smem_ptr)))))
        if tid == i32(0):
            fx.make_view(lds.guard.ptr, fx.make_layout(1, 1)).store(Vec.from_elements([i32(0)], i32))

        tok64 = i64(tok)
        hg64 = i64(hg)
        q_rsrc = buffer_ops.create_buffer_resource(
            Q,
            max_size=False,
            num_records_bytes=i64(Q_HG_BYTES),
            base_byte_offset=tok64 * i64(STRIDE_Q_T * 2) + hg64 * i64(Q_HG_BYTES),
        )

        o_ptr = fx.add_offset(fx.get_iter(O), tok64 * i64(STRIDE_O_T) + hg64 * i64(64 * D_V))
        o_buf = fx.logical_divide(
            rocdl.make_buffer_tensor(fx.make_view(o_ptr, fx.make_layout(64 * D_V, 1)), num_records_bytes=O_HG_BYTES),
            fx.make_layout(1, 1),
        )

        topk_k64 = i64(topk_k)
        topk_ptr = fx.add_offset(fx.get_iter(TopK), tok64 * topk_k64)
        topk_buf = fx.logical_divide(
            rocdl.make_buffer_tensor(
                fx.make_view(topk_ptr, fx.make_layout(topk_k64, 1)),
                num_records_bytes=(topk_k64 * i64(4)).ir_value(),
            ),
            fx.make_layout(1, 1),
        )

        lse_ptr = fx.add_offset(fx.get_iter(LSE), tok64 * i64(NUM_HEADS) + hg64 * i64(64))
        lse_buf = fx.logical_divide(
            rocdl.make_buffer_tensor(fx.make_view(lse_ptr, fx.make_layout(64, 1)), num_records_bytes=LSE_HG_BYTES),
            fx.make_layout(1, 1),
        )

        kv_total_bytes = i64(num_kv) * i64(D_QK) * i64(2)
        kv_rsrc = buffer_ops.create_buffer_resource(KV, max_size=False, num_records_bytes=kv_total_bytes)

        load_32_i32 = fx.make_copy_atom(rocdl.BufferCopy32b(), i32)
        load_32_f32 = fx.make_copy_atom(rocdl.BufferCopy32b(), f32)
        store_128_bf16 = fx.make_copy_atom(rocdl.BufferCopy128b(cache_modifier=2), bf16)
        store_32_f32 = fx.make_copy_atom(rocdl.BufferCopy32b(cache_modifier=2), f32)
        tr16_atom = fx.make_copy_atom(rocdl.cdna4.LDSReadTrans16_64b(), bf16)
        mma_atom = fx.make_mma_atom(rocdl.MFMA(16, 16, 32, bf16))

        pair_i32_ty = ir.Type.parse("!llvm.struct<(i32, i32)>")
        tr_layout = fx.make_layout(4, 1)
        k_layout = fx.make_layout(8, 1)
        f4_layout = fx.make_layout(4, 1)

        def _fmax(a, b):
            res = arith.MaxNumFOp(_raw(a), _raw(b), fastmath=arith.FastMathFlags.nnan).result
            return Vec(res) if isinstance(a, Vec) else f32(res)

        def _reduce4_max(x):
            xi = llvm.bitcast(T.i32, _raw(f32(x)))
            s16 = rocdl.permlane16_swap(pair_i32_ty, xi, xi, False, True)
            m1 = _fmax(f32(llvm.bitcast(T.f32, llvm.extractvalue(T.i32, s16, [0]))),
                       f32(llvm.bitcast(T.f32, llvm.extractvalue(T.i32, s16, [1]))))
            m1i = llvm.bitcast(T.i32, _raw(m1))
            s32 = rocdl.permlane32_swap(pair_i32_ty, m1i, m1i, False, True)
            return _fmax(f32(llvm.bitcast(T.f32, llvm.extractvalue(T.i32, s32, [0]))),
                         f32(llvm.bitcast(T.f32, llvm.extractvalue(T.i32, s32, [1]))))

        def _reduce4_sum(x):
            xi = llvm.bitcast(T.i32, _raw(f32(x)))
            s16 = rocdl.permlane16_swap(pair_i32_ty, xi, xi, False, True)
            m1 = (f32(llvm.bitcast(T.f32, llvm.extractvalue(T.i32, s16, [0]))) +
                  f32(llvm.bitcast(T.f32, llvm.extractvalue(T.i32, s16, [1]))))
            m1i = llvm.bitcast(T.i32, _raw(m1))
            s32 = rocdl.permlane32_swap(pair_i32_ty, m1i, m1i, False, True)
            return (f32(llvm.bitcast(T.f32, llvm.extractvalue(T.i32, s32, [0]))) +
                    f32(llvm.bitcast(T.f32, llvm.extractvalue(T.i32, s32, [1]))))

        def _hw_exp2(x):
            return f32(rocdl.exp2(f32.ir_type, _raw(f32(x))))

        def _hw_rcp(x):
            return f32(rocdl.rcp(f32.ir_type, _raw(f32(x))))

        def _mfma(a_vec, b_vec, c_vec):
            a_f = fx.make_rmem_tensor(k_layout, bf16)
            b_f = fx.make_rmem_tensor(k_layout, bf16)
            d_f = fx.make_rmem_tensor(f4_layout, f32)
            a_f.store(Vec(a_vec))
            b_f.store(Vec(b_vec))
            d_f.store(Vec(c_vec))
            fx.gemm(mma_atom, d_f, a_f, b_f, d_f)
            return Vec(d_f.load())

        sw_lo = (lo & i32(7)) << i32(1)
        dma_wave_row0 = wave_id * i32(8)
        dma_lds_wave_base = kv_lds_base_i32 + dma_wave_row0 * i32(D_V * 2)
        lane_k32 = lid & i32(31)
        grp_sh2 = grp * i32(4)

        def _raw_dma_16(rsrc, lds_addr_i32, voff_elems, soff_elems, aux_val):
            lds_lane0 = rocdl.readfirstlane(i64.ir_type, i64(lds_addr_i32).ir_value())
            lds_p = buffer_ops.create_llvm_ptr(lds_lane0, address_space=3)
            rocdl.raw_ptr_buffer_load_lds(
                rsrc, lds_p, i32(16), voff_elems << i32(1), soff_elems << i32(1), i32(0), int(aux_val)
            )

        def _issue_kv_dma(idx_vec, lds_stage_base):
            dma_src_base = lid * i32(8)
            soffs = []
            for r_loc in range_constexpr(8):
                lane_sel = dma_wave_row0 + i32(r_loc)
                row_id = i32(rocdl.readlane(T.i32, _raw(idx_vec), _raw(lane_sel)))
                soffs.append(row_id * i32(D_QK))
            for r_loc in range_constexpr(8):
                src_elem = dma_src_base ^ i32(r_loc * 16)
                lds_addr = lds_stage_base + i32(r_loc * D_V * 2)
                _raw_dma_16(kv_rsrc, lds_addr, src_elem, soffs[r_loc], KV_AUX)

        idx_tmp = fx.make_rmem_tensor(fx.make_layout(1, 1), i32)
        fx.copy(load_32_i32, fx.slice(topk_buf, (None, lane_k32)), idx_tmp)
        idx_0 = Vec(idx_tmp.load())[0]

        q_dma_row0 = wave_id * i32(16)
        q_dma_lds_base = kv_lds_base_i32 + q_dma_row0 * i32(D_V * 2)
        for r_idx in range(i32(0), i32(16), i32(1)):
            r_loc = i32(r_idx)
            sw_q = (r_loc & i32(7)) << i32(1)
            soff_q = (q_dma_row0 + r_loc) * i32(D_QK)
            src_q = (lid ^ sw_q) * i32(8)
            lds_q = q_dma_lds_base + r_loc * i32(D_V * 2)
            _raw_dma_16(q_rsrc, lds_q, src_q, soff_q, 3)

        rocdl.s_waitcnt(_VMCNT_0_ONLY)
        fx.gpu.barrier()

        k_offs4_base = [lo * i32(D_V) + ((i32(s * 4) + grp) ^ sw_lo) * i32(8) for s in range_constexpr(4)]
        q_wave_off = wave_id * i32(16 * D_V)
        q_regs = []
        for ks in range_constexpr(16):
            blk = ks // 4
            sub = ks % 4
            p_q = fx.add_offset(kv_smem_ptr, fx.make_int_tuple(q_wave_off + k_offs4_base[sub] + i32(blk * 128)))
            q_regs.append(Vec(fx.make_view(p_q, k_layout).load()))
        rocdl.sched_barrier(0)
        fx.gpu.barrier()

        num_tiles = topk_k >> i32(5)
        vmask_0 = i32(rocdl.ballot(T.i64, _raw(i32(idx_0) >= i32(0))))
        if vmask_0 != i32(0):
            _issue_kv_dma(idx_0, dma_lds_wave_base)
        fx.copy(load_32_i32, fx.slice(topk_buf, (None, i32(BN) + lane_k32)), idx_tmp)
        idx_1 = Vec(idx_tmp.load())[0]

        lo_d4 = lo >> i32(2)
        lo_m4 = lo & i32(3)
        v_r = grp * i32(4) + lo_d4
        sw_v = (v_r & i32(7)) << i32(1)
        v_c0_bit = lo_m4 >> i32(1)
        v_rem4 = (lo_m4 & i32(1)) * i32(4)
        v_row_base = v_r * i32(D_V) + v_rem4
        v_offs4_base = [v_row_base + ((i32(t * 2) + v_c0_bit) ^ sw_v) * i32(8) for t in range_constexpr(4)]

        NEG_INF = f32(float("-inf"))
        THRESH = f32(_LAZY_THRESH) * _hw_rcp(scale_log2e)
        scale_v4 = fx.full(4, scale_log2e, f32)

        def _mask_v4(vec4, vmask_shifted, bit_off):
            elems = []
            for i in range_constexpr(4):
                bit = (vmask_shifted >> i32(bit_off + i)) & i32(1)
                elems.append((bit != i32(0)).select(vec4[i], NEG_INF))
            return Vec.from_elements(elems, f32)

        z4 = fx.full(4, f32(0.0), f32)
        init_state = [i32(0), vmask_0, idx_1, NEG_INF, f32(0.0)] + [z4 for _ in range_constexpr(32)]

        for tile_idx, state in range(i32(0), num_tiles, i32(1), init=init_state):
            stage = state[0]
            vmask_cur = i32(rocdl.readfirstlane(T.i32, _raw(state[1])))
            idx_next = state[2]
            m_cur = state[3]
            l_cur = state[4]
            o_acc = [state[5 + dt] for dt in range_constexpr(32)]

            stage_s = i32(rocdl.readfirstlane(T.i32, _raw(stage)))
            cur_nonempty = vmask_cur != i32(0)

            if cur_nonempty:
                rocdl.s_waitcnt(_VMCNT_0_ONLY)
                rocdl.sched_barrier(0)
                rocdl.s_barrier()
                rocdl.sched_barrier(0)

            next_stage = cur_nonempty.select(stage_s ^ i32(1), stage_s)
            has_next = (i32(tile_idx) + i32(1)) < num_tiles
            vmask_next_raw = i32(rocdl.ballot(T.i64, _raw(i32(idx_next) >= i32(0))))
            vmask_next = has_next.select(vmask_next_raw, i32(0))

            if vmask_next != i32(0):
                next_stage_s = i32(rocdl.readfirstlane(T.i32, _raw(next_stage)))
                dma_lds_next = dma_lds_wave_base + next_stage_s * i32(KV_TILE_ELEMS * 2)
                _issue_kv_dma(idx_next, dma_lds_next)

            kt_next2 = (i32(tile_idx) + i32(2)) * i32(BN)
            fx.copy(load_32_i32, fx.slice(topk_buf, (None, kt_next2 + lane_k32)), idx_tmp)
            idx_next2 = Vec(idx_tmp.load())[0]

            if cur_nonempty:
                stage_elem = stage_s * i32(KV_TILE_ELEMS)
                k_offs4 = [k_offs4_base[s] + stage_elem for s in range_constexpr(4)]

                def _load_k(ks, hi):
                    blk = ks // 4
                    sub = ks % 4
                    off = k_offs4[sub] + i32(blk * 128 + hi * 16 * D_V)
                    return fx.make_view(fx.add_offset(kv_smem_ptr, fx.make_int_tuple(off)), k_layout).load()

                s_lo = fx.full(4, f32(0.0), f32)
                s_hi = fx.full(4, f32(0.0), f32)
                k0, k1, k2, k3 = _load_k(0, 0), _load_k(0, 1), _load_k(1, 0), _load_k(1, 1)
                rocdl.sched_barrier(0)
                for ks in range_constexpr(14):
                    kn0 = _load_k(ks + 2, 0)
                    s_lo = _mfma(k0, q_regs[ks], s_lo)
                    rocdl.sched_dsrd(1)
                    rocdl.sched_mfma(1)
                    kn1 = _load_k(ks + 2, 1)
                    s_hi = _mfma(k1, q_regs[ks], s_hi)
                    rocdl.sched_dsrd(1)
                    rocdl.sched_mfma(1)
                    k0, k1, k2, k3 = k2, k3, kn0, kn1
                s_lo = _mfma(k0, q_regs[14], s_lo)
                s_hi = _mfma(k1, q_regs[14], s_hi)
                s_lo = _mfma(k2, q_regs[15], s_lo)
                s_hi = _mfma(k3, q_regs[15], s_hi)
                rocdl.sched_barrier(0)

                v_offs4 = [v_offs4_base[t] + stage_elem for t in range_constexpr(4)]

                def _load_v32(dt):
                    blk = dt // 8
                    sub = dt % 8
                    base_e = v_offs4[sub] if const_expr(sub < 4) else (v_offs4[sub - 4] ^ i32(64))
                    p0 = fx.add_offset(kv_smem_ptr, fx.make_int_tuple(base_e + i32(blk * 128)))
                    p1 = fx.add_offset(kv_smem_ptr, fx.make_int_tuple(base_e + i32(blk * 128 + 16 * D_V)))
                    d0_t = fx.make_rmem_tensor(tr_layout, bf16)
                    d1_t = fx.make_rmem_tensor(tr_layout, bf16)
                    fx.copy(tr16_atom, fx.make_view(p0, tr_layout), d0_t)
                    fx.copy(tr16_atom, fx.make_view(p1, tr_layout), d1_t)
                    return Vec(d0_t.load()).shuffle(Vec(d1_t.load()), [0, 1, 2, 3, 4, 5, 6, 7])

                v_pipe = [_load_v32(p) for p in range_constexpr(_PV_EARLY)]

                if vmask_cur != i32(-1):
                    vmask_sh = vmask_cur >> grp_sh2
                    s_lo = _mask_v4(s_lo, vmask_sh, 0)
                    s_hi = _mask_v4(s_hi, vmask_sh, 16)

                mv = _fmax(s_lo, s_hi)
                m_loc = _fmax(_fmax(mv[0], mv[1]), _fmax(mv[2], mv[3]))

                m_new = m_cur
                l_scaled = l_cur
                any_over = rocdl.ballot(T.i64, (m_loc > (m_cur + THRESH)).ir_value()) != i64(0)
                if any_over:
                    m_tile = _reduce4_max(m_loc)
                    need_rescale = rocdl.ballot(T.i64, (m_tile > (m_cur + THRESH)).ir_value()) != i64(0)
                    if need_rescale:
                        m_new = _fmax(m_cur, m_tile)
                        has_prev = rocdl.ballot(T.i64, (l_cur > f32(0.0)).ir_value()) != i64(0)
                        if has_prev:
                            alpha = _hw_exp2((m_cur - m_new) * scale_log2e)
                            l_scaled = l_cur * alpha
                            alpha_v4 = fx.full(4, alpha, f32)
                            for dt in range_constexpr(32):
                                o_acc[dt] = o_acc[dt] * alpha_v4

                m_neg_v4 = fx.full(4, f32(0.0) - m_new * scale_log2e, f32)
                d_lo = fmath.fma(s_lo, scale_v4, m_neg_v4)
                d_hi = fmath.fma(s_hi, scale_v4, m_neg_v4)
                e_lo = Vec.from_elements([_hw_exp2(d_lo[i]) for i in range_constexpr(4)], f32)
                e_hi = Vec.from_elements([_hw_exp2(d_hi[i]) for i in range_constexpr(4)], f32)

                l_v4 = e_lo + e_hi
                l_loc = (l_v4[0] + l_v4[1]) + (l_v4[2] + l_v4[3])
                l_cur = l_scaled + l_loc
                m_cur = m_new

                p_bf = e_lo.to(bf16).shuffle(e_hi.to(bf16), [0, 1, 2, 3, 4, 5, 6, 7])

                for p in range_constexpr(_PV_EARLY, _PV_DEPTH):
                    v_pipe.append(_load_v32(p))
                for dt in range_constexpr(32 - _PV_DEPTH):
                    vn = _load_v32(dt + _PV_DEPTH)
                    o_acc[dt] = _mfma(v_pipe[0], p_bf, o_acc[dt])
                    rocdl.sched_dsrd(2)
                    rocdl.sched_mfma(1)
                    v_pipe = v_pipe[1:] + [vn]
                for p in range_constexpr(_PV_DEPTH):
                    dt = 32 - _PV_DEPTH + p
                    o_acc[dt] = _mfma(v_pipe[p], p_bf, o_acc[dt])
                rocdl.sched_barrier(0)

            results = yield [next_stage, vmask_next, idx_next2, m_cur, l_cur] + o_acc

        m_final = results[3] * scale_log2e
        l_final = _reduce4_sum(results[4])
        acc_final = [results[5 + dt] for dt in range_constexpr(32)]

        head_ep = wave_id * i32(16) + lo
        if const_expr(HAS_SINK):
            sink_buf = fx.logical_divide(rocdl.make_buffer_tensor(Sink), fx.make_layout(1, 1))
            sink_tmp = fx.make_rmem_tensor(fx.make_layout(1, 1), f32)
            fx.copy(load_32_f32, fx.slice(sink_buf, (None, hg * i32(64) + head_ep)), sink_tmp)
            sink_log2 = Vec(sink_tmp.load())[0] * f32(_LOG2E)
            m_f = _fmax(m_final, sink_log2)
            af = _hw_exp2(m_final - m_f)
            l_t = l_final * af + _hw_exp2(sink_log2 - m_f)
            inv_l = f32(af * _hw_rcp(l_t))
            lse_val = m_f * f32(_LN2) + fmath.log(l_t)
        else:
            has_any = l_final > f32(0.0)
            inv_l = f32(has_any.select(_hw_rcp(l_final), f32(0.0)))
            lse_val = has_any.select(m_final * f32(_LN2) + fmath.log(l_final), NEG_INF)

        fx.gpu.barrier()

        inv_l_v4 = fx.full(4, inv_l, f32)
        grp_hi = grp >> i32(1)
        grp_lo4 = (grp & i32(1)) * i32(4)
        o_lds_row = head_ep * i32(D_V) + grp_lo4
        sw_o_wr = sw_lo | ((lo >> i32(3)) & i32(1))
        o_c8 = [((i32(dt * 2) + grp_hi) ^ sw_o_wr) * i32(8) for dt in range_constexpr(8)]
        for blk in range_constexpr(4):
            for sub in range_constexpr(8):
                dt = blk * 8 + sub
                o_bf4 = (acc_final[dt] * inv_l_v4).to(bf16)
                o_p = fx.add_offset(kv_smem_ptr, fx.make_int_tuple(o_lds_row + o_c8[sub] + i32(blk * 128)))
                fx.make_view(o_p, tr_layout).store(o_bf4)
            rocdl.sched_barrier(0)

        rocdl.sched_barrier(0)
        fx.gpu.barrier()

        o_st_reg = fx.make_rmem_tensor(k_layout, bf16)
        o_st_row0 = wave_id * i32(16)
        for r_idx in range(i32(0), i32(16), i32(1)):
            r_loc = i32(r_idx)
            sw_o = ((r_loc & i32(7)) << i32(1)) | ((r_loc >> i32(3)) & i32(1))
            h_row = o_st_row0 + r_loc
            lds_o_off = h_row * i32(D_V) + (lid ^ sw_o) * i32(8)
            o_vec8 = Vec(fx.make_view(fx.add_offset(kv_smem_ptr, fx.make_int_tuple(lds_o_off)), k_layout).load())
            o_st_reg.store(o_vec8)
            fx.copy(store_128_bf16, o_st_reg, fx.slice(o_buf, (None, h_row * i32(D_V) + lid * i32(8))))

        if grp == i32(0):
            lse_reg = fx.make_rmem_tensor(fx.make_layout(1, 1), f32)
            lse_reg.store(Vec.from_elements([lse_val], f32))
            fx.copy(store_32_f32, lse_reg, fx.slice(lse_buf, (None, head_ep)))

    @flyc.jit
    def launch_h128_2wg(
        Q: fx.Tensor,
        KV: fx.Tensor,
        TopK: fx.Tensor,
        Sink: fx.Tensor,
        O: fx.Tensor,
        LSE: fx.Tensor,
        num_tokens: fx.Int32,
        num_kv: fx.Int32,
        topk_k: fx.Int32,
        scale_log2e: fx.Float32,
        stream: fx.Stream = fx.Stream(None),  # noqa: B008
    ):
        _h128_2wg_kernel(
            Q, KV, TopK, Sink, O, LSE, num_tokens, num_kv, topk_k, scale_log2e,
            value_attrs={"rocdl.waves_per_eu": 2, "rocdl.flat_work_group_size": "256,256"},
        ).launch(grid=(num_tokens * 2, 1, 1), block=(256, 1, 1), stream=stream)

    return launch_h128_2wg

