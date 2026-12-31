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

"""32-heads-per-wave (32H x 1D, AGPR-resident O, ZERO extra barriers) sparse-MLA forward kernel for MI355X.

Why this beats BOTH 4H x 1D and 2H x 2D on MI355X (gfx950):
  - rocprofv3 showed 4H x 1D (16 heads/wave) spends 68%-78% of stall cycles in SQ_WAIT_INST_LDS
    because 2x ds_read_b64_tr_b16 (32 cyc across 4 SIMDs) bottlenecks 1x 16-cyc PV MFMA.
  - 2H x 2D cut tr16 in half but added +2 cross-wave s_barriers per tile (D-split), losing 23%.
  - 32H x 1D keeps ALL 512 latent dims per wave (ZERO D-split, ZERO s_red, ONLY 1 s_barrier/tile!)
    while holding 2 head-tiles (32 heads) per wave:
      * o_acc0[32] + o_acc1[32] = 256 regs live in CDNA4 AGPRs (waves_per_eu=1 -> 512 unified regs!).
      * q_regs0[16] + q_regs1[16] = 128 VGPRs (zero spills!).
      * Every K ds_read_b128 feeds 2 QK MFMAs (2x less QK LDS traffic!).
      * Every V^T ds_read_b64_tr_b16 pair feeds 2 PV MFMAs (2x less PV tr16 traffic!).
      * For H=64 (GLM-5.3 / Flash): 2 waves/WG (128 threads), 72 KB LDS -> 2 independent WGs/CU
        occupying ALL 4/4 SIMDs with only 2-wave barriers!
      * For H=128 (DSv4-Pro): 4 waves/WG (256 threads), 128 KB LDS -> 1 WG/CU occupying ALL 4/4
        SIMDs, sharing ONE KV load across ALL 128 heads!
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
_D_ROPE = 64
_BLOCK_N = 32
_KV_TILE_ELEMS = _BLOCK_N * _D_LATENT  # 16384 bf16 = 32 KB
_KV_LDS_ELEMS = 2 * _KV_TILE_ELEMS  # 32768 bf16 = 64 KB
_KPE_TILE_ELEMS = _BLOCK_N * _D_ROPE  # 2048 bf16 = 4 KB
_KPE_LDS_ELEMS = 2 * _KPE_TILE_ELEMS  # 4096 bf16 = 8 KB
_LAZY_THRESH = 32.0
_XCD_COUNT = 8
_PV_DEPTH = 2
_PV_EARLY = 2
_VMCNT_0_ONLY = 0x3F70


def _raw(v):
    return v.ir_value() if hasattr(v, "ir_value") else v


@fx.struct
class _Shared64K:
    kv: fx.Array[fx.BFloat16, _KV_LDS_ELEMS, 16]  # 64 KB
    guard: fx.Array[fx.Int32, 4, 16]


@fx.struct
class _Shared72K:
    kv: fx.Array[fx.BFloat16, _KV_LDS_ELEMS, 16]  # 64 KB
    kpe: fx.Array[fx.BFloat16, _KPE_LDS_ELEMS, 16]  # 8 KB -> 72 KB (2 WGs/CU = 144 KB <= 160 KB!)


@fx.struct
class _Shared128K:
    kv: fx.Array[fx.BFloat16, 128 * _D_LATENT, 16]  # 128 KB (1-pass 128-head Q/O + 64 KB ping-pong KV)
    guard: fx.Array[fx.Int32, 4, 16]


def build_fwd_32h(has_sink: bool, d_qk: int, has_rope: bool, num_heads: int = 64, xcd_chunk: int = 16, kv_aux: int = 1, num_hg: int = 1):
    HAS_SINK = bool(has_sink)
    HAS_ROPE = bool(has_rope)
    D_QK = int(d_qk)
    D_V = _D_LATENT
    BN = _BLOCK_N
    NUM_HEADS = int(num_heads)
    NUM_HG = int(num_hg)
    assert NUM_HEADS in (64, 128) and NUM_HG in (1, 2)
    HEADS_PER_WG = NUM_HEADS // NUM_HG
    assert HEADS_PER_WG in (64, 128)
    NUM_WAVES = HEADS_PER_WG // 32  # 2 waves for 64h/WG, 4 waves for 128h/WG
    BLOCK_THREADS = NUM_WAVES * 64  # 128 or 256
    ROWS_PER_WAVE_KV = BN // NUM_WAVES  # 16 or 8
    KV_AUX = int(kv_aux)
    STRIDE_Q_T = NUM_HEADS * D_QK
    STRIDE_O_T = NUM_HEADS * D_V
    Q_WG_BYTES = HEADS_PER_WG * D_QK * 2
    O_WG_BYTES = HEADS_PER_WG * D_V * 2
    LSE_WG_BYTES = HEADS_PER_WG * 4
    XCD_GROUP = _XCD_COUNT * int(xcd_chunk)
    GRP_SHIFT = int(math.log2(XCD_GROUP))
    CHUNK_SHIFT = int(math.log2(int(xcd_chunk)))

    @flyc.kernel(known_block_size=[BLOCK_THREADS, 1, 1])
    def sparse_mla_fwd_32h_kernel(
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
        raw_bid = i32(fx.gpu.block_idx.x)
        hg = (raw_bid & i32(1)) if const_expr(NUM_HG == 2) else i32(0)
        bid = (raw_bid >> i32(1)) if const_expr(NUM_HG == 2) else raw_bid

        full_tokens = (num_tokens >> i32(GRP_SHIFT)) << i32(GRP_SHIFT)
        in_full = bid < full_tokens
        grp_b = bid >> i32(GRP_SHIFT)
        rem_b = bid & i32(XCD_GROUP - 1)
        xcd_raw = rem_b & i32(_XCD_COUNT - 1)
        xcd = ((grp_b & i32(1)) != i32(0)).select(i32(_XCD_COUNT - 1) - xcd_raw, xcd_raw)
        loc = rem_b >> i32(3)
        tok = in_full.select((grp_b << i32(GRP_SHIFT)) + (xcd << i32(CHUNK_SHIFT)) + loc, bid)

        wave_id = i32(rocdl.readfirstlane(T.i32, _raw(tid >> i32(6))))
        lid = tid & i32(63)
        lo = lid & i32(15)
        grp = lid >> i32(4)

        if const_expr(HAS_ROPE):
            lds = fx.SharedAllocator().allocate(_Shared72K).peek()
            kv_smem_ptr = lds.kv.ptr
            kpe_smem_ptr = lds.kpe.ptr
            kpe_lds_base_i32 = i32(rocdl.readfirstlane(T.i32, _raw(i32(fx.ptrtoint(kpe_smem_ptr)))))
        elif const_expr(HEADS_PER_WG == 128):
            lds = fx.SharedAllocator().allocate(_Shared128K).peek()
            kv_smem_ptr = lds.kv.ptr
            kpe_smem_ptr = lds.kv.ptr
            kpe_lds_base_i32 = i32(0)
            if tid == i32(0):
                fx.make_view(lds.guard.ptr, fx.make_layout(1, 1)).store(Vec.from_elements([i32(0)], i32))
        else:
            lds = fx.SharedAllocator().allocate(_Shared64K).peek()
            kv_smem_ptr = lds.kv.ptr
            kpe_smem_ptr = lds.kv.ptr
            kpe_lds_base_i32 = i32(0)
            if tid == i32(0):
                fx.make_view(lds.guard.ptr, fx.make_layout(1, 1)).store(Vec.from_elements([i32(0)], i32))

        kv_lds_base_i32 = i32(rocdl.readfirstlane(T.i32, _raw(i32(fx.ptrtoint(kv_smem_ptr)))))

        tok64 = i64(tok)
        hg64 = i64(hg)
        q_rsrc = buffer_ops.create_buffer_resource(
            Q,
            max_size=False,
            num_records_bytes=i64(Q_WG_BYTES),
            base_byte_offset=tok64 * i64(STRIDE_Q_T * 2) + hg64 * i64(Q_WG_BYTES),
        )
        q_ptr = fx.add_offset(fx.get_iter(Q), tok64 * i64(STRIDE_Q_T) + hg64 * i64(HEADS_PER_WG * D_QK))
        q_buf = fx.logical_divide(
            rocdl.make_buffer_tensor(fx.make_view(q_ptr, fx.make_layout(HEADS_PER_WG * D_QK, 1)), num_records_bytes=Q_WG_BYTES),
            fx.make_layout(1, 1),
        )
        o_ptr = fx.add_offset(fx.get_iter(O), tok64 * i64(STRIDE_O_T) + hg64 * i64(HEADS_PER_WG * D_V))
        o_buf = fx.logical_divide(
            rocdl.make_buffer_tensor(fx.make_view(o_ptr, fx.make_layout(HEADS_PER_WG * D_V, 1)), num_records_bytes=O_WG_BYTES),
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
        lse_ptr = fx.add_offset(fx.get_iter(LSE), tok64 * i64(NUM_HEADS) + hg64 * i64(HEADS_PER_WG))
        lse_buf = fx.logical_divide(
            rocdl.make_buffer_tensor(fx.make_view(lse_ptr, fx.make_layout(HEADS_PER_WG, 1)), num_records_bytes=LSE_WG_BYTES),
            fx.make_layout(1, 1),
        )
        kv_total_bytes = i64(num_kv) * i64(D_QK) * i64(2)
        kv_rsrc = buffer_ops.create_buffer_resource(KV, max_size=False, num_records_bytes=kv_total_bytes)

        load_32_i32 = fx.make_copy_atom(rocdl.BufferCopy32b(), i32)
        load_32_f32 = fx.make_copy_atom(rocdl.BufferCopy32b(), f32)
        load_128_bf16_nt = fx.make_copy_atom(rocdl.BufferCopy128b(cache_modifier=3), bf16)
        store_128_bf16 = fx.make_copy_atom(rocdl.BufferCopy128b(cache_modifier=3), bf16)
        store_32_f32 = fx.make_copy_atom(rocdl.BufferCopy32b(cache_modifier=3), f32)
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

        def _raw_dma_16(rsrc, lds_addr_i32, voff_elems, soff_elems, aux_val):
            lds_lane0 = rocdl.readfirstlane(i64.ir_type, i64(lds_addr_i32).ir_value())
            lds_p = buffer_ops.create_llvm_ptr(lds_lane0, address_space=3)
            rocdl.raw_ptr_buffer_load_lds(
                rsrc, lds_p, i32(16), voff_elems << i32(1), soff_elems << i32(1), i32(0), int(aux_val)
            )

        sw_lo = (lo & i32(7)) << i32(1)
        dma_wave_row0 = wave_id * i32(ROWS_PER_WAVE_KV)
        dma_lds_wave_base = kv_lds_base_i32 + dma_wave_row0 * i32(D_V * 2)
        kpe_lds_wave_base = kpe_lds_base_i32 + dma_wave_row0 * i32(_D_ROPE * 2)
        lane_k32 = lid & i32(31)
        grp_sh2 = grp * i32(4)
        dma_src_base = lid * i32(8)

        pe_lane_r = lid >> i32(3)
        pe_lane_c = lid & i32(7)

        def _issue_kv_dma(idx_vec, lds_stage_base, lds_pe_stage_base):
            # ROWS_PER_WAVE_KV = 16 (H=64, 2 waves) or 8 (H=128, 4 waves).
            # Notice dma_wave_row0 is always a multiple of 8, so (dma_wave_row0 + r_loc) & 7 == r_loc & 7!
            soffs = []
            for r_loc in range_constexpr(ROWS_PER_WAVE_KV):
                lane_sel = dma_wave_row0 + i32(r_loc)
                row_id = i32(rocdl.readlane(T.i32, _raw(idx_vec), _raw(lane_sel)))
                soffs.append(row_id * i32(D_QK))
            for r_loc in range_constexpr(ROWS_PER_WAVE_KV):
                src_elem = dma_src_base ^ i32((r_loc & 7) * 16)
                lds_addr = lds_stage_base + i32(r_loc * D_V * 2)
                _raw_dma_16(kv_rsrc, lds_addr, src_elem, soffs[r_loc], KV_AUX)
            if const_expr(HAS_ROPE):
                # Each 8-row K_pe DMA loads 8 rows x 64 cols = 1 KB into kpe_lds
                n_pe = ROWS_PER_WAVE_KV // 8  # 2 for H=64 (2 waves), 1 for H=128 (4 waves)
                for ps in range_constexpr(n_pe):
                    pe_row_base = dma_wave_row0 + i32(ps * 8)
                    pe_bperm = (pe_row_base + pe_lane_r) << i32(2)
                    row_id_pe = i32(rocdl.ds_bpermute(T.i32, _raw(pe_bperm), _raw(idx_vec)))
                    sw_pe = (((pe_row_base >> i32(3)) & i32(1)) << i32(2)) | (pe_lane_r >> i32(1))
                    src_pe = row_id_pe * i32(D_QK) + i32(D_V) + (pe_lane_c ^ sw_pe) * i32(8)
                    _raw_dma_16(kv_rsrc, lds_pe_stage_base + i32(ps * 8 * _D_ROPE * 2), src_pe, i32(0), KV_AUX)

        # 1. Single-pass Q DMA (32 rows per wave!) into kv LDS (64 KB for H=64, 128 KB for H=128)
        idx_tmp = fx.make_rmem_tensor(fx.make_layout(1, 1), i32)
        fx.copy(load_32_i32, fx.slice(topk_buf, (None, lane_k32)), idx_tmp)
        idx_0 = Vec(idx_tmp.load())[0]

        q_dma_row0 = wave_id * i32(32)
        q_dma_lds_base = kv_lds_base_i32 + q_dma_row0 * i32(D_V * 2)
        for r_loc_c in range_constexpr(32):
            sw_q = (r_loc_c & 7) << 1
            soff_q = (q_dma_row0 + i32(r_loc_c)) * i32(D_QK)
            src_q = dma_src_base ^ i32(sw_q * 8)
            lds_q = q_dma_lds_base + i32(r_loc_c * D_V * 2)
            _raw_dma_16(q_rsrc, lds_q, src_q, soff_q, 3)

        # Load Q_pe for BOTH head tiles (ht=0 and ht=1) -> 4 v8bf = 16 VGPRs
        z8 = fx.full(8, bf16(0.0), bf16)
        q_pe0_0, q_pe0_1, q_pe1_0, q_pe1_1 = z8, z8, z8, z8
        if const_expr(HAS_ROPE):
            qp0 = fx.make_rmem_tensor(k_layout, bf16)
            qp1 = fx.make_rmem_tensor(k_layout, bf16)
            qp2 = fx.make_rmem_tensor(k_layout, bf16)
            qp3 = fx.make_rmem_tensor(k_layout, bf16)
            q_pe_off0 = (wave_id * i32(32) + lo) * i32(D_QK) + i32(D_V) + grp * i32(8)
            q_pe_off1 = q_pe_off0 + i32(16 * D_QK)
            fx.copy(load_128_bf16_nt, fx.slice(q_buf, (None, q_pe_off0)), qp0)
            fx.copy(load_128_bf16_nt, fx.slice(q_buf, (None, q_pe_off0 + i32(32))), qp1)
            fx.copy(load_128_bf16_nt, fx.slice(q_buf, (None, q_pe_off1)), qp2)
            fx.copy(load_128_bf16_nt, fx.slice(q_buf, (None, q_pe_off1 + i32(32))), qp3)
            q_pe0_0, q_pe0_1 = Vec(qp0.load()), Vec(qp1.load())
            q_pe1_0, q_pe1_1 = Vec(qp2.load()), Vec(qp3.load())

        rocdl.s_waitcnt(_VMCNT_0_ONLY)
        fx.gpu.barrier()

        k_base0 = lo * i32(D_V) + (grp ^ sw_lo) * i32(8)
        kpe_base0 = lo * i32(_D_ROPE) + (grp ^ (lo >> i32(1))) * i32(8)

        # Load BOTH head-tiles of Q into permanent VGPRs (16 + 16 = 32 v8bf = 128 VGPRs)
        q_wave_off0 = wave_id * i32(32 * D_V)
        q_wave_off1 = q_wave_off0 + i32(16 * D_V)
        q_regs0 = []
        q_regs1 = []
        for ks in range_constexpr(16):
            blk = ks // 4
            sub = ks % 4
            off_sub = k_base0 if const_expr(sub == 0) else (k_base0 ^ i32(sub * 32))
            q_regs0.append(Vec(fx.make_view(fx.add_offset(kv_smem_ptr, fx.make_int_tuple(q_wave_off0 + off_sub + i32(blk * 128))), k_layout).load()))
            q_regs1.append(Vec(fx.make_view(fx.add_offset(kv_smem_ptr, fx.make_int_tuple(q_wave_off1 + off_sub + i32(blk * 128))), k_layout).load()))
        rocdl.sched_barrier(0)
        fx.gpu.barrier()

        # Prologue prefetch: Tile 0 KV + K_pe DMA into stage 0 + topk[1]
        num_tiles = topk_k >> i32(5)
        vmask_0 = i32(rocdl.ballot(T.i64, _raw(i32(idx_0) >= i32(0))))
        if vmask_0 != i32(0):
            _issue_kv_dma(idx_0, dma_lds_wave_base, kpe_lds_wave_base)
        fx.copy(load_32_i32, fx.slice(topk_buf, (None, i32(BN) + lane_k32)), idx_tmp)
        idx_1 = Vec(idx_tmp.load())[0]

        lo_d4 = lo >> i32(2)
        lo_m4 = lo & i32(3)
        v_r = grp * i32(4) + lo_d4
        sw_v = (v_r & i32(7)) << i32(1)
        v_c0_bit = lo_m4 >> i32(1)
        v_rem4 = (lo_m4 & i32(1)) * i32(4)
        v_base0 = v_r * i32(D_V) + v_rem4 + (v_c0_bit ^ sw_v) * i32(8)

        NEG_INF = f32(float("-inf"))
        THRESH = f32(_LAZY_THRESH) * _hw_rcp(scale_log2e)
        ZERO_F = f32(0.0)

        def _mask_v4(vec4, vmask_shifted, bit_off):
            elems = []
            for i in range_constexpr(4):
                bit = (vmask_shifted >> i32(bit_off + i)) & i32(1)
                elems.append((bit != i32(0)).select(vec4[i], NEG_INF))
            return Vec.from_elements(elems, f32)

        # State: [stage, vmask_next, idx_next, m0, l0, m1, l1] + o_acc0[32] + o_acc1[32] (64 v4f = 256 AGPRs!)
        z4 = fx.full(4, ZERO_F, f32)
        init_state = [i32(0), vmask_0, idx_1, NEG_INF, ZERO_F, NEG_INF, ZERO_F] + [z4 for _ in range_constexpr(64)]

        for tile_idx, state in range(i32(0), num_tiles, i32(1), init=init_state):
            stage = state[0]
            vmask_cur = i32(rocdl.readfirstlane(T.i32, _raw(state[1])))
            idx_next = state[2]
            m0_cur, l0_cur = state[3], state[4]
            m1_cur, l1_cur = state[5], state[6]
            o_acc0 = [state[7 + dt] for dt in range_constexpr(32)]
            o_acc1 = [state[39 + dt] for dt in range_constexpr(32)]

            stage_s = i32(rocdl.readfirstlane(T.i32, _raw(stage)))
            cur_nonempty = vmask_cur != i32(0)

            # ONLY ONE BARRIER PER BN=32 TILE (syncs ONLY 2 waves for H=64, 4 waves for H=128!)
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
                dma_lds_next = dma_lds_wave_base + next_stage_s * i32(_KV_TILE_ELEMS * 2)
                kpe_lds_next = kpe_lds_wave_base + next_stage_s * i32(_KPE_TILE_ELEMS * 2)
                _issue_kv_dma(idx_next, dma_lds_next, kpe_lds_next)

            kt_next2 = (i32(tile_idx) + i32(2)) * i32(BN)
            fx.copy(load_32_i32, fx.slice(topk_buf, (None, kt_next2 + lane_k32)), idx_tmp)
            idx_next2 = Vec(idx_tmp.load())[0]

            if cur_nonempty:
                stage_elem = stage_s * i32(_KV_TILE_ELEMS)
                k_stage0 = k_base0 + stage_elem
                kpe_stage0 = kpe_base0 + stage_s * i32(_KPE_TILE_ELEMS)

                def _load_k(ks, hi):
                    if const_expr(ks < 16):
                        blk = ks // 4
                        sub = ks % 4
                        off_sub = k_stage0 if const_expr(sub == 0) else (k_stage0 ^ i32(sub * 32))
                        off = off_sub + i32(blk * 128 + hi * 16 * D_V)
                        return fx.make_view(fx.add_offset(kv_smem_ptr, fx.make_int_tuple(off)), k_layout).load()
                    pe_sub = ks - 16
                    off_pe = kpe_stage0 if const_expr(pe_sub == 0) else (kpe_stage0 ^ i32(32))
                    off = off_pe + i32(hi * 16 * _D_ROPE)
                    return fx.make_view(fx.add_offset(kpe_smem_ptr, fx.make_int_tuple(off)), k_layout).load()

                q0_all = q_regs0 + ([q_pe0_0, q_pe0_1] if const_expr(HAS_ROPE) else [])
                q1_all = q_regs1 + ([q_pe1_0, q_pe1_1] if const_expr(HAS_ROPE) else [])
                n_ks = 18 if const_expr(HAS_ROPE) else 16

                # 32H x 1D QK: EVERY K ds_read_b128 feeds TWO MFMAs (2x LESS QK LDS TRAFFIC!)
                s_lo0, s_hi0 = z4, z4
                s_lo1, s_hi1 = z4, z4
                k0 = _load_k(0, 0)
                k1 = _load_k(0, 1)
                rocdl.sched_barrier(0)
                for ks in range_constexpr(n_ks - 1):
                    kn0 = _load_k(ks + 1, 0)
                    s_lo0 = _mfma(k0, q0_all[ks], s_lo0)
                    s_lo1 = _mfma(k0, q1_all[ks], s_lo1)
                    rocdl.sched_dsrd(1)
                    rocdl.sched_mfma(2)
                    kn1 = _load_k(ks + 1, 1)
                    s_hi0 = _mfma(k1, q0_all[ks], s_hi0)
                    s_hi1 = _mfma(k1, q1_all[ks], s_hi1)
                    rocdl.sched_dsrd(1)
                    rocdl.sched_mfma(2)
                    k0, k1 = kn0, kn1
                s_lo0 = _mfma(k0, q0_all[n_ks - 1], s_lo0)
                s_lo1 = _mfma(k0, q1_all[n_ks - 1], s_lo1)
                s_hi0 = _mfma(k1, q0_all[n_ks - 1], s_hi0)
                s_hi1 = _mfma(k1, q1_all[n_ks - 1], s_hi1)
                rocdl.sched_barrier(0)

                # Hoist early V^T tr16 loads behind Softmax!
                v_stage0 = v_base0 + stage_elem

                def _load_v32(dt):
                    blk = dt // 8
                    sub = dt % 8
                    base_e = v_stage0 if const_expr(sub == 0) else (v_stage0 ^ i32(sub * 16))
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
                    s_lo0 = _mask_v4(s_lo0, vmask_sh, 0)
                    s_hi0 = _mask_v4(s_hi0, vmask_sh, 16)
                    s_lo1 = _mask_v4(s_lo1, vmask_sh, 0)
                    s_hi1 = _mask_v4(s_hi1, vmask_sh, 16)

                scale_v4 = fx.full(4, scale_log2e, f32)

                # Softmax for ht=0 (zero barriers!)
                mv0 = _fmax(s_lo0, s_hi0)
                m0_loc = _fmax(_fmax(mv0[0], mv0[1]), _fmax(mv0[2], mv0[3]))
                m0_new, l0_sc = m0_cur, l0_cur
                if rocdl.ballot(T.i64, (m0_loc > (m0_cur + THRESH)).ir_value()) != i64(0):
                    m0_tile = _reduce4_max(m0_loc)
                    if rocdl.ballot(T.i64, (m0_tile > (m0_cur + THRESH)).ir_value()) != i64(0):
                        m0_new = _fmax(m0_cur, m0_tile)
                        if rocdl.ballot(T.i64, (l0_cur > ZERO_F).ir_value()) != i64(0):
                            a0 = _hw_exp2((m0_cur - m0_new) * scale_log2e)
                            l0_sc = l0_cur * a0
                            a0_v4 = fx.full(4, a0, f32)
                            for dt in range_constexpr(32):
                                o_acc0[dt] = o_acc0[dt] * a0_v4
                m0_neg = fx.full(4, ZERO_F - m0_new * scale_log2e, f32)
                d_lo0 = fmath.fma(s_lo0, scale_v4, m0_neg)
                d_hi0 = fmath.fma(s_hi0, scale_v4, m0_neg)
                e_lo0 = Vec.from_elements([_hw_exp2(d_lo0[i]) for i in range_constexpr(4)], f32)
                e_hi0 = Vec.from_elements([_hw_exp2(d_hi0[i]) for i in range_constexpr(4)], f32)
                lv0 = e_lo0 + e_hi0
                l0_cur = l0_sc + ((lv0[0] + lv0[1]) + (lv0[2] + lv0[3]))
                m0_cur = m0_new
                p_bf0 = e_lo0.to(bf16).shuffle(e_hi0.to(bf16), [0, 1, 2, 3, 4, 5, 6, 7])

                # Softmax for ht=1 (zero barriers!)
                mv1 = _fmax(s_lo1, s_hi1)
                m1_loc = _fmax(_fmax(mv1[0], mv1[1]), _fmax(mv1[2], mv1[3]))
                m1_new, l1_sc = m1_cur, l1_cur
                if rocdl.ballot(T.i64, (m1_loc > (m1_cur + THRESH)).ir_value()) != i64(0):
                    m1_tile = _reduce4_max(m1_loc)
                    if rocdl.ballot(T.i64, (m1_tile > (m1_cur + THRESH)).ir_value()) != i64(0):
                        m1_new = _fmax(m1_cur, m1_tile)
                        if rocdl.ballot(T.i64, (l1_cur > ZERO_F).ir_value()) != i64(0):
                            a1 = _hw_exp2((m1_cur - m1_new) * scale_log2e)
                            l1_sc = l1_cur * a1
                            a1_v4 = fx.full(4, a1, f32)
                            for dt in range_constexpr(32):
                                o_acc1[dt] = o_acc1[dt] * a1_v4
                m1_neg = fx.full(4, ZERO_F - m1_new * scale_log2e, f32)
                d_lo1 = fmath.fma(s_lo1, scale_v4, m1_neg)
                d_hi1 = fmath.fma(s_hi1, scale_v4, m1_neg)
                e_lo1 = Vec.from_elements([_hw_exp2(d_lo1[i]) for i in range_constexpr(4)], f32)
                e_hi1 = Vec.from_elements([_hw_exp2(d_hi1[i]) for i in range_constexpr(4)], f32)
                lv1 = e_lo1 + e_hi1
                l1_cur = l1_sc + ((lv1[0] + lv1[1]) + (lv1[2] + lv1[3]))
                m1_cur = m1_new
                p_bf1 = e_lo1.to(bf16).shuffle(e_hi1.to(bf16), [0, 1, 2, 3, 4, 5, 6, 7])

                # 32H x 1D PV GEMM: 32 V^T loads (64 tr16s) feed 64 MFMAs -> 2x REUSE, ZERO EXTRA BARRIERS!
                for dt in range_constexpr(32 - _PV_DEPTH):
                    vn = _load_v32(dt + _PV_DEPTH)
                    o_acc0[dt] = _mfma(v_pipe[0], p_bf0, o_acc0[dt])
                    o_acc1[dt] = _mfma(v_pipe[0], p_bf1, o_acc1[dt])
                    rocdl.sched_dsrd(2)
                    rocdl.sched_mfma(2)
                    v_pipe = v_pipe[1:] + [vn]
                for p in range_constexpr(_PV_DEPTH):
                    dt = 32 - _PV_DEPTH + p
                    o_acc0[dt] = _mfma(v_pipe[p], p_bf0, o_acc0[dt])
                    o_acc1[dt] = _mfma(v_pipe[p], p_bf1, o_acc1[dt])
                rocdl.sched_barrier(0)

            results = yield [next_stage, vmask_next, idx_next2, m0_cur, l0_cur, m1_cur, l1_cur] + o_acc0 + o_acc1

        m0_f = results[3] * scale_log2e
        l0_f = _reduce4_sum(results[4])
        m1_f = results[5] * scale_log2e
        l1_f = _reduce4_sum(results[6])
        acc0_f = [results[7 + dt] for dt in range_constexpr(32)]
        acc1_f = [results[39 + dt] for dt in range_constexpr(32)]

        head0 = wave_id * i32(32) + lo
        head1 = head0 + i32(16)

        def _epilogue_norm(m_in, l_in, head_idx):
            if const_expr(HAS_SINK):
                sink_buf = fx.logical_divide(rocdl.make_buffer_tensor(Sink), fx.make_layout(1, 1))
                st = fx.make_rmem_tensor(fx.make_layout(1, 1), f32)
                fx.copy(load_32_f32, fx.slice(sink_buf, (None, hg * i32(HEADS_PER_WG) + head_idx)), st)
                sk = Vec(st.load())[0] * f32(_LOG2E)
                mf = _fmax(m_in, sk)
                af = _hw_exp2(m_in - mf)
                lt = l_in * af + _hw_exp2(sk - mf)
                return f32(af * _hw_rcp(lt)), mf * f32(_LN2) + fmath.log(lt)
            has_a = l_in > ZERO_F
            return f32(has_a.select(_hw_rcp(l_in), ZERO_F)), has_a.select(m_in * f32(_LN2) + fmath.log(l_in), NEG_INF)

        inv_l0, lse0 = _epilogue_norm(m0_f, l0_f, head0)
        inv_l1, lse1 = _epilogue_norm(m1_f, l1_f, head1)

        fx.gpu.barrier()

        grp_hi = grp >> i32(1)
        grp_lo4 = (grp & i32(1)) * i32(4)
        sw_o_wr = sw_lo | ((lo >> i32(3)) & i32(1))
        o_c8 = [((i32(dt * 2) + grp_hi) ^ sw_o_wr) * i32(8) for dt in range_constexpr(8)]
        inv0_v4 = fx.full(4, inv_l0, f32)
        inv1_v4 = fx.full(4, inv_l1, f32)
        o_row0 = head0 * i32(D_V) + grp_lo4
        o_row1 = head1 * i32(D_V) + grp_lo4
        for blk in range_constexpr(4):
            for sub in range_constexpr(8):
                dt = blk * 8 + sub
                off_c = o_c8[sub] + i32(blk * 128)
                fx.make_view(fx.add_offset(kv_smem_ptr, fx.make_int_tuple(o_row0 + off_c)), tr_layout).store(
                    (acc0_f[dt] * inv0_v4).to(bf16)
                )
                fx.make_view(fx.add_offset(kv_smem_ptr, fx.make_int_tuple(o_row1 + off_c)), tr_layout).store(
                    (acc1_f[dt] * inv1_v4).to(bf16)
                )
            rocdl.sched_barrier(0)

        rocdl.sched_barrier(0)
        fx.gpu.barrier()

        o_st_reg = fx.make_rmem_tensor(k_layout, bf16)
        o_st_row0 = wave_id * i32(32)
        for r_idx in range_constexpr(32):
            r_loc = i32(r_idx)
            sw_o = ((r_loc & i32(7)) << i32(1)) | ((r_loc >> i32(3)) & i32(1))
            h_row = o_st_row0 + r_loc
            lds_o_off = h_row * i32(D_V) + (lid ^ sw_o) * i32(8)
            o_st_reg.store(Vec(fx.make_view(fx.add_offset(kv_smem_ptr, fx.make_int_tuple(lds_o_off)), k_layout).load()))
            fx.copy(store_128_bf16, o_st_reg, fx.slice(o_buf, (None, h_row * i32(D_V) + lid * i32(8))))

        if grp == i32(0):
            lr0 = fx.make_rmem_tensor(fx.make_layout(1, 1), f32)
            lr1 = fx.make_rmem_tensor(fx.make_layout(1, 1), f32)
            lr0.store(Vec.from_elements([lse0], f32))
            lr1.store(Vec.from_elements([lse1], f32))
            fx.copy(store_32_f32, lr0, fx.slice(lse_buf, (None, head0)))
            fx.copy(store_32_f32, lr1, fx.slice(lse_buf, (None, head1)))

    @flyc.jit
    def launch_fwd_32h(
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
        sparse_mla_fwd_32h_kernel(
            Q, KV, TopK, Sink, O, LSE, num_tokens, num_kv, topk_k, scale_log2e,
            value_attrs={"rocdl.waves_per_eu": 1, "rocdl.flat_work_group_size": f"{BLOCK_THREADS},{BLOCK_THREADS}"},
        ).launch(grid=(num_tokens * NUM_HG, 1, 1), block=(BLOCK_THREADS, 1, 1), stream=stream)

    return launch_fwd_32h
