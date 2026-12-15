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

"""Sparse-MLA forward for gfx950 with a scored RoPE tail (DeepSeek-V3.2 / GLM-5.3 form), 64 heads.

The score uses all d_qk = 576 columns of q and kv (512 latent + 64 RoPE); the value is the 512 latent columns.
One workgroup per token, four waves, each with 16 heads over the whole row. The index rows are read slot by
slot: a -1 slot becomes an out-of-range buffer offset, which the hardware loads as zero.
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
_NUM_WAVES = 4
_BLOCK_THREADS = _NUM_WAVES * 64  # 256
_KV_TILE_ELEMS = _BLOCK_N * _D_LATENT  # 16384 bf16 = 32 KB
_KV_LDS_ELEMS = 2 * _KV_TILE_ELEMS  # 32768 bf16 = 64 KB (2 ping-pong stages + 1-pass Q/O)
_KPE_TILE_ELEMS = _BLOCK_N * _D_ROPE  # 2048 bf16 = 4 KB
_KPE_LDS_ELEMS = 2 * _KPE_TILE_ELEMS  # 4096 bf16 = 8 KB -> 72 KB total (2 WGs/CU = 144 KB <= 160 KB)
_LAZY_THRESH = 32.0
_XCD_COUNT = 8
_PV_DEPTH = 2
_PV_EARLY = 2
_VMCNT_0_ONLY = 0x3F70  # s_waitcnt vmcnt(0) without waiting on lgkmcnt/expcnt


def is_rope_fwd_supported() -> bool:
    """True when the installed FlyDSL has the APIs this kernel uses (0.3.4.1 and 0.5.4 do)."""
    return (
        T is not None
        and hasattr(rocdl, "cdna4")
        and hasattr(rocdl, "MFMA")
        and hasattr(rocdl, "BufferCopy128b")
    )


def _daz_denormal_attr():
    """Denormals-are-zero for f32, in the attribute form that FlyDSL lowers to the kernel descriptor."""
    return ir.Attribute.parse(
        "#llvm.denormal_fpenv<default_output_mode = ieee, default_input_mode = ieee, "
        "float_output_mode = preservesign, float_input_mode = preservesign>"
    )


def _raw(v):
    return v.ir_value() if hasattr(v, "ir_value") else v


@fx.struct
class _SharedMem72K:
    kv: fx.Array[fx.BFloat16, _KV_LDS_ELEMS, 16]  # 64 KB
    kpe: fx.Array[
        fx.BFloat16, _KPE_LDS_ELEMS, 16
    ]  # 8 KB -> 72 KB total (also acts as 2nd addrspace(3) guard)


def _build_launcher(has_sink: bool, d_qk: int, xcd_chunk: int):
    HAS_SINK = bool(has_sink)
    D_QK = int(d_qk)
    D_V = _D_LATENT
    HAS_ROPE = D_QK > D_V
    BN = _BLOCK_N
    STRIDE_Q_T = 64 * D_QK
    STRIDE_O_T = 64 * D_V
    Q_TOK_BYTES = STRIDE_Q_T * 2
    O_TOK_BYTES = STRIDE_O_T * 2
    LSE_TOK_BYTES = 64 * 4
    XCD_GROUP = _XCD_COUNT * int(xcd_chunk)
    GRP_SHIFT = int(math.log2(XCD_GROUP))
    CHUNK_SHIFT = int(math.log2(int(xcd_chunk)))

    @flyc.kernel(known_block_size=[_BLOCK_THREADS, 1, 1])
    def sparse_mla_fwd_kernel(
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
        bid = i32(fx.gpu.block_idx.x)

        # Bitwise snake XCD-aware chunk swizzle (exact bijection for all num_tokens, incl. non-multiples of 64)
        full_tokens = (num_tokens >> i32(GRP_SHIFT)) << i32(GRP_SHIFT)
        in_full = bid < full_tokens
        grp_b = bid >> i32(GRP_SHIFT)
        rem_b = bid & i32(XCD_GROUP - 1)
        xcd_raw = rem_b & i32(_XCD_COUNT - 1)
        xcd = ((grp_b & i32(1)) != i32(0)).select(i32(_XCD_COUNT - 1) - xcd_raw, xcd_raw)
        loc = rem_b >> i32(3)
        tok = in_full.select((grp_b << i32(GRP_SHIFT)) + (xcd << i32(CHUNK_SHIFT)) + loc, bid)

        wave_id = i32(rocdl.readfirstlane(T.i32, _raw(tid >> i32(6))))  # 0..3 (SGPR)
        lid = tid & i32(63)  # 0..63
        lo = lid & i32(15)  # 0..15 (head within wave, or kv row within 16)
        grp = lid >> i32(4)  # 0..3

        # 72 KB LDS (64 KB kv latent + 8 KB kpe RoPE)
        lds = fx.SharedAllocator().allocate(_SharedMem72K).peek()
        kv_smem_ptr = lds.kv.ptr
        kpe_smem_ptr = lds.kpe.ptr
        kv_lds_base_i32 = i32(rocdl.readfirstlane(T.i32, _raw(i32(fx.ptrtoint(kv_smem_ptr)))))
        kpe_lds_base_i32 = i32(rocdl.readfirstlane(T.i32, _raw(i32(fx.ptrtoint(kpe_smem_ptr)))))

        # 64-bit rebased per-token buffer descriptors (safe past 4 GiB tensors, e.g. 9.7 GB Q at T=131072)
        tok64 = i64(tok)
        q_ptr = fx.add_offset(fx.get_iter(Q), tok64 * i64(STRIDE_Q_T))
        q_view = fx.make_view(q_ptr, fx.make_layout(STRIDE_Q_T, 1))
        q_buf = fx.logical_divide(
            rocdl.make_buffer_tensor(q_view, num_records_bytes=Q_TOK_BYTES),
            fx.make_layout(1, 1),
        )

        o_ptr = fx.add_offset(fx.get_iter(O), tok64 * i64(STRIDE_O_T))
        o_view = fx.make_view(o_ptr, fx.make_layout(STRIDE_O_T, 1))
        o_buf = fx.logical_divide(
            rocdl.make_buffer_tensor(o_view, num_records_bytes=O_TOK_BYTES),
            fx.make_layout(1, 1),
        )

        topk_k64 = i64(topk_k)
        topk_ptr = fx.add_offset(fx.get_iter(TopK), tok64 * topk_k64)
        topk_view = fx.make_view(topk_ptr, fx.make_layout(topk_k64, 1))
        topk_bytes = topk_k64 * i64(4)
        topk_buf = fx.logical_divide(
            rocdl.make_buffer_tensor(topk_view, num_records_bytes=topk_bytes.ir_value()),
            fx.make_layout(1, 1),
        )

        lse_ptr = fx.add_offset(fx.get_iter(LSE), tok64 * i64(64))
        lse_view = fx.make_view(lse_ptr, fx.make_layout(64, 1))
        lse_buf = fx.logical_divide(
            rocdl.make_buffer_tensor(lse_view, num_records_bytes=LSE_TOK_BYTES),
            fx.make_layout(1, 1),
        )

        kv_total_elems = i64(num_kv) * i64(D_QK)
        kv_total_bytes = kv_total_elems * i64(2)

        q_rsrc = buffer_ops.create_buffer_resource(
            Q,
            max_size=False,
            num_records_bytes=i64(Q_TOK_BYTES),
            base_byte_offset=tok64 * i64(Q_TOK_BYTES),
        )
        kv_rsrc = buffer_ops.create_buffer_resource(KV, max_size=False, num_records_bytes=kv_total_bytes)

        # Copy & MMA atoms (non-temporal streaming Q_pe/O/LSE to preserve KV in L2/MALL)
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

        def _f32_to_i32(x):
            return llvm.bitcast(T.i32, _raw(f32(x)))

        def _i32_to_f32(x):
            return f32(llvm.bitcast(T.f32, x))

        def _reduce4_max(x):
            xi = _f32_to_i32(x)
            s16 = rocdl.permlane16_swap(pair_i32_ty, xi, xi, False, True)
            a1 = _i32_to_f32(llvm.extractvalue(T.i32, s16, [0]))
            b1 = _i32_to_f32(llvm.extractvalue(T.i32, s16, [1]))
            m1 = _fmax(a1, b1)
            m1i = _f32_to_i32(m1)
            s32 = rocdl.permlane32_swap(pair_i32_ty, m1i, m1i, False, True)
            a2 = _i32_to_f32(llvm.extractvalue(T.i32, s32, [0]))
            b2 = _i32_to_f32(llvm.extractvalue(T.i32, s32, [1]))
            return _fmax(a2, b2)

        def _reduce4_sum(x):
            xi = _f32_to_i32(x)
            s16 = rocdl.permlane16_swap(pair_i32_ty, xi, xi, False, True)
            a1 = _i32_to_f32(llvm.extractvalue(T.i32, s16, [0]))
            b1 = _i32_to_f32(llvm.extractvalue(T.i32, s16, [1]))
            m1 = a1 + b1
            m1i = _f32_to_i32(m1)
            s32 = rocdl.permlane32_swap(pair_i32_ty, m1i, m1i, False, True)
            a2 = _i32_to_f32(llvm.extractvalue(T.i32, s32, [0]))
            b2 = _i32_to_f32(llvm.extractvalue(T.i32, s32, [1]))
            return a2 + b2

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
            # Note: rocdl.raw_ptr_buffer_load_lds requires a Python int for aux (IR values are ignored).
            rocdl.raw_ptr_buffer_load_lds(
                rsrc, lds_p, i32(16), voff_elems << i32(1), soff_elems << i32(1), i32(0), int(aux_val)
            )

        # sw16(r) = (r & 7) << 1 (latent KV) and sw_pe(r) = (r >> 1) & 7 (RoPE K_pe, 0-BC on CDNA4 64-bank LDS)
        sw_lo = (lo & i32(7)) << i32(1)
        dma_wave_row0 = wave_id * i32(8)
        dma_lds_wave_base = kv_lds_base_i32 + dma_wave_row0 * i32(D_V * 2)
        kpe_lds_wave_base = kpe_lds_base_i32 + dma_wave_row0 * i32(_D_ROPE * 2)
        lane_k32 = lid & i32(31)
        grp_sh2 = grp * i32(4)
        dma_src_base = lid * i32(8)

        pe_lane_r = lid >> i32(3)
        pe_lane_c = lid & i32(7)
        pe_bperm_addr = (dma_wave_row0 + pe_lane_r) << i32(2)
        sw_pe_dma = ((wave_id & i32(1)) << i32(2)) | (pe_lane_r >> i32(1))
        pe_sw_col = i32(D_V) + (pe_lane_c ^ sw_pe_dma) * i32(8)

        def _issue_kv_dma(idx_vec, lds_stage_base, lds_pe_stage_base):
            # Issue ds_bpermute early so its ~20-cycle LDS latency is fully hidden behind the 8 latent KV DMAs.
            row_id_pe = i32(0)
            if const_expr(HAS_ROPE):
                row_id_pe = i32(rocdl.ds_bpermute(T.i32, _raw(pe_bperm_addr), _raw(idx_vec)))
            soffs = []
            for r_loc in range_constexpr(8):
                lane_sel = dma_wave_row0 + i32(r_loc)
                row_id = i32(rocdl.readlane(T.i32, _raw(idx_vec), _raw(lane_sel)))
                # Negative row_id (-1) yields unsigned soffset >= 0xFFFFFB80 > kv_total_bytes -> HW OOB zero-fill
                soffs.append(row_id * i32(D_QK))
            for r_loc in range_constexpr(8):
                src_elem = dma_src_base ^ i32(r_loc * 16)
                lds_addr = lds_stage_base + i32(r_loc * D_V * 2)
                # aux=1 (sc0): bypass 32 KB L1 (zero intra-CU reuse across tiles), keep cached in L2 + MALL
                _raw_dma_16(kv_rsrc, lds_addr, src_elem, soffs[r_loc], 1)
            if const_expr(HAS_ROPE):
                # 1 coalesced 128-bit DMA per wave loads 8 rows x 64 cols = 1 KB of K_pe into LDS
                src_pe = row_id_pe * i32(D_QK) + pe_sw_col
                _raw_dma_16(kv_rsrc, lds_pe_stage_base, src_pe, i32(0), 0)

        # 1. Q with one coalesced non-temporal load (aux=3), Q_pe with a direct non-temporal load, topk of tile 0
        idx_tmp = fx.make_rmem_tensor(fx.make_layout(1, 1), i32)
        fx.copy(load_32_i32, fx.slice(topk_buf, (None, lane_k32)), idx_tmp)
        idx_0 = Vec(idx_tmp.load())[0]

        q_dma_row0 = wave_id * i32(16)
        q_dma_lds_base = kv_lds_base_i32 + q_dma_row0 * i32(D_V * 2)
        for r_loc_c in range_constexpr(16):
            sw_q = (r_loc_c & 7) << 1
            soff_q = (q_dma_row0 + i32(r_loc_c)) * i32(D_QK)
            src_q = dma_src_base ^ i32(sw_q * 8)
            lds_q = q_dma_lds_base + i32(r_loc_c * D_V * 2)
            _raw_dma_16(q_rsrc, lds_q, src_q, soff_q, 3)

        z8 = fx.full(8, bf16(0.0), bf16)
        q_pe0 = z8
        q_pe1 = z8
        if const_expr(HAS_ROPE):
            q_pe_off = (wave_id * i32(16) + lo) * i32(D_QK) + i32(D_V) + grp * i32(8)
            qp_t0 = fx.make_rmem_tensor(k_layout, bf16)
            qp_t1 = fx.make_rmem_tensor(k_layout, bf16)
            fx.copy(load_128_bf16_nt, fx.slice(q_buf, (None, q_pe_off)), qp_t0)
            fx.copy(load_128_bf16_nt, fx.slice(q_buf, (None, q_pe_off + i32(32))), qp_t1)
            q_pe0 = Vec(qp_t0.load())
            q_pe1 = Vec(qp_t1.load())

        rocdl.s_waitcnt(_VMCNT_0_ONLY)
        fx.gpu.barrier()

        # Single-VGPR XOR-folded bases for latent Q/K and RoPE K_pe
        k_base0 = lo * i32(D_V) + (grp ^ sw_lo) * i32(8)
        kpe_base0 = lo * i32(_D_ROPE) + (grp ^ (lo >> i32(1))) * i32(8)

        # Load Q[wave_id*16 + lo, 0..511] from kv LDS (16 x v8bf16 = 64 VGPRs, 0-BC)
        q_wave_off = wave_id * i32(16 * D_V)
        q_regs = []
        for ks in range_constexpr(16):
            blk = ks // 4
            sub = ks % 4
            k_sub = k_base0 if const_expr(sub == 0) else (k_base0 ^ i32(sub * 32))
            p_q = fx.add_offset(kv_smem_ptr, fx.make_int_tuple(q_wave_off + k_sub + i32(blk * 128)))
            q_regs.append(Vec(fx.make_view(p_q, k_layout).load()))
        rocdl.sched_barrier(0)
        fx.gpu.barrier()

        # Prologue prefetch: Tile 0 KV + K_pe DMA into stage 0 + prefetch topk[1]
        num_tiles = topk_k >> i32(5)
        vmask_0 = i32(rocdl.ballot(T.i64, _raw(i32(idx_0) >= i32(0))))
        if vmask_0 != i32(0):
            _issue_kv_dma(idx_0, dma_lds_wave_base, kpe_lds_wave_base)
        fx.copy(load_32_i32, fx.slice(topk_buf, (None, i32(BN) + lane_k32)), idx_tmp)
        idx_1 = Vec(idx_tmp.load())[0]

        # Single-VGPR XOR-folded V^T base
        lo_d4 = lo >> i32(2)
        lo_m4 = lo & i32(3)
        v_r = grp * i32(4) + lo_d4
        sw_v = (v_r & i32(7)) << i32(1)
        v_c0_bit = lo_m4 >> i32(1)
        v_rem4 = (lo_m4 & i32(1)) * i32(4)
        v_base0 = v_r * i32(D_V) + v_rem4 + (v_c0_bit ^ sw_v) * i32(8)

        NEG_INF = f32(float("-inf"))
        THRESH_V = f32(_LAZY_THRESH) * _hw_rcp(scale_log2e)
        THRESH = f32(llvm.bitcast(T.f32, rocdl.readfirstlane(T.i32, llvm.bitcast(T.i32, _raw(THRESH_V)))))

        def _mask_v4(vec4, vmask_shifted, bit_off):
            elems = []
            for i in range_constexpr(4):
                bit = (vmask_shifted >> i32(bit_off + i)) & i32(1)
                elems.append((bit != i32(0)).select(vec4[i], NEG_INF))
            return Vec.from_elements(elems, f32)

        # 2. Software-Pipelined Main Loop over KV tiles of BN = 32 (1 barrier/tile, 0 s_red)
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

            # 2a. Wait for tile_idx's in-flight KV + K_pe DMA in stage_s + single barrier
            if cur_nonempty:
                rocdl.s_waitcnt(_VMCNT_0_ONLY)
                rocdl.sched_barrier(0)
                rocdl.s_barrier()
                rocdl.sched_barrier(0)

            # 2b. Launch tile (tile_idx + 1)'s KV + K_pe DMA into next_stage + prefetch topk[tile_idx + 2]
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
            fx.copy(load_32_i32, fx.slice(topk_buf, (None, lane_k32)), idx_tmp, soffset=kt_next2)
            idx_next2 = Vec(idx_tmp.load())[0]

            # 2c. Execute tile_idx (QK 36 MFMAs -> Softmax -> grouped-2 PV 32 MFMAs)
            if cur_nonempty:
                stage_elem = stage_s * i32(_KV_TILE_ELEMS)
                k_stage0 = k_base0 + stage_elem
                kpe_stage0 = kpe_base0 + stage_s * i32(_KPE_TILE_ELEMS)

                def _load_k(ks, hi):
                    if const_expr(ks < 16):
                        blk = ks // 4
                        sub = ks % 4
                        off_sub = k_stage0 if const_expr(sub == 0) else (k_stage0 ^ i32(sub * 32))  # noqa: B023
                        off = off_sub + i32(blk * 128 + hi * 16 * D_V)
                        return fx.make_view(
                            fx.add_offset(kv_smem_ptr, fx.make_int_tuple(off)), k_layout
                        ).load()
                    pe_sub = ks - 16
                    off_pe = kpe_stage0 if const_expr(pe_sub == 0) else (kpe_stage0 ^ i32(32))  # noqa: B023
                    off = off_pe + i32(hi * 16 * _D_ROPE)
                    return fx.make_view(fx.add_offset(kpe_smem_ptr, fx.make_int_tuple(off)), k_layout).load()

                q_all = q_regs + ([q_pe0, q_pe1] if const_expr(HAS_ROPE) else [])
                n_ks = 18 if const_expr(HAS_ROPE) else 16

                s_lo = fx.full(4, f32(0.0), f32)
                s_hi = fx.full(4, f32(0.0), f32)
                k0 = _load_k(0, 0)
                k1 = _load_k(0, 1)
                k2 = _load_k(1, 0)
                k3 = _load_k(1, 1)
                rocdl.sched_barrier(0)
                for ks in range_constexpr(n_ks - 2):
                    kn0 = _load_k(ks + 2, 0)
                    s_lo = _mfma(k0, q_all[ks], s_lo)
                    rocdl.sched_dsrd(1)
                    rocdl.sched_mfma(1)
                    kn1 = _load_k(ks + 2, 1)
                    s_hi = _mfma(k1, q_all[ks], s_hi)
                    rocdl.sched_dsrd(1)
                    rocdl.sched_mfma(1)
                    k0, k1, k2, k3 = k2, k3, kn0, kn1
                s_lo = _mfma(k0, q_all[n_ks - 2], s_lo)
                s_hi = _mfma(k1, q_all[n_ks - 2], s_hi)
                s_lo = _mfma(k2, q_all[n_ks - 1], s_lo)
                s_hi = _mfma(k3, q_all[n_ks - 1], s_hi)
                rocdl.sched_barrier(0)

                # Hoist early V^T ds_read_b64_tr_b16 loads to hide behind Softmax
                v_stage0 = v_base0 + stage_elem

                def _load_v32(dt):
                    blk = dt // 8
                    sub = dt % 8
                    base_e = v_stage0 if const_expr(sub == 0) else (v_stage0 ^ i32(sub * 16))  # noqa: B023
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

                # Wave-uniform lazy rescale (skip Tile-0 multiply on zeros). The cross-grp max
                # reduction is only needed when some lane's own max exceeds the threshold: if no
                # lane does, the reduced max cannot either, so the common no-rescale path skips
                # the two permlane swaps on the QK -> softmax critical path (bit-exact: m_new
                # stays m_cur and the original reduction/test runs whenever any lane is over).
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

                scale_v4 = fx.full(4, scale_log2e, f32)
                m_neg_v4 = fx.full(4, f32(0.0) - m_new * scale_log2e, f32)
                d_lo = fmath.fma(s_lo, scale_v4, m_neg_v4)
                d_hi = fmath.fma(s_hi, scale_v4, m_neg_v4)
                e_lo = Vec.from_elements([_hw_exp2(d_lo[i]) for i in range_constexpr(4)], f32)
                e_hi = Vec.from_elements([_hw_exp2(d_hi[i]) for i in range_constexpr(4)], f32)

                l_v4 = e_lo + e_hi
                l_loc = (l_v4[0] + l_v4[1]) + (l_v4[2] + l_v4[3])
                l_cur = l_scaled + l_loc  # cross-grp sum deferred to epilogue
                m_cur = m_new

                p_bf = e_lo.to(bf16).shuffle(e_hi.to(bf16), [0, 1, 2, 3, 4, 5, 6, 7])

                # Single-pass grouped-2 pipelined PV GEMM: 32 MFMAs (16x16x32), depth 2, 0-BC
                for p in range_constexpr(_PV_EARLY, _PV_DEPTH):
                    v_pipe.append(_load_v32(p))
                # No sched_barrier here: let LLVM interleave the softmax tail (exp2/sum/bf16 pack) with
                # the first PV ds_read_b64_tr_b16 loads and MFMAs. Balanced glm53 A/B (20 sessions,
                # 5x interleaved, v0-vs-v0 control) = 0.9964 at 8k and 0.9931 at 32k; ISA unchanged
                # 256 VGPR / 0 spills / 73728 B LDS, QK and PV sched_dsrd/sched_mfma hints kept.
                for dt2 in range_constexpr((32 - _PV_DEPTH) // 2):
                    dt = dt2 * 2
                    vn0 = _load_v32(dt + _PV_DEPTH)
                    vn1 = _load_v32(dt + 1 + _PV_DEPTH)
                    o_acc[dt] = _mfma(v_pipe[0], p_bf, o_acc[dt])
                    o_acc[dt + 1] = _mfma(v_pipe[1], p_bf, o_acc[dt + 1])
                    rocdl.sched_dsrd(4)
                    rocdl.sched_mfma(2)
                    v_pipe = v_pipe[2:] + [vn0, vn1]
                for p in range_constexpr(_PV_DEPTH):
                    dt = 32 - _PV_DEPTH + p
                    o_acc[dt] = _mfma(v_pipe[p], p_bf, o_acc[dt])
                rocdl.sched_barrier(0)

            results = yield [next_stage, vmask_next, idx_next2, m_cur, l_cur] + o_acc

        m_final = results[3] * scale_log2e
        l_final = _reduce4_sum(results[4])
        acc_final = [results[5 + dt] for dt in range_constexpr(32)]

        # 3. Epilogue: reciprocal, then O through the 64 KB kv LDS with coalesced non-temporal 128-bit stores
        head_ep = wave_id * i32(16) + lo
        if const_expr(HAS_SINK):
            sink_buf = fx.logical_divide(rocdl.make_buffer_tensor(Sink), fx.make_layout(1, 1))
            sink_tmp = fx.make_rmem_tensor(fx.make_layout(1, 1), f32)
            fx.copy(load_32_f32, fx.slice(sink_buf, (None, head_ep)), sink_tmp)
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
        # Group by 128-bf16 block so LLVM does not merge +0/+256B into bank-conflicting ds_write2_b64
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
        for r_loc_c in range_constexpr(16):
            sw_o = ((r_loc_c & 7) << 1) | ((r_loc_c >> 3) & 1)
            h_row = o_st_row0 + i32(r_loc_c)
            lds_o_off = h_row * i32(D_V) + (dma_src_base ^ i32(sw_o * 8))
            o_vec8 = Vec(
                fx.make_view(fx.add_offset(kv_smem_ptr, fx.make_int_tuple(lds_o_off)), k_layout).load()
            )
            o_st_reg.store(o_vec8)
            fx.copy(store_128_bf16, o_st_reg, fx.slice(o_buf, (None, h_row * i32(D_V) + dma_src_base)))

        if grp == i32(0):
            lse_reg = fx.make_rmem_tensor(fx.make_layout(1, 1), f32)
            lse_reg.store(Vec.from_elements([lse_val], f32))
            fx.copy(store_32_f32, lse_reg, fx.slice(lse_buf, (None, head_ep)))

    @flyc.jit
    def launch_sparse_mla_fwd(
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
        sparse_mla_fwd_kernel(
            Q,
            KV,
            TopK,
            Sink,
            O,
            LSE,
            num_tokens,
            num_kv,
            topk_k,
            scale_log2e,
            value_attrs={
                "rocdl.waves_per_eu": 2,
                "rocdl.flat_work_group_size": f"{_BLOCK_THREADS},{_BLOCK_THREADS}",
                "llvm.denormal_fpenv": _daz_denormal_attr(),
            },
        ).launch(
            grid=(num_tokens, 1, 1),
            block=(_BLOCK_THREADS, 1, 1),
            stream=stream,
        )

    return launch_sparse_mla_fwd


_COMPILED_CACHE = {}
_DUMMY_SINK_CACHE = {}


def sparse_mla_rope_fwd_flydsl(q, kv, topk_indices, attn_sink=None, kv_lora_rank=512, scale=None):
    """Returns (o, lse): o (T, H, kv_lora_rank) in q.dtype, lse (T, H) fp32."""
    assert q.is_contiguous() and topk_indices.is_contiguous()
    total_tokens, num_heads, d_qk = q.shape
    assert num_heads == 64 and kv_lora_rank == 512
    assert q.dtype == torch.bfloat16 and kv.dtype == torch.bfloat16
    if kv.dim() == 2:
        kv = kv.unsqueeze(1)
    assert kv.is_contiguous() and kv.shape[-1] == d_qk
    num_kv = kv.shape[0]
    topk_k = topk_indices.shape[1]
    assert topk_k % _BLOCK_N == 0

    if scale is None:
        scale = 1.0 / math.sqrt(d_qk)
    scale_log2e = float(scale * _LOG2E)

    has_sink = attn_sink is not None
    if has_sink:
        assert attn_sink.is_contiguous() and attn_sink.dtype == torch.float32
        sink_t = attn_sink
    else:
        sink_t = _DUMMY_SINK_CACHE.get(q.device)
        if sink_t is None:
            sink_t = torch.empty(1, dtype=torch.float32, device=q.device)
            _DUMMY_SINK_CACHE[q.device] = sink_t

    o = torch.empty(total_tokens, num_heads, kv_lora_rank, dtype=q.dtype, device=q.device)
    lse = torch.empty(total_tokens, num_heads, dtype=torch.float32, device=q.device)
    if total_tokens == 0:
        return o, lse

    xcd_chunk = 32 if total_tokens <= 8192 else 128
    args = (
        q.view(total_tokens, -1),
        kv.view(num_kv, -1),
        topk_indices,
        sink_t,
        o.view(total_tokens, -1),
        lse,
        int(total_tokens),
        int(num_kv),
        int(topk_k),
        scale_log2e,
        fx.Stream(torch.cuda.current_stream()),
    )

    key = (has_sink, d_qk, xcd_chunk, q.device.index)
    compiled = _COMPILED_CACHE.get(key)
    if compiled is None:
        launcher = _build_launcher(has_sink, d_qk, xcd_chunk)
        compiled = flyc.compile(launcher, *args)
        _COMPILED_CACHE[key] = compiled
    else:
        compiled(*args)

    return o, lse
