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

"""CDNA4 (gfx950) native FP8 sparse-MLA forward kernels.

Key hardware mechanisms:
  - 64-bank LDS 0-conflict swizzle ``swz4(r) = (r & 7) | ((((r >> 3) ^ (r >> 5)) & 1) << 3)``
    matching CDNA4's 256 B/cycle LDS bank width across DMA, QK ``ds_read_b128``, and PV
    ``ds_read_b64_tr_b8``.
  - Direct AGPR accumulation via ``v_mfma_f32_16x16x128_f8f6f4`` (``=a,v,v,0``), keeping
    ``O_acc`` resident in AGPRs with a 1-VGPR in-place uniform skip-rescale for online softmax.
  - Single-roundtrip overlapped prologue: ``Q_fp8`` DMA targets stage 1 while tile-0 ``KV`` DMA
    targets stage 0, synchronized once with ``vmcnt(0)`` before ``s_barrier``.
  - Coalesced 16-byte global stores via a 0-bank-conflict LDS epilogue.
"""

import math
from typing import Optional, Tuple, Union

import flydsl.compiler as flyc
import flydsl.expr as fx
import torch
from flydsl._mlir import ir
from flydsl._mlir.dialects import arith, llvm
from flydsl._mlir.dialects import rocdl as _r_ods
from flydsl.expr import const_expr, range_constexpr, rocdl
from flydsl.expr import math as fmath
from flydsl.expr.typing import T
from flydsl.expr.typing import Vector as Vec

from primus_turbo.flydsl.utils import buffer_ops

_D_LATENT = 512
_D_ROPE = 64
_BN = 128
_LOG2E = 1.4426950408889634
_CACHE: dict = {}
_DUMMY_SINK: dict = {}
_DUMMY_PE: dict = {}
_DUMMY_KVSC: dict = {}


def _raw(x):
    return x.ir_value() if hasattr(x, "ir_value") else x


def _alloc_lds_u8(byte_size: int):
    @fx.struct
    class _Smem:
        buf: fx.Array[fx.Int8, byte_size, 16]

    return _Smem


def build_sparse_mla_fp8_fwd(
    has_sink: bool = True,
    has_rope: bool = False,
    num_heads: int = 128,
    num_waves: int = 4,
    head_groups: int = 1,
    per_token_kv_scale: bool = False,
    unmasked: bool = False,
    fixed_max: bool = False,
    xcd_chunk: int = 32,
    kv_aux: int = 0,
    waves_per_eu: int = 0,
):
    assert num_heads % head_groups == 0
    CTA_HEADS = num_heads // head_groups
    assert CTA_HEADS in (64, 128), f"Unsupported CTA_HEADS={CTA_HEADS}"
    assert num_waves in (4, 8) and (CTA_HEADS // num_waves) in (16, 32)
    if fixed_max:
        assert unmasked, "fixed_max requires unmasked=True"

    NUM_WAVES = num_waves
    HEADS_PER_WAVE = CTA_HEADS // NUM_WAVES
    H_SUB = HEADS_PER_WAVE // 16
    NUM_THREADS = NUM_WAVES * 64
    KV_ROWS_PER_WAVE = _BN // NUM_WAVES
    N_STAGES = 2
    STAGE_BYTES = _BN * _D_LATENT  # 64 KiB
    PE_STAGE_BYTES = (_BN * _D_ROPE) if has_rope else 0  # 8 KiB
    KVSC_STAGE_BYTES = (_BN * 4) if per_token_kv_scale else 0  # 512 B

    PE_LDS_OFF = N_STAGES * STAGE_BYTES
    KVSC_LDS_OFF = PE_LDS_OFF + N_STAGES * PE_STAGE_BYTES
    MASK_LDS_OFF = KVSC_LDS_OFF + N_STAGES * KVSC_STAGE_BYTES
    TOTAL_LDS_BYTES = MASK_LDS_OFF + (0 if unmasked else 64)
    _SmemCls = _alloc_lds_u8(TOTAL_LDS_BYTES)

    D_TILES = _D_LATENT // 16  # 32
    N_TILES = _BN // 16  # 8
    Q_TOK_BYTES = num_heads * _D_LATENT
    Q_CTA_BYTES = CTA_HEADS * _D_LATENT

    @flyc.kernel(known_block_size=[NUM_THREADS, 1, 1])
    def _sparse_mla_fp8_fwd_kernel(
        Q_fp8: fx.Tensor,
        KV_fp8: fx.Tensor,
        Q_scale: fx.Tensor,
        KV_scale_ptr: fx.Tensor,
        Q_pe_fp8: fx.Tensor,
        KV_pe_fp8: fx.Tensor,
        TopK: fx.Tensor,
        Sink: fx.Tensor,
        O: fx.Tensor,
        LSE: fx.Tensor,
        total_tokens: fx.Int32,
        num_kv: fx.Int32,
        topk_k: fx.Int32,
        kv_scale_scalar: fx.Float32,
        inv_kv_scale_max_x256: fx.Float32,
        attn_scale: fx.Float32,
    ):
        i32 = fx.Int32
        i64 = fx.Int64
        f32 = fx.Float32
        bf16 = fx.BFloat16

        smem = fx.SharedAllocator().allocate(_SmemCls).peek()
        lds_base_i32 = i32(rocdl.readfirstlane(T.i32, _raw(i32(fx.ptrtoint(smem.buf.ptr)))))
        q_stage_lds_i32 = lds_base_i32 + i32(STAGE_BYTES)
        pe_base_i32 = lds_base_i32 + i32(PE_LDS_OFF)
        kvsc_base_i32 = lds_base_i32 + i32(KVSC_LDS_OFF)
        mask_base_i32 = lds_base_i32 + i32(MASK_LDS_OFF)

        bid = i32(fx.block_idx.x)
        if const_expr(head_groups == 1):
            hg = i32(0)
            if const_expr(xcd_chunk > 0):
                xc = i32(xcd_chunk)
                g_id = bid >> i32(3)
                xcd_id = bid & i32(7)
                full_lim = (total_tokens // (xc * i32(8))) * (xc * i32(8))
                r_idx = g_id // xc
                in_c = g_id - r_idx * xc
                tok = (bid < full_lim).select((r_idx * i32(8) + xcd_id) * xc + in_c, bid)
            else:
                tok = bid
        else:
            # Place all head_groups of the same token on the SAME XCD for ~100% L2 KV reuse!
            g_id = bid >> i32(3)
            xcd_id = bid & i32(7)
            hg = g_id % i32(head_groups)
            tok_linear = (g_id // i32(head_groups)) * i32(8) + xcd_id
            full_toks = (total_tokens // i32(8)) * i32(8)
            raw_tok = bid // i32(head_groups)
            raw_hg = bid - raw_tok * i32(head_groups)
            in_full = tok_linear < full_toks
            tok = in_full.select(tok_linear, raw_tok)
            hg = in_full.select(hg, raw_hg)
        tok64 = i64(tok)
        h_base = hg * i32(CTA_HEADS)

        tid = i32(fx.thread_idx.x)
        wave_id = i32(rocdl.readfirstlane(T.i32, _raw(tid >> i32(6))))
        lid = tid & i32(63)
        lo = lid & i32(15)
        grp = lid >> i32(4)

        v8i32_ty = ir.VectorType.get([8], T.i32)
        v4i32_ty = ir.VectorType.get([4], T.i32)
        v2i32_ty = ir.VectorType.get([2], T.i32)
        v4f32_ty = ir.VectorType.get([4], T.f32)
        v4bf16_ty = ir.VectorType.get([4], T.bf16)

        c0 = i32(0)
        c_log2e = f32(_LOG2E)
        c_256 = f32(256.0)
        c_448 = f32(448.0)
        c_ninf = f32(-3.4028234663852886e38)
        c_zero = f32(0.0)
        c_one = f32(1.0)

        def _swz4(r):
            return (r & i32(7)) | ((((r >> i32(3)) ^ (r >> i32(5))) & i32(1)) << i32(3))

        def _fmax(a, b):
            return f32(arith.MaxNumFOp(_raw(a), _raw(b), fastmath=arith.FastMathFlags.nnan).result)

        def _fmin(a, b):
            return f32(arith.MinNumFOp(_raw(a), _raw(b), fastmath=arith.FastMathFlags.nnan).result)

        def _bperm_f32(addr_i32, val_f32):
            v_i = llvm.BitcastOp(T.i32, _raw(val_f32)).result
            r_i = rocdl.ds_bpermute(T.i32, _raw(addr_i32), v_i)
            return f32(llvm.BitcastOp(T.f32, r_i).result)

        def _wait_vmcnt0():
            llvm.InlineAsmOp(
                res=None,
                operands_=[],
                asm_string="s_waitcnt vmcnt(0)",
                constraints="",
                has_side_effects=True,
            )

        def _wait_lgkm0():
            llvm.InlineAsmOp(
                res=None,
                operands_=[],
                asm_string="s_waitcnt lgkmcnt(0)",
                constraints="",
                has_side_effects=True,
            )

        c127 = i32(127)
        zero_v4f = llvm.ConstantOp(
            v4f32_ty, ir.DenseElementsAttr.get_splat(v4f32_ty, ir.FloatAttr.get(T.f32, 0.0))
        ).result

        def _mfma_fp8_vgpr_z(a_v8i32, b_v8i32):
            return rocdl.mfma_scale_f32_16x16x128_f8f6f4(
                v4f32_ty, [a_v8i32, b_v8i32, zero_v4f, 0, 0, 0, _raw(c127), 0, _raw(c127)]
            )

        def _mfma_fp8_vgpr_acc(a_v8i32, b_v8i32, c_v4f32):
            return rocdl.mfma_scale_f32_16x16x128_f8f6f4(
                v4f32_ty, [a_v8i32, b_v8i32, c_v4f32, 0, 0, 0, _raw(c127), 0, _raw(c127)]
            )

        def _mfma_fp8_agpr(a_v8i32, b_v8i32, c_v4f32):
            return llvm.InlineAsmOp(
                res=v4f32_ty,
                operands_=[a_v8i32, b_v8i32, c_v4f32],
                asm_string="v_mfma_f32_16x16x128_f8f6f4 $0, $1, $2, $0",
                constraints="=a,v,v,0",
                has_side_effects=False,
            ).result

        def _mfma_fp8_agpr_nop(a_v8i32, b_v8i32, c_v4f32):
            # Trailing s_nop 3 satisfies CDNA4's 4-cycle MFMA->VALU srcA/srcB WAR hazard window.
            return llvm.InlineAsmOp(
                res=v4f32_ty,
                operands_=[a_v8i32, b_v8i32, c_v4f32],
                asm_string="v_mfma_f32_16x16x128_f8f6f4 $0, $1, $2, $0\n\ts_nop 3",
                constraints="=a,v,v,0",
                has_side_effects=False,
            ).result

        def _scale_agpr_inplace(acc_v4f, alpha_v4f):
            res = arith.MulFOp(acc_v4f, alpha_v4f).result
            rocdl.sched_barrier(0)
            return res

        def _lds_v4i32(addr_i32):
            p = buffer_ops.create_llvm_ptr(i64(addr_i32).ir_value(), address_space=3)
            return llvm.LoadOp(v4i32_ty, p, alignment=16).result

        def _lds_v4f32(addr_i32):
            p = buffer_ops.create_llvm_ptr(i64(addr_i32).ir_value(), address_space=3)
            return llvm.LoadOp(v4f32_ty, p, alignment=16).result

        def _lds_tr8(addr_i32):
            p = buffer_ops.create_llvm_ptr(i64(addr_i32).ir_value(), address_space=3)
            return rocdl.ds_read_tr8_b64(v2i32_ty, p).result

        def _cat2(v0, v1):
            return llvm.ShuffleVectorOp(v8i32_ty, v0, v1, [0, 1, 2, 3, 4, 5, 6, 7]).result

        def _cat4(u0, u1, u2, u3):
            lo4 = llvm.ShuffleVectorOp(v4i32_ty, u0, u1, [0, 1, 2, 3]).result
            hi4 = llvm.ShuffleVectorOp(v4i32_ty, u2, u3, [0, 1, 2, 3]).result
            return llvm.ShuffleVectorOp(v8i32_ty, lo4, hi4, [0, 1, 2, 3, 4, 5, 6, 7]).result

        def _pack8(ws):
            v0 = llvm.UndefOp(v8i32_ty).result
            for idx in range_constexpr(8):
                v0 = llvm.InsertElementOp(v0, _raw(ws[idx]), _raw(i32(idx))).result
            return v0

        def _raw_dma_16(rsrc, lds_addr_i32, voff_bytes, soff_bytes, aux_val):
            lds_lane0 = rocdl.readfirstlane(T.i64, i64(lds_addr_i32).ir_value())
            lds_p = buffer_ops.create_llvm_ptr(lds_lane0, address_space=3)
            _r_ods.raw_ptr_buffer_load_async_lds(
                _raw(rsrc),
                lds_p,
                _raw(i32(16)),
                _raw(voff_bytes),
                _raw(soff_bytes),
                _raw(i32(0)),
                aux=ir.IntegerAttr.get(T.i32, int(aux_val)),
            )

        q_rsrc = buffer_ops.create_buffer_resource(
            Q_fp8,
            max_size=False,
            num_records_bytes=i64(Q_CTA_BYTES),
            base_byte_offset=tok64 * i64(Q_TOK_BYTES) + i64(h_base) * i64(_D_LATENT),
        )
        kv_rsrc = buffer_ops.create_buffer_resource(
            KV_fp8,
            max_size=False,
            num_records_bytes=i64(num_kv) * i64(_D_LATENT),
        )
        topk_tok = fx.get_iter(TopK) + tok64 * i64(topk_k)
        q_scale_tok = fx.get_iter(Q_scale) + tok64 * i64(num_heads) + i64(h_base)
        if const_expr(per_token_kv_scale):
            kvsc_iter = fx.get_iter(KV_scale_ptr)
        if const_expr(has_rope):
            qpe_tok = fx.get_iter(Q_pe_fp8) + (tok64 * i64(num_heads) + i64(h_base)) * i64(_D_ROPE)
            kvpe_rsrc = buffer_ops.create_buffer_resource(
                KV_pe_fp8,
                max_size=False,
                num_records_bytes=i64(num_kv) * i64(_D_ROPE),
            )

        kv_wave_row0 = wave_id * i32(KV_ROWS_PER_WAVE)
        pe_lane_r = lid >> i32(2)
        pe_lane_c = lid & i32(3)
        sub_r_dma = lid >> i32(5)
        c16_dma = lid & i32(31)
        dma_base_off = (c16_dma ^ _swz4(kv_wave_row0 + sub_r_dma)) << i32(4)

        def _load_idx_and_mask(t_base_i32, stage_i32):
            idx_k = t_base_i32 + kv_wave_row0 + (lid & i32(KV_ROWS_PER_WAVE - 1))
            in_k = idx_k < topk_k
            raw_kv = fx.generic_load(
                topk_tok + i64(in_k.select(idx_k, c0)), dtype=fx.Int32, count=1, nontemporal=True
            )
            # Explicit vmcnt(0): buffer_load..lds and global_load complete out of order on gfx950.
            _wait_vmcnt0()
            kv_row = in_k.select(raw_kv, i32(-1))
            if const_expr(not unmasked):
                b64 = i64(rocdl.ballot(T.i64, _raw((lid < i32(KV_ROWS_PER_WAVE)) & (kv_row >= c0))))
                b32 = i32(arith.TruncIOp(T.i32, _raw(b64)).result)
                if lid == c0:
                    if const_expr(KV_ROWS_PER_WAVE == 32):
                        p_m = buffer_ops.create_llvm_ptr(
                            i64(mask_base_i32 + (stage_i32 << i32(4)) + (wave_id << i32(2))).ir_value(),
                            address_space=3,
                        )
                        llvm.StoreOp(_raw(b32), p_m, alignment=4)
                    else:
                        b16 = arith.TruncIOp(T.i16, _raw(b32)).result
                        p_m = buffer_ops.create_llvm_ptr(
                            i64(mask_base_i32 + (stage_i32 << i32(4)) + (wave_id << i32(1))).ir_value(),
                            address_space=3,
                        )
                        llvm.StoreOp(b16, p_m, alignment=2)
            if const_expr(per_token_kv_scale):
                valid_sc = (lid < i32(KV_ROWS_PER_WAVE)) & (kv_row >= c0)
                sc_val = valid_sc.select(
                    fx.ptr_load(kvsc_iter + i64(valid_sc.select(kv_row, c0))), c_zero
                )
                if lid < i32(KV_ROWS_PER_WAVE):
                    p_sc = buffer_ops.create_llvm_ptr(
                        i64(
                            kvsc_base_i32 + (stage_i32 << i32(9)) + ((kv_wave_row0 + lid) << i32(2))
                        ).ir_value(),
                        address_space=3,
                    )
                    llvm.StoreOp(_raw(sc_val), p_sc, alignment=4)
            return kv_row

        def _issue_kv_dma(kv_row_vec, stage_i32):
            rocdl.sched_barrier(0)
            st_lds = lds_base_i32 + (stage_i32 << i32(16))
            st_lds_w = st_lds + kv_wave_row0 * i32(_D_LATENT)
            for rp in range_constexpr(KV_ROWS_PER_WAVE // 2):
                r0 = i32(rocdl.readlane(T.i32, _raw(kv_row_vec), _raw(i32(rp * 2))))
                r1 = i32(rocdl.readlane(T.i32, _raw(kv_row_vec), _raw(i32(rp * 2 + 1))))
                r_sel = (sub_r_dma == c0).select(r0, r1)
                xor_k = ((rp & 3) << 5) | (((rp >> 2) & 1) << 7)
                voff_k = (r_sel << i32(9)) | (dma_base_off ^ i32(xor_k))
                _raw_dma_16(kv_rsrc, st_lds_w + i32(rp * 2 * _D_LATENT), voff_k, c0, kv_aux)
            if const_expr(has_rope):
                st_pe = pe_base_i32 + (stage_i32 << i32(13))
                st_pe_w = st_pe + kv_wave_row0 * i32(_D_ROPE)
                for p16 in range_constexpr(KV_ROWS_PER_WAVE // 16):
                    r_pe = i32(
                        rocdl.ds_bpermute(
                            T.i32, _raw((i32(p16 * 16) + pe_lane_r) << i32(2)), _raw(kv_row_vec)
                        )
                    )
                    sw_pe = pe_lane_r & i32(3)
                    voff_pe = r_pe * i32(_D_ROPE) + ((pe_lane_c ^ sw_pe) << i32(4))
                    _raw_dma_16(kvpe_rsrc, st_pe_w + i32(p16 * 16 * _D_ROPE), voff_pe, c0, kv_aux)
            rocdl.asyncmark()
            rocdl.sched_barrier(0)

        # Overlapped prologue: Q_fp8 DMA -> stage 1, KV[0] DMA -> stage 0, ONE vmcnt(0)+barrier!
        q_wave_row0 = wave_id * i32(HEADS_PER_WAVE)
        q_dma_base = (c16_dma ^ _swz4(q_wave_row0 + sub_r_dma)) << i32(4)
        for rp in range_constexpr(HEADS_PER_WAVE // 2):
            xor_q = ((rp & 3) << 5) | (((rp >> 2) & 1) << 7)
            voff_q = (sub_r_dma << i32(9)) | (q_dma_base ^ i32(xor_q))
            soff_q = (q_wave_row0 + i32(rp * 2)) * i32(_D_LATENT)
            _raw_dma_16(
                q_rsrc,
                q_stage_lds_i32 + (q_wave_row0 + i32(rp * 2)) * i32(_D_LATENT),
                voff_q,
                soff_q,
                3,
            )

        qk_sc_base = (
            (attn_scale * c_log2e)
            if const_expr(per_token_kv_scale)
            else (kv_scale_scalar * attn_scale * c_log2e)
        )
        q_sc_l2 = []
        sink_l2 = []
        for hs in range_constexpr(H_SUB):
            h_i = q_wave_row0 + i32(hs * 16) + lo
            q_sc_l2.append(fx.ptr_load(q_scale_tok + i64(h_i)) * qk_sc_base)
            sink_l2.append(
                (fx.ptr_load(fx.get_iter(Sink) + i64(h_base + h_i)) * c_log2e)
                if const_expr(has_sink)
                else c_ninf
            )

        q_pe_regs = []
        zero_v4i = llvm.ConstantOp(
            v4i32_ty, ir.DenseElementsAttr.get_splat(v4i32_ty, ir.IntegerAttr.get(T.i32, 0))
        ).result
        if const_expr(has_rope):
            qpe_in = grp < i32(2)
            grp_c = qpe_in.select(grp, c0)
            for hs in range_constexpr(H_SUB):
                h_i = q_wave_row0 + i32(hs * 16) + lo
                qp0 = fx.generic_load(
                    qpe_tok + i64(h_i * i32(_D_ROPE) + grp_c * i32(32)),
                    dtype=fx.Int8,
                    count=16,
                    nontemporal=True,
                )
                qp1 = fx.generic_load(
                    qpe_tok + i64(h_i * i32(_D_ROPE) + grp_c * i32(32) + i32(16)),
                    dtype=fx.Int8,
                    count=16,
                    nontemporal=True,
                )
                v0_m = arith.SelectOp(
                    _raw(qpe_in), llvm.BitcastOp(v4i32_ty, _raw(qp0)).result, zero_v4i
                ).result
                v1_m = arith.SelectOp(
                    _raw(qpe_in), llvm.BitcastOp(v4i32_ty, _raw(qp1)).result, zero_v4i
                ).result
                q_pe_regs.append(_cat2(v0_m, v1_m))

        # Issue tile-0 TopK + KV DMA into stage 0 while Q_fp8 DMA finishes into stage 1!
        kv_idx0 = _load_idx_and_mask(c0, c0)
        _issue_kv_dma(kv_idx0, c0)
        # Explicit vmcnt(0)+lgkmcnt(0): global_load and buffer_load..lds can complete out of order.
        _wait_vmcnt0()
        _wait_lgkm0()
        rocdl.sched_barrier(0)
        rocdl.s_barrier()
        rocdl.sched_barrier(0)

        q_regs = []
        for hs in range_constexpr(H_SUB):
            r_q = q_wave_row0 + i32(hs * 16) + lo
            sw_q_rd = _swz4(r_q)
            row_lds = q_stage_lds_i32 + r_q * i32(_D_LATENT)
            qs_k = []
            for ks in range_constexpr(4):
                c0_log = i32(ks * 8) + grp * i32(2)
                qs_k.append(
                    _cat2(
                        _lds_v4i32(row_lds + ((c0_log ^ sw_q_rd) << i32(4))),
                        _lds_v4i32(row_lds + (((c0_log + i32(1)) ^ sw_q_rd) << i32(4))),
                    )
                )
            q_regs.append(qs_k)
        # Ensure Q_fp8 reads from stage 1 finish before tile-1 KV DMA overwrites stage 1.
        _wait_lgkm0()
        rocdl.sched_barrier(0)
        rocdl.s_barrier()
        rocdl.sched_barrier(0)

        zero_v4f = llvm.ConstantOp(
            v4f32_ty, ir.DenseElementsAttr.get_splat(v4f32_ty, ir.FloatAttr.get(T.f32, 0.0))
        ).result
        m_init = [sink_l2[hs] for hs in range_constexpr(H_SUB)]
        l_init = [f32(1.0) if const_expr(has_sink) else c_zero for _ in range_constexpr(H_SUB)]
        o_init = [[zero_v4f for _ in range_constexpr(D_TILES)] for _ in range_constexpr(H_SUB)]

        def _pack_st(ms, ls, os_):
            st = list(ms) + list(ls)
            for hs in range_constexpr(H_SUB):
                st.extend(os_[hs])
            return st

        def _unpack_st(st):
            ms = st[:H_SUB]
            ls = st[H_SUB : 2 * H_SUB]
            os_ = []
            off = 2 * H_SUB
            for _ in range_constexpr(H_SUB):
                os_.append(list(st[off : off + D_TILES]))
                off += D_TILES
            return ms, ls, os_

        num_tiles = (topk_k + i32(_BN - 1)) // i32(_BN)
        sw_qk0 = lo
        r_tr = lo >> i32(1)
        c_tr_b = (lo & i32(1)) << i32(3)
        sw_pv_e = r_tr | ((grp & i32(1)) << i32(3))

        for t_idx, st in range(0, num_tiles, 1, init=_pack_st(m_init, l_init, o_init)):
            cur_m, cur_l, cur_o = _unpack_st(st)
            t_i = i32(t_idx)
            cur_stage = t_i & i32(1)
            nxt_stage = cur_stage ^ i32(1)
            nxt_base = (t_i + i32(1)) * i32(_BN)
            has_nxt = (t_i + i32(1)) < num_tiles

            if has_nxt:
                nxt_kv_idx = _load_idx_and_mask(nxt_base, nxt_stage)
                _issue_kv_dma(nxt_kv_idx, nxt_stage)

            st_lds = lds_base_i32 + (cur_stage << i32(16))
            st_mask = mask_base_i32 + (cur_stage << i32(4))

            # 1. 0-BC 64-bank Depth-1/2 Software-Pipelined QK (0 hoisted VGPRs, direct 0-init!)
            s_tiles = [[zero_v4f for _ in range_constexpr(N_TILES)] for _ in range_constexpr(H_SUB)]
            k_base_p0 = st_lds + lo * i32(_D_LATENT) + (sw_qk0 << i32(4))
            k_base_p1 = k_base_p0 ^ i32(0x80)
            for ks in range_constexpr(4):
                c0_b = (i32(ks * 8) + (grp << i32(1))) << i32(4)
                c1_b = c0_b | i32(16)
                bk0_p0 = k_base_p0 ^ c0_b
                bk1_p0 = k_base_p0 ^ c1_b
                bk0_p1 = k_base_p1 ^ c0_b
                bk1_p1 = k_base_p1 ^ c1_b

                def _read_k(nb_c):
                    off_n = i32(nb_c * 16 * _D_LATENT)
                    if const_expr(((nb_c >> 1) & 1) == 0):
                        return _cat2(_lds_v4i32(bk0_p0 + off_n), _lds_v4i32(bk1_p0 + off_n))
                    return _cat2(_lds_v4i32(bk0_p1 + off_n), _lds_v4i32(bk1_p1 + off_n))

                k_cur = _read_k(0)
                for nb in range_constexpr(N_TILES):
                    if const_expr(nb + 1 < N_TILES):
                        k_nxt = _read_k(nb + 1)
                    rocdl.sched_barrier(0)
                    for hs in range_constexpr(H_SUB):
                        if const_expr(ks == 0):
                            s_tiles[hs][nb] = _mfma_fp8_vgpr_z(k_cur, q_regs[hs][ks])
                        else:
                            s_tiles[hs][nb] = _mfma_fp8_vgpr_acc(k_cur, q_regs[hs][ks], s_tiles[hs][nb])
                    if const_expr(nb + 1 < N_TILES):
                        k_cur = k_nxt

            if const_expr(has_rope):
                st_pe = pe_base_i32 + (cur_stage << i32(13))
                pe_in = grp < i32(2)
                grp_c = pe_in.select(grp, c0)
                sw_p = lo & i32(3)
                pe_r_base = st_pe + lo * i32(_D_ROPE)
                pe_b0 = pe_r_base + (((grp_c * i32(2)) ^ sw_p) << i32(4))
                pe_b1 = pe_r_base + (((grp_c * i32(2) + i32(1)) ^ sw_p) << i32(4))
                for nb in range_constexpr(N_TILES):
                    off_p = i32(nb * 16 * _D_ROPE)
                    kp0 = arith.SelectOp(_raw(pe_in), _lds_v4i32(pe_b0 + off_p), zero_v4i).result
                    kp1 = arith.SelectOp(_raw(pe_in), _lds_v4i32(pe_b1 + off_p), zero_v4i).result
                    k_pe_v8 = _cat2(kp0, kp1)
                    for hs in range_constexpr(H_SUB):
                        s_tiles[hs][nb] = _mfma_fp8_vgpr_acc(k_pe_v8, q_pe_regs[hs], s_tiles[hs][nb])

            # 2. Softmax + 2-step XOR butterfly P-transpose
            rocdl.sched_barrier(0)
            bp1 = (((grp ^ i32(1)) << i32(4)) | lo) << i32(2)
            bp2 = (((grp ^ i32(2)) << i32(4)) | lo) << i32(2)
            if const_expr(not unmasked):
                vm_v4 = Vec(_lds_v4i32(st_mask))
                vm_s = [i32(rocdl.readfirstlane(T.i32, _raw(vm_v4[w]))) for w in range_constexpr(4)]
                all_valid = (vm_s[0] & vm_s[1] & vm_s[2] & vm_s[3]) == i32(-1)
            if const_expr(per_token_kv_scale):
                st_kvsc = kvsc_base_i32 + (cur_stage << i32(9)) + (grp << i32(4))
                kv_sc_tiles = [Vec(_lds_v4f32(st_kvsc + i32(nb * 64))) for nb in range_constexpr(N_TILES)]

            p_v8_all = []
            alpha_all = []
            new_m_list = []
            new_l_list = []
            for hs in range_constexpr(H_SUB):
                sc_l2 = q_sc_l2[hs]
                row_max = cur_m[hs]
                alpha = c_one
                l_scaled = cur_l[hs]
                p_sum = c_zero
                w_p = [c0] * 8

                if const_expr(unmasked):
                    if const_expr(fixed_max):
                        is_t0 = t_i == c0
                        if is_t0:
                            for nb in range_constexpr(N_TILES):
                                sv = Vec(s_tiles[hs][nb])
                                for e in range_constexpr(4):
                                    s_val = f32(sv[e]) * (
                                        (sc_l2 * f32(kv_sc_tiles[nb][e]))
                                        if const_expr(per_token_kv_scale)
                                        else sc_l2
                                    )
                                    row_max = _fmax(row_max, s_val)
                            row_max = _fmax(row_max, _bperm_f32(bp1, row_max))
                            row_max = _fmax(row_max, _bperm_f32(bp2, row_max)) + f32(4.0)
                            alpha = (cur_m[hs] > c_ninf).select(
                                f32(rocdl.exp2(T.f32, _raw(cur_m[hs] - row_max))), c_zero
                            )
                            l_scaled = cur_l[hs] * alpha
                        for nb in range_constexpr(N_TILES):
                            sv = Vec(s_tiles[hs][nb])
                            pq = []
                            for e in range_constexpr(4):
                                s_val = f32(sv[e]) * (
                                    (sc_l2 * f32(kv_sc_tiles[nb][e]))
                                    if const_expr(per_token_kv_scale)
                                    else sc_l2
                                )
                                pe = f32(rocdl.exp2(T.f32, _raw(s_val - row_max)))
                                p_sum = p_sum + pe
                                p_mul = (
                                    (f32(kv_sc_tiles[nb][e]) * inv_kv_scale_max_x256)
                                    if const_expr(per_token_kv_scale)
                                    else c_256
                                )
                                pq.append(_fmin(pe * p_mul, c_448))
                            pw = rocdl.cvt_pk_fp8_f32(T.i32, _raw(pq[0]), _raw(pq[1]), _raw(c0), False)
                            pw = rocdl.cvt_pk_fp8_f32(T.i32, _raw(pq[2]), _raw(pq[3]), pw, True)
                            w_p[nb] = i32(pw)
                    else:
                        for nb in range_constexpr(N_TILES):
                            sv = Vec(s_tiles[hs][nb])
                            for e in range_constexpr(4):
                                s_val = f32(sv[e]) * (
                                    (sc_l2 * f32(kv_sc_tiles[nb][e]))
                                    if const_expr(per_token_kv_scale)
                                    else sc_l2
                                )
                                row_max = _fmax(row_max, s_val)
                        row_max = _fmax(row_max, _bperm_f32(bp1, row_max))
                        row_max = _fmax(row_max, _bperm_f32(bp2, row_max))
                        alpha = (cur_m[hs] > c_ninf).select(
                            f32(rocdl.exp2(T.f32, _raw(cur_m[hs] - row_max))), c_zero
                        )
                        l_scaled = cur_l[hs] * alpha
                        for nb in range_constexpr(N_TILES):
                            sv = Vec(s_tiles[hs][nb])
                            pq = []
                            for e in range_constexpr(4):
                                s_val = f32(sv[e]) * (
                                    (sc_l2 * f32(kv_sc_tiles[nb][e]))
                                    if const_expr(per_token_kv_scale)
                                    else sc_l2
                                )
                                pe = f32(rocdl.exp2(T.f32, _raw(s_val - row_max)))
                                p_sum = p_sum + pe
                                p_mul = (
                                    (f32(kv_sc_tiles[nb][e]) * inv_kv_scale_max_x256)
                                    if const_expr(per_token_kv_scale)
                                    else c_256
                                )
                                pq.append(pe * p_mul)
                            pw = rocdl.cvt_pk_fp8_f32(T.i32, _raw(pq[0]), _raw(pq[1]), _raw(c0), False)
                            pw = rocdl.cvt_pk_fp8_f32(T.i32, _raw(pq[2]), _raw(pq[3]), pw, True)
                            w_p[nb] = i32(pw)
                else:
                    if all_valid:
                        for nb in range_constexpr(N_TILES):
                            sv = Vec(s_tiles[hs][nb])
                            for e in range_constexpr(4):
                                s_val = f32(sv[e]) * (
                                    (sc_l2 * f32(kv_sc_tiles[nb][e]))
                                    if const_expr(per_token_kv_scale)
                                    else sc_l2
                                )
                                row_max = _fmax(row_max, s_val)
                        row_max = _fmax(row_max, _bperm_f32(bp1, row_max))
                        row_max = _fmax(row_max, _bperm_f32(bp2, row_max))
                        alpha = (cur_m[hs] > c_ninf).select(
                            f32(rocdl.exp2(T.f32, _raw(cur_m[hs] - row_max))), c_zero
                        )
                        l_scaled = cur_l[hs] * alpha
                        for nb in range_constexpr(N_TILES):
                            sv = Vec(s_tiles[hs][nb])
                            pq = []
                            for e in range_constexpr(4):
                                s_val = f32(sv[e]) * (
                                    (sc_l2 * f32(kv_sc_tiles[nb][e]))
                                    if const_expr(per_token_kv_scale)
                                    else sc_l2
                                )
                                pe = f32(rocdl.exp2(T.f32, _raw(s_val - row_max)))
                                p_sum = p_sum + pe
                                p_mul = (
                                    (f32(kv_sc_tiles[nb][e]) * inv_kv_scale_max_x256)
                                    if const_expr(per_token_kv_scale)
                                    else c_256
                                )
                                pq.append(pe * p_mul)
                            pw = rocdl.cvt_pk_fp8_f32(T.i32, _raw(pq[0]), _raw(pq[1]), _raw(c0), False)
                            pw = rocdl.cvt_pk_fp8_f32(T.i32, _raw(pq[2]), _raw(pq[3]), pw, True)
                            w_p[nb] = i32(pw)
                    else:
                        for nb in range_constexpr(N_TILES):
                            mw = vm_s[nb >> 1]
                            bit_b = i32((nb & 1) * 16) + (grp << i32(2))
                            sv = Vec(s_tiles[hs][nb])
                            for e in range_constexpr(4):
                                vb = (mw & (i32(1) << (bit_b + i32(e)))) != c0
                                s_val = f32(sv[e]) * (
                                    (sc_l2 * f32(kv_sc_tiles[nb][e]))
                                    if const_expr(per_token_kv_scale)
                                    else sc_l2
                                )
                                row_max = _fmax(row_max, vb.select(s_val, c_ninf))
                        row_max = _fmax(row_max, _bperm_f32(bp1, row_max))
                        row_max = _fmax(row_max, _bperm_f32(bp2, row_max))
                        alpha = (cur_m[hs] > c_ninf).select(
                            f32(rocdl.exp2(T.f32, _raw(cur_m[hs] - row_max))), c_zero
                        )
                        l_scaled = cur_l[hs] * alpha
                        for nb in range_constexpr(N_TILES):
                            mw = vm_s[nb >> 1]
                            bit_b = i32((nb & 1) * 16) + (grp << i32(2))
                            sv = Vec(s_tiles[hs][nb])
                            pq = []
                            for e in range_constexpr(4):
                                vb = (mw & (i32(1) << (bit_b + i32(e)))) != c0
                                s_val = f32(sv[e]) * (
                                    (sc_l2 * f32(kv_sc_tiles[nb][e]))
                                    if const_expr(per_token_kv_scale)
                                    else sc_l2
                                )
                                pe = vb.select(f32(rocdl.exp2(T.f32, _raw(s_val - row_max))), c_zero)
                                p_sum = p_sum + pe
                                p_mul = (
                                    (f32(kv_sc_tiles[nb][e]) * inv_kv_scale_max_x256)
                                    if const_expr(per_token_kv_scale)
                                    else c_256
                                )
                                pq.append(pe * p_mul)
                            pw = rocdl.cvt_pk_fp8_f32(T.i32, _raw(pq[0]), _raw(pq[1]), _raw(c0), False)
                            pw = rocdl.cvt_pk_fp8_f32(T.i32, _raw(pq[2]), _raw(pq[3]), pw, True)
                            w_p[nb] = i32(pw)

                p_sum = p_sum + _bperm_f32(bp1, p_sum)
                p_sum = p_sum + _bperm_f32(bp2, p_sum)

                is_e1 = (grp & i32(1)) == c0
                t1 = [c0] * 8
                for blk2 in range_constexpr(2):
                    b0 = blk2 * 4
                    for sub in range_constexpr(2):
                        sv_b = is_e1.select(w_p[b0 + 2 + sub], w_p[b0 + sub])
                        rv_b = i32(rocdl.ds_bpermute(T.i32, _raw(bp1), _raw(sv_b)))
                        t1[b0 + sub * 2 + 0] = is_e1.select(w_p[b0 + sub], rv_b)
                        t1[b0 + sub * 2 + 1] = is_e1.select(rv_b, w_p[b0 + 2 + sub])
                is_e2 = (grp & i32(2)) == c0
                p_ord = [c0] * 8
                for sub in range_constexpr(2):
                    for j in range_constexpr(2):
                        sv_b = is_e2.select(t1[4 + sub * 2 + j], t1[sub * 2 + j])
                        rv_b = i32(rocdl.ds_bpermute(T.i32, _raw(bp2), _raw(sv_b)))
                        p_ord[sub * 4 + j] = is_e2.select(t1[sub * 2 + j], rv_b)
                        p_ord[sub * 4 + 2 + j] = is_e2.select(rv_b, t1[4 + sub * 2 + j])

                p_v8_all.append(_pack8(p_ord))
                alpha_all.append(alpha)
                new_m_list.append(row_max)
                new_l_list.append(l_scaled + p_sum)

            if const_expr(not fixed_max):
                for hs in range_constexpr(H_SUB):
                    alpha_hs = alpha_all[hs]
                    o_hs = cur_o[hs]
                    need_rs = i64(rocdl.ballot(T.i64, _raw(alpha_hs != c_one))) != i64(0)
                    if need_rs:
                        a_v4 = llvm.UndefOp(v4f32_ty).result
                        for e in range_constexpr(4):
                            a_v4 = llvm.InsertElementOp(a_v4, _raw(alpha_hs), _raw(i32(e))).result
                        for dt in range_constexpr(D_TILES):
                            o_hs[dt] = _scale_agpr_inplace(o_hs[dt], a_v4)
                    cur_o[hs] = o_hs

            # 3. 0-BC 64-bank Depth-1/2 Software-Pipelined PV directly into AGPRs
            rocdl.sched_barrier(0)
            tr_base_e = st_lds + (grp * i32(32) + r_tr) * i32(_D_LATENT) + c_tr_b + (sw_pv_e << i32(4))
            tr_base_o = tr_base_e ^ i32(0x80)

            def _read_v_0bc(dt_c):
                dt_lo_b = i32((dt_c & 15) << 4)
                imm_h = i32((dt_c >> 4) * 256)
                b_even = (tr_base_e ^ dt_lo_b) + imm_h
                b_odd = (tr_base_o ^ dt_lo_b) + imm_h
                return _cat4(
                    _lds_tr8(b_even),
                    _lds_tr8(b_odd + i32(8 * _D_LATENT)),
                    _lds_tr8(b_even + i32(16 * _D_LATENT)),
                    _lds_tr8(b_odd + i32(24 * _D_LATENT)),
                )

            v_cur = _read_v_0bc(0)
            for dt in range_constexpr(D_TILES):
                if const_expr(dt + 1 < D_TILES):
                    v_nxt = _read_v_0bc(dt + 1)
                rocdl.sched_barrier(0)
                for hs in range_constexpr(H_SUB):
                    if const_expr(hs == H_SUB - 1):
                        cur_o[hs][dt] = _mfma_fp8_agpr_nop(v_cur, p_v8_all[hs], cur_o[hs][dt])
                    else:
                        cur_o[hs][dt] = _mfma_fp8_agpr(v_cur, p_v8_all[hs], cur_o[hs][dt])
                if const_expr(dt + 1 < D_TILES):
                    v_cur = v_nxt

            if has_nxt:
                rocdl.wait_asyncmark(0)
                if const_expr(per_token_kv_scale or not unmasked):
                    _wait_lgkm0()
                rocdl.sched_barrier(0)
                rocdl.s_barrier()
                rocdl.sched_barrier(0)
            st_end = yield _pack_st(new_m_list, new_l_list, cur_o)

        ms, ls, os_ = _unpack_st(st_end)

        # 4. 0-BC 128 KiB coalesced LDS O epilogue (64 lanes x 16B = 1024B full row per store!)
        rocdl.sched_barrier(0)
        rocdl.s_barrier()
        rocdl.sched_barrier(0)

        lse_tok = fx.get_iter(LSE) + tok64 * i64(num_heads) + i64(h_base)
        c_ln2 = f32(0.6931471805599453)
        kv_sc_div256 = kv_scale_scalar * f32(1.0 / 256.0)
        grp_hi = grp >> i32(1)
        grp_lo_b = (grp & i32(1)) << i32(3)
        for hs in range_constexpr(H_SUB):
            h_i = q_wave_row0 + i32(hs * 16) + lo
            l_val = ls[hs]
            has_mass = l_val > c_zero
            out_sc = has_mass.select(kv_sc_div256 / l_val, c_zero)
            if grp == c0:
                lse_v = has_mass.select((ms[hs] + fmath.log2(l_val)) * c_ln2, c_ninf)
                fx.ptr_store(lse_v, lse_tok + i64(h_i))
            o_lds_row = lds_base_i32 + (h_i << i32(10)) + grp_lo_b
            sw_o = lo
            for dt in range_constexpr(D_TILES):
                ov = Vec(os_[hs][dt])
                v4b = llvm.UndefOp(v4bf16_ty).result
                for e in range_constexpr(4):
                    v4b = llvm.InsertElementOp(
                        v4b, _raw(bf16(f32(ov[e]) * out_sc)), _raw(i32(e))
                    ).result
                c16_phys = (i32(dt * 2) + grp_hi) ^ sw_o
                p_o = buffer_ops.create_llvm_ptr(
                    i64(o_lds_row + (c16_phys << i32(4))).ir_value(), address_space=3
                )
                llvm.StoreOp(v4b, p_o, alignment=8)

        _wait_lgkm0()
        rocdl.sched_barrier(0)
        rocdl.s_barrier()
        rocdl.sched_barrier(0)

        o_tok_i32 = fx.get_iter(O) + (tok64 * i64(num_heads) + i64(h_base)) * i64(_D_LATENT // 2)
        rows_per_wave_ep = CTA_HEADS // NUM_WAVES
        row0_ep = wave_id * i32(rows_per_wave_ep)
        for ri in range_constexpr(rows_per_wave_ep):
            r_ep = row0_ep + i32(ri)
            c16_phys_r = lid ^ (r_ep & i32(15))
            val16 = _lds_v4i32(lds_base_i32 + (r_ep << i32(10)) + (c16_phys_r << i32(4)))
            p_g = o_tok_i32 + i64(r_ep) * i64(_D_LATENT // 2) + i64(lid) * i64(4)
            fx.generic_store(p_g, Vec(val16), nontemporal=True)

    @flyc.jit
    def launch(
        Q_fp8: fx.Tensor,
        KV_fp8: fx.Tensor,
        Q_scale: fx.Tensor,
        KV_scale_ptr: fx.Tensor,
        Q_pe_fp8: fx.Tensor,
        KV_pe_fp8: fx.Tensor,
        TopK: fx.Tensor,
        Sink: fx.Tensor,
        O: fx.Tensor,
        LSE: fx.Tensor,
        total_tokens: fx.Int32,
        num_kv: fx.Int32,
        topk_k: fx.Int32,
        kv_scale_scalar: fx.Float32,
        inv_kv_scale_max_x256: fx.Float32,
        attn_scale: fx.Float32,
        stream: fx.Stream = fx.Stream(None),  # noqa: B008
    ):
        _sparse_mla_fp8_fwd_kernel(
            Q_fp8,
            KV_fp8,
            Q_scale,
            KV_scale_ptr,
            Q_pe_fp8,
            KV_pe_fp8,
            TopK,
            Sink,
            O,
            LSE,
            total_tokens,
            num_kv,
            topk_k,
            kv_scale_scalar,
            inv_kv_scale_max_x256,
            attn_scale,
        ).launch(grid=(total_tokens * head_groups, 1, 1), block=(NUM_THREADS, 1, 1), stream=stream)

    if waves_per_eu > 0:
        launch.compile_hints["waves_per_eu"] = waves_per_eu
    if NUM_WAVES == 4:
        launch.compile_hints["llvm_options"] = {
            "amdgpu-disable-unclustered-high-rp-reschedule": True,
        }
    return launch


def sparse_mla_fp8_fwd_flydsl(
    q_fp8: torch.Tensor,
    kv_fp8: torch.Tensor,
    q_scale: torch.Tensor,
    kv_scale: Union[float, torch.Tensor],
    topk_indices: torch.Tensor,
    attn_sink: Optional[torch.Tensor] = None,
    q_pe_fp8: Optional[torch.Tensor] = None,
    kv_pe_fp8: Optional[torch.Tensor] = None,
    kv_lora_rank: int = 512,
    scale: Optional[float] = None,
    has_rope: bool = False,
    fast_path: bool = False,
    kv_scale_max: Optional[float] = None,
    num_waves: Optional[int] = None,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Run the native gfx950 FP8 sparse-MLA forward kernel.

    Args:
        q_fp8: ``[T, H, 512]`` or ``[T, H, 576]`` ``float8_e4m3fn`` query.
        kv_fp8: ``[num_kv, 512]``, ``[num_kv, 1, 512]``, ``[num_kv, 576]``, or
            ``[num_kv, 1, 576]`` ``float8_e4m3fn`` single-latent KV cache.
        q_scale: ``[T, H]`` ``float32`` per-(token, head) dequantization scale for ``q_fp8``.
        kv_scale: ``float`` / 0-D tensor (tensorwise scale, fastest for RMSNorm'd MLA latents)
            or ``[num_kv]`` ``float32`` per-KV-token dequantization scale.
        topk_indices: ``[T, K]`` ``int32`` KV row indices (``-1`` padded).
        attn_sink: optional ``[H]`` ``float32`` per-head attention sink logit.
        q_pe_fp8: optional separate ``[T, H, 64]`` ``float8_e4m3fn`` RoPE tail.
        kv_pe_fp8: optional separate ``[num_kv, 64]`` ``float8_e4m3fn`` RoPE tail.
        kv_lora_rank: latent width (must be 512).
        scale: QK scale (defaults to ``1 / sqrt(576 if rope else 512)``).
        has_rope: score the 64-col RoPE tail (auto-enabled if ``q_pe_fp8`` is given).
        fast_path: unmasked fixed-shift fast path (requires all ``topk_indices >= 0``).
        kv_scale_max: optional precomputed ``max(kv_scale)`` for 1-D ``kv_scale`` to avoid sync.
        num_waves: override wave count (4 or 8; defaults to 4).

    Returns:
        ``(o, lse)`` where ``o`` is ``[T, H, 512]`` ``bfloat16`` and ``lse`` is ``[T, H]`` ``float32``.
    """
    if kv_lora_rank != _D_LATENT:
        raise ValueError(f"kv_lora_rank must be {_D_LATENT}, got {kv_lora_rank}")
    if q_fp8.dtype != torch.float8_e4m3fn or kv_fp8.dtype != torch.float8_e4m3fn:
        raise ValueError(f"q_fp8 and kv_fp8 must be float8_e4m3fn, got {q_fp8.dtype} and {kv_fp8.dtype}")
    if q_scale.dtype != torch.float32:
        raise ValueError(f"q_scale must be float32, got {q_scale.dtype}")
    if topk_indices.dtype != torch.int32:
        raise ValueError(f"topk_indices must be int32, got {topk_indices.dtype}")
    if q_fp8.ndim != 3:
        raise ValueError(f"q_fp8 must be 3-D [T, H, D], got shape {tuple(q_fp8.shape)}")

    T_len, H, d_q = q_fp8.shape
    if H not in (64, 128):
        raise ValueError(f"num_heads must be 64 or 128, got {H}")
    if kv_fp8.ndim == 3 and kv_fp8.shape[1] == 1:
        kv_2d = kv_fp8.squeeze(1)
    elif kv_fp8.ndim == 2:
        kv_2d = kv_fp8
    else:
        raise ValueError(f"kv_fp8 must be [num_kv, D] or [num_kv, 1, D], got {tuple(kv_fp8.shape)}")
    num_kv, d_kv = kv_2d.shape
    if topk_indices.ndim != 2 or topk_indices.shape[0] != T_len:
        raise ValueError(f"topk_indices must be [{T_len}, K], got {tuple(topk_indices.shape)}")
    if q_scale.shape != (T_len, H):
        raise ValueError(f"q_scale must be [{T_len}, {H}], got {tuple(q_scale.shape)}")
    K_len = topk_indices.shape[1]

    use_rope = has_rope or (q_pe_fp8 is not None) or (kv_pe_fp8 is not None)
    if use_rope:
        if q_pe_fp8 is None:
            if d_q != _D_LATENT + _D_ROPE:
                raise ValueError(f"has_rope=True requires d_q=576 or q_pe_fp8, got d_q={d_q}")
            q_nope = q_fp8.narrow(-1, 0, _D_LATENT).contiguous()
            q_pe = q_fp8.narrow(-1, _D_LATENT, _D_ROPE).contiguous()
        else:
            if d_q not in (_D_LATENT, _D_LATENT + _D_ROPE):
                raise ValueError(f"Invalid q_fp8 dim {d_q}")
            q_nope = q_fp8.narrow(-1, 0, _D_LATENT).contiguous()
            q_pe = q_pe_fp8.contiguous()
        if kv_pe_fp8 is None:
            if d_kv != _D_LATENT + _D_ROPE:
                raise ValueError(f"has_rope=True requires d_kv=576 or kv_pe_fp8, got d_kv={d_kv}")
            kv_nope = kv_2d.narrow(-1, 0, _D_LATENT).contiguous()
            kv_pe = kv_2d.narrow(-1, _D_LATENT, _D_ROPE).contiguous()
        else:
            kv_nope = kv_2d.narrow(-1, 0, _D_LATENT).contiguous()
            kv_pe = kv_pe_fp8.contiguous()
        if q_pe.dtype != torch.float8_e4m3fn or kv_pe.dtype != torch.float8_e4m3fn:
            raise ValueError("q_pe_fp8 and kv_pe_fp8 must be float8_e4m3fn")
        if q_pe.shape != (T_len, H, _D_ROPE) or kv_pe.shape != (num_kv, _D_ROPE):
            raise ValueError(f"RoPE shapes mismatch: q_pe={tuple(q_pe.shape)}, kv_pe={tuple(kv_pe.shape)}")
    else:
        if d_q not in (_D_LATENT, _D_LATENT + _D_ROPE) or d_kv not in (_D_LATENT, _D_LATENT + _D_ROPE):
            raise ValueError(f"Expected latent dim 512 or 576, got q={d_q}, kv={d_kv}")
        q_nope = q_fp8.narrow(-1, 0, _D_LATENT).contiguous()
        kv_nope = kv_2d.narrow(-1, 0, _D_LATENT).contiguous()
        q_pe = None
        kv_pe = None

    if num_kv * _D_LATENT >= (1 << 32):
        raise ValueError(f"kv_fp8 exceeds 32-bit buffer resource limit ({num_kv} rows)")

    has_sink = attn_sink is not None
    if has_sink and (attn_sink.dtype != torch.float32 or attn_sink.shape != (H,)):
        raise ValueError(f"attn_sink must be ({H},) float32, got {tuple(attn_sink.shape)} {attn_sink.dtype}")

    dev = q_fp8.device
    if T_len == 0:
        return (
            torch.empty((0, H, _D_LATENT), dtype=torch.bfloat16, device=dev),
            torch.empty((0, H), dtype=torch.float32, device=dev),
        )
    if K_len == 0:
        o = torch.zeros((T_len, H, _D_LATENT), dtype=torch.bfloat16, device=dev)
        if has_sink:
            lse = attn_sink.to(torch.float32).unsqueeze(0).expand(T_len, H).contiguous()
        else:
            lse = torch.full((T_len, H), -3.4028234663852886e38, dtype=torch.float32, device=dev)
        return o, lse

    per_tok_kv_sc = False
    if isinstance(kv_scale, torch.Tensor):
        if kv_scale.ndim == 0:
            kv_sc_val = float(kv_scale.item())
            kv_sc_ptr = _DUMMY_KVSC.setdefault(dev, torch.empty(1, dtype=torch.float32, device=dev))
            inv_kv_sc_max_x256 = 256.0
        elif kv_scale.ndim == 1 and kv_scale.shape[0] == num_kv and kv_scale.dtype == torch.float32:
            per_tok_kv_sc = True
            kv_sc_ptr = kv_scale.contiguous()
            kv_sc_val = (
                float(kv_scale_max)
                if kv_scale_max is not None
                else max(float(kv_sc_ptr.amax().item()), 1e-12)
            )
            inv_kv_sc_max_x256 = 256.0 / max(kv_sc_val, 1e-12)
        else:
            raise ValueError(f"kv_scale must be scalar or ({num_kv},) float32, got {tuple(kv_scale.shape)}")
    else:
        kv_sc_val = float(kv_scale)
        kv_sc_ptr = _DUMMY_KVSC.setdefault(dev, torch.empty(1, dtype=torch.float32, device=dev))
        inv_kv_sc_max_x256 = 256.0

    if scale is None:
        scale = 1.0 / math.sqrt(_D_LATENT + (_D_ROPE if use_rope else 0))

    nw = num_waves if num_waves is not None else 4
    unmasked = bool(fast_path)
    fixed_max = bool(fast_path)
    # Use 64-head split CTAs (same-XCD co-scheduled) for exact online softmax on H=128 so
    # every single configuration stays 0-spill (privB=0) inside CDNA4's unified register file.
    head_groups = 1 if (H == 64 or fixed_max) else (H // 64)
    wpe = 2 if (nw == 8 and fixed_max and head_groups == 1 and not use_rope and not per_tok_kv_sc) else 0

    sink_t = (
        attn_sink.contiguous()
        if has_sink
        else _DUMMY_SINK.setdefault(dev, torch.empty(1, dtype=torch.float32, device=dev))
    )
    dummy_pe = _DUMMY_PE.setdefault(dev, torch.empty(1, dtype=torch.int8, device=dev))
    q_pe_t = q_pe.view(torch.int8).reshape(-1) if use_rope else dummy_pe
    kv_pe_t = kv_pe.view(torch.int8).reshape(-1) if use_rope else dummy_pe

    o = torch.empty((T_len, H, _D_LATENT), dtype=torch.bfloat16, device=dev)
    lse = torch.empty((T_len, H), dtype=torch.float32, device=dev)

    args = (
        q_nope.view(torch.int8).reshape(T_len, -1),
        kv_nope.view(torch.int8).reshape(num_kv, -1),
        q_scale.contiguous(),
        kv_sc_ptr,
        q_pe_t,
        kv_pe_t,
        topk_indices.contiguous(),
        sink_t,
        o.view(torch.int32).reshape(-1),
        lse,
        int(T_len),
        int(num_kv),
        int(K_len),
        float(kv_sc_val),
        float(inv_kv_sc_max_x256),
        float(scale),
        fx.Stream(torch.cuda.current_stream(dev)),
    )

    key = (dev, has_sink, use_rope, H, nw, head_groups, per_tok_kv_sc, unmasked, fixed_max, wpe)
    fn = _CACHE.get(key)
    if fn is None:
        jf = build_sparse_mla_fp8_fwd(
            has_sink=has_sink,
            has_rope=use_rope,
            num_heads=H,
            num_waves=nw,
            head_groups=head_groups,
            per_token_kv_scale=per_tok_kv_sc,
            unmasked=unmasked,
            fixed_max=fixed_max,
            waves_per_eu=wpe,
        )
        fn = flyc.compile(jf, *args)
        _CACHE[key] = fn
    fn(*args)
    return o, lse
