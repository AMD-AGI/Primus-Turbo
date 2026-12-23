###############################################################################
# SPDX-License-Identifier: Apache-2.0
#
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 FlyDSL Project Contributors
#
# Adapted from FlyDSL (https://github.com/ROCm/FlyDSL)
# Modified by the Primus-Turbo team.
#
# This file is distributed under the Apache License 2.0 (see LICENSE-APACHE),
# not the MIT license that covers the rest of Primus-Turbo (see LICENSE).
###############################################################################

# The mainloop is adapted from aiter (https://github.com/ROCm/aiter, amd-aiter 0.1.24.post1):
# aiter/ops/flydsl/kernels/gemm_a8w8_256x256_gfx1250.py, gemm_a8w8_gfx1250.py and gemm_common_gfx1250.py, where
# aiter is Copyright (C) 2024-2026, Advanced Micro Devices, Inc., under the MIT license.

"""MXFP8 NT GEMM mainloop for gfx1250: ``out[M, N] (+)= (a * sa)[M, K] @ (b * sb)[N, K]^T``, fp32 accumulation,
``out`` bf16 or fp32, optionally ``out += result`` (beta = 1, rounded once).

The operand layout is the harness's (``gemm/_harness/gemm_mxfp8_blocked.py``): E4M3 in 16x16 blocks
``[rows/16][K/16][16][16]`` (each block's 256 bytes contiguous: a K step of 16 rows is one 2 KiB TDM row), one E8M0
scale byte per 32 K packed ``[ceil(rows/32)][K/128][32][4]``. Rows of ``a`` past M in its last block feed only output
rows past M, which are not stored. A half last K step (kpair 2, K % 256 == 128) loads whole block rows of ``a`` and
``b``, 2048 B past their last one (the TDM clamps the data, not the addressing): ``entry.py`` runs it only where the
storage holds that slack, else kpair 1, which has no partial step.

The mainloop is aiter's gfx1250 tile: 2x2 waves of up to 128x128, ``v_wmma_scale_f32_16x16x128_f8f6f4`` with one
scale VGPR feeding two WMMAs, ``num_buffers`` LDS slots of ``kpair`` 128-wide K steps filled by per-wave TDM
descriptors (wave 0: A, 1: B, 2: A scales, 3: B scales), a split signal / wait barrier per slot, cluster multicast
of the shared tiles. Added here: A in 16x16 blocks like B, mx32 scales, M / N / K tails by TDM out-of-bounds
zero fill (a half last K step loads half rows), an LDS-staged epilogue with 16-byte buffer stores, beta = 1 (the
old C fetched during the last K step where it fits) and persistent workgroups.
"""

from __future__ import annotations

import flydsl.compiler as flyc
import flydsl.expr as fx
from flydsl._mlir.dialects import llvm as _llvm
from flydsl.expr import const_expr, gpu, range_constexpr, rocdl
from flydsl.expr.rocdl import cluster, tdm_ops
from flydsl.expr.typing import Constexpr, T, as_ir_value
from flydsl.expr.typing import Vector as Vec

from primus_turbo.common.flydsl.buffer_ops.buffer_ops import (
    buffer_load,
    buffer_store,
    create_buffer_resource_from_addr,
)

WAVE = 32
WMMA_K = 128  # K per WMMA = per scale word (4 E8M0 bytes)
C_PAD_B = 16  # bytes after every row of the epilogue's C staging
LDS_BYTES = 320 * 1024
CLUSTER_SYNC_REVS = 8  # a cluster barrier every this many pipeline revolutions keeps multicast partners close
_WG_BARRIER = -1


def _lds_load(bits: int):
    """``load(lds_base, byte_offset)``: ``bits`` (32 or 128) of LDS as int32 elements."""
    layout = fx.make_layout(bits // fx.Int32.width, 1)
    atom = fx.make_copy_atom(fx.UniversalCopy(bits), fx.Int32)
    ptr_ty = fx.PointerType.get(
        elem_ty=fx.Int32.ir_type, address_space=fx.AddressSpace.Shared, alignment=bits // 8
    )

    def load(lds_base_idx, byte_offset):
        addr_i32 = fx.Int32(lds_base_idx) + fx.Int32(byte_offset)
        rmem = fx.make_rmem_tensor(layout, fx.Int32)
        fx.copy_atom_call(atom, fx.Tensor(fx.make_view(fx.inttoptr(ptr_ty, addr_i32), layout)), rmem)
        return rmem.load()

    return load


def _tdm_group1(mask, tile0: int, tile1: int, dim0, dim1, stride, pad: int, early: bool = True):
    """GROUP1 of a 2-D TDM load of 1-byte elements, inner dim0 (``tile0`` bytes per row), outer dim1 (``tile1`` rows),
    the multicast early timeout on (``early``); ``pad`` bytes of LDS padding after every row; ``dim0`` / ``dim1`` are
    the (>= 0) extents from the descriptor's address, past which the load zero-fills."""
    cfg = (1 << 21) if early else 0
    if pad:
        cfg |= (1 << 20) | (((tile0 // 4).bit_length() - 2) << 22) | ((pad // 4 - 1) << 25)
    return [
        fx.Int32(cfg) | (fx.Int32(mask) & 0xFFFF),
        (dim0 & 0xFFFF) << 16,
        ((dim0 >> 16) & 0xFFFF) | ((dim1 & 0xFFFF) << 16),
        ((dim1 >> 16) & 0xFFFF) | fx.Int32(tile0 << 16),
        fx.Int32(tile1),
        fx.Int32(stride),
        fx.Int32(0),
        fx.Int32(0),
    ]


@flyc.jit
def _launch_gemm_mxfp8(
    arg_c: fx.Pointer,
    arg_a: fx.Pointer,
    arg_b: fx.Pointer,
    arg_sa: fx.Pointer,
    arg_sb: fx.Pointer,
    arg_g0: fx.Pointer,
    arg_g1: fx.Pointer,
    i32_m: fx.Int32,
    i32_n: fx.Int32,
    i32_k: fx.Int32,
    i32_lda: fx.Int32,
    i32_ldb: fx.Int32,
    i32_ldc: fx.Int32,
    i32_ldsa: fx.Int32,
    i32_ldsb: fx.Int32,
    stream: fx.Stream,
    tile_m: Constexpr[int],
    tile_n: Constexpr[int],
    num_buffers: Constexpr[int],
    kpair: Constexpr[int],
    cluster_m: Constexpr[int],
    cluster_n: Constexpr[int],
    k_tail: Constexpr[bool],
    out_f32: Constexpr[bool],
    beta1: Constexpr[bool],
    c_early: Constexpr[bool],
    persist: Constexpr[bool],
    n_cus: Constexpr[int],
    device: Constexpr[
        int
    ],  # not read: a compiled launcher runs on one GPU only, so each GPU compiles its own
    # beta = 1 through the fp32 staging (fp32 out, or bf16 without c_early): the old C of this many store
    # iterations is loaded before their adds and stores. The loads and stores share one buffer, so the compiler
    # keeps them in program order; one at a time, every iteration waits a memory round trip.
    acc_batch: Constexpr[int] = 32,
):
    """``arg_g0`` / ``arg_g1``: unused, any valid pointer (they keep the kernel argument layout this kernel was tuned
    with). ``c_early`` (beta = 1 into bf16, kpair 2, whole N tiles): the old C tile comes into the free A + B slot during
    the last K step. ``persist`` (2 slots of kpair 2, bf16 staging): ``n_cus`` workgroups, each loading its next tile
    during the stores."""
    # tile_m: 2 waves of a multiple of 32 rows (one scale VGPR per 32 rows, quadrants of an even 16-row count);
    # tile_n: the epilogue's 16-byte chunks of a row must tile the 128 lanes
    assert tile_m % 64 == 0 and 64 <= tile_m <= 256 and tile_n in (128, 256)
    assert kpair in (1, 2) and num_buffers in (2, 3, 4)
    assert not c_early or (beta1 and not out_f32 and kpair == 2)
    assert not persist or (num_buffers == 2 and kpair == 2 and not out_f32 and (c_early or not beta1))
    NB, KPAIR = num_buffers, kpair
    SUPER_K = WMMA_K * KPAIR
    STG = 4 if out_f32 or (beta1 and not c_early) else 2  # bytes per staged output element
    OB = 4 if out_f32 else 2  # bytes per output element
    C_ROW_B = tile_n * STG + C_PAD_B
    # LDS plan: NB slots of A and B (16x16 blocks) and the two scale tiles; the epilogue stages C over
    # them. Slot j of A and B is one [B_j | A_j] block where a free slot must hold a whole bf16 C tile (rows padded
    # as staged), else aiter's order: all B slots (64 KiB aligned base), then all A slots.
    STAGE = (tile_m * SUPER_K, tile_n * SUPER_K, tile_m // 32 * SUPER_K, tile_n // 32 * SUPER_K)
    slot_major = c_early or persist
    # (slot-major: a slot of A + B also holds a whole staged bf16 C tile)
    PITCH = max(STAGE[0] + STAGE[1], tile_m * C_ROW_B if slot_major else 0)
    BASE = (STAGE[1] if slot_major else NB * STAGE[1], 0, NB * PITCH, NB * (PITCH + STAGE[2]))
    STAGE = (PITCH, PITCH, STAGE[2], STAGE[3]) if slot_major else STAGE
    ARENA = max(BASE[3] + NB * STAGE[3], tile_m * C_ROW_B)
    assert ARENA <= LDS_BYTES, f"t{tile_m}x{tile_n} nb{NB} kp{KPAIR} needs {ARENA} B of LDS"
    # c_pre (persistent c_early): the old C's first c_pre rows, as many as the LDS past the slots holds, come there
    # during the previous tile's epilogue (once its stores have read them); the last K step fetches only the rest
    # into the free slot
    PRE_BASE = (ARENA + 15) // 16 * 16
    c_pre = min((LDS_BYTES - PRE_BASE) // C_ROW_B // 16 * 16, tile_m // 2) if persist and c_early else 0
    if c_pre:
        ARENA = PRE_BASE + c_pre * C_ROW_B
    use_cluster = cluster_m * cluster_n > 1
    UNROLL = KPAIR * NB
    HALF_TAIL = KPAIR == 2 and k_tail  # a last K step of <= 128: half a slot, its second WMMA step skipped
    WM, WN = tile_m // 2, tile_n // 2  # 2x2 waves
    m_rep, n_rep = WM // 16, WN // 16
    half_m, half_n = m_rep // 2, n_rep // 2
    n_acc = m_rep * n_rep
    N_SA, N_SB = WM // 32, WN // 32  # scale VGPRs: one per 32 rows (ROW0 / ROW1 feed two WMMAs)
    BLOCK = 4 * WAVE
    # fragment geometry (16-row step, 16-byte K-chunk step) of aiter's 16x16 blocks, A's and B's (per 16 rows
    # [K/16][16 rows][16 B]: one TDM row of SUPER_K * 16 bytes per 16 rows)
    GEO = (SUPER_K * 16, 512)
    kname = (
        f"gemm_mxfp8_gfx1250_dense_t{tile_m}x{tile_n}_nb{NB}_kp{KPAIR}_c{cluster_m}x{cluster_n}"
        + ("_kt" if k_tail else "")
        + ("_f32" if out_f32 else "")
        + ("_acc" if beta1 else "")
        + ("_ce" if c_early else "")
        + ("_p" if persist else "")
    )

    @flyc.kernel(name=kname, known_block_size=[BLOCK, 1, 1])
    def kernel_gemm_mxfp8(
        arg_c: fx.Pointer,
        arg_a: fx.Pointer,
        arg_b: fx.Pointer,
        arg_sa: fx.Pointer,
        arg_sb: fx.Pointer,
        arg_g0: fx.Pointer,
        arg_g1: fx.Pointer,
        i32_m: fx.Int32,
        i32_n: fx.Int32,
        i32_k: fx.Int32,
        i32_lda: fx.Int32,
        i32_ldb: fx.Int32,
        i32_ldc: fx.Int32,
        i32_ldsa: fx.Int32,
        i32_ldsb: fx.Int32,
    ):
        tid = fx.Int32(fx.thread_idx.x)
        bid_x, bid_y, bid_z = fx.block_idx
        wave = rocdl.readfirstlane(T.i32, tid // WAVE)
        lane = tid % WAVE
        lane16, kgrp = lane % 16, lane // 16
        wave_m, wave_n = wave // 2, wave % 2
        zero = fx.Int32(0)
        k_m, k_n, k_ldc = i32_m, i32_n, i32_ldc

        def _addr_words(addr):  # the address words of a TDM descriptor: lo, hi | type
            return [fx.Int32(addr), fx.Int32(addr >> 32) | fx.Int32(-(1 << 31))]

        def _end_unless_lt(a, b):  # the workgroup ends here unless a < b (uniform values)
            asm = "s_cmp_lt_u32 $0, $1\n\ts_cbranch_scc1 1f\n\ts_endpgm\n\t1:"
            ops = [as_ir_value(a), as_ir_value(b)]
            _llvm.inline_asm(None, ops, asm, "s,s,~{scc},~{memory}", has_side_effects=True)

        if const_expr(not persist):
            blk_n = fx.Int32(bid_y) * tile_n
            blk_m = (fx.Int32(bid_z) * fx.Int32(fx.grid_dim.x) + fx.Int32(bid_x)) * tile_m
            supers = (i32_k + (SUPER_K - 1)) // SUPER_K
            # m_valid <= 0 for a workgroup past the edge
            dec = (blk_m, blk_m, i32_m - blk_m, blk_n, i32_n - blk_n, zero, zero, i32_k, supers)
        a_mask = b_mask = 0
        if const_expr(use_cluster):
            lx = fx.Int32(rocdl.cluster_workgroup_id_x())
            ly = fx.Int32(rocdl.cluster_workgroup_id_y())
            # flat id in the cluster = x + y * cluster_m; A is shared along y (same M tile), B along x
            a_mask = fx.Int32(sum(1 << (y * cluster_m) for y in range(cluster_n))) << lx
            b_mask = fx.Int32((1 << cluster_m) - 1) << (ly * cluster_m)

        arena = fx.SharedAllocator(static=False)
        arena.allocate(ARENA)
        base_ptr = arena.base_ptr
        lds0 = fx.Int32(fx.ptrtoint(base_ptr))

        # ---- per-wave TDM descriptor of a tile (wave 0: A, 1: B, 2: A scales, 3: B scales) ----
        def _owner(w, dec):
            """[addr lo, addr hi | type, LDS slot 0, slot step, K step, inner extent, GROUP1 words 0, 2 (dim1
            half), 3, 4, 5, and words 0, 3 of a half K step] of operand ``w`` of the tile ``dec``; the K step and
            inner extent are in the operand's bytes."""
            a_row0, _, m_valid, blk_n, n_valid, _, k0, klen, _ = dec
            rows_valid, blk = (m_valid, a_row0) if w % 2 == 0 else (n_valid, blk_n)
            rows = tile_m if w % 2 == 0 else tile_n
            ld, ptr, mask = (
                (i32_lda, arg_a, a_mask),
                (i32_ldb, arg_b, b_mask),
                (i32_ldsa, arg_sa, a_mask),
                (i32_ldsb, arg_sb, b_mask),
            )[w]
            eoff = fx.Int64(0)
            if const_expr(w < 2):  # [R/16][K * 16]: one TDM row per 16 rows
                rows, row0, rows_valid = rows // 16, blk // 16, (rows_valid + 15) // 16
                inner = step = SUPER_K * 16
                total, kb, ld = klen * 16, k0 * 16, ld * 16
            else:  # [R/32][K/128][32][4]
                rows, inner = rows // 32, SUPER_K
                step, total, row0 = SUPER_K, (klen + 127) // 128 * 128, blk // 32
                rows_valid, kb = (rows_valid + 31) // 32, k0
            ext1 = (rows_valid > zero).select(rows_valid, zero)
            addr = fx.Int64(fx.ptrtoint(ptr)) + eoff + fx.Int64(row0) * fx.Int64(ld) + fx.Int64(kb)
            g1 = _tdm_group1(mask, inner, rows, total, ext1, ld, 0)
            # a half K step (HALF_TAIL) of the scales: half the row, the rest of the LDS row skipped as padding, so
            # nothing past the data is addressed (the inner extent of a TDM load clamps the data, not the
            # addressing). The pad field holds at most 512 B, the interval 1 KiB: not A's and B's 2 KiB halves,
            # which load the whole step
            g1h = _tdm_group1(mask, inner // 2, rows, total, ext1, ld, inner // 2) if w > 1 else g1
            words = [*_addr_words(addr), lds0 + BASE[w], fx.Int32(STAGE[w]), fx.Int32(step), total]
            return words + [g1[0], g1[2] & fx.Int32(-65536), g1[3], g1[4], g1[5], g1h[0], g1h[3]]

        def _desc(dec):
            d = [zero] * 13
            if wave == 0:
                d = _owner(0, dec)
            elif wave == 1:
                d = _owner(1, dec)
            elif wave == 2:
                d = _owner(2, dec)
            else:
                d = _owner(3, dec)
            return d

        def _phys(slot, rot):
            """Physical slot of logical ``slot``: ``slot ^ rot``."""
            return fx.Int32(slot) ^ rot

        def _make_prepare(d, supers, rot):
            """The load of K offset ``delta`` (this wave's units, clamped to the last K step) into logical slot
            ``slot`` of a tile (descriptor words ``d``); slot j is physical slot ``_phys(j, rot)`` (persistent).
            c_early / persistent: loads past the last K step (re-loads of it) go into the last step's own slot (the
            same bytes), never into the free slot (the old C, or the next tile's first loads, go there)."""
            t_lo, t_hi, t_lds, t_lds_step, t_step, t_total = d[:6]
            t_g10, t_g12_hi, t_g13, t_g14, t_g15, t_g10h, t_g13h = d[6:13]
            last_delta = (supers - 1) * t_step
            last_slot = (supers - 1) % NB

            def _prepare(slot, delta):
                past = delta > last_delta
                a_lo, a_hi, total = t_lo, t_hi, t_total
                w0, w2, w3, w4, w5 = t_g10, t_g12_hi, t_g13, t_g14, t_g15
                delta = past.select(last_delta, delta)
                if const_expr(c_early or persist):
                    slot = past.select(last_slot, fx.Int32(slot))
                if const_expr(persist):
                    slot = _phys(slot, rot)
                lo, hi = tdm_ops.add_addr_with_carry(a_lo, a_hi, delta)
                g0 = Vec.from_elements(
                    [fx.Int32(1), t_lds + t_lds_step * slot, fx.Int32(lo), fx.Int32(hi)], fx.Int32
                )
                d0 = total - delta if const_expr(k_tail) else total
                d0 = (d0 > zero).select(d0, zero)
                if const_expr(HALF_TAIL):
                    half = d0 <= (t_step >> 1)
                    w0, w3 = half.select(t_g10h, t_g10), half.select(t_g13h, t_g13)
                g1 = Vec.from_elements(
                    [w0, (d0 & 0xFFFF) << 16, ((d0 >> 16) & 0xFFFF) | w2, w3, w4, w5, zero, zero],
                    fx.Int32,
                )
                return tdm_ops.TDMDescriptor2D(as_ir_value(g0), as_ir_value(g1))

            return _prepare, t_step, last_slot

        wmb, wnb = wave_m * WM, wave_n * WN
        lds_load_b32 = _lds_load(32)
        lds_load_b128 = _lds_load(128)

        # ---- fragment / scale read addresses per unrolled stage (displacements stay DS immediates) ----
        a_byte = (wmb // 16) * GEO[0] + kgrp * 256 + lane16 * 16
        b_byte = (wnb // 16) * GEO[0] + kgrp * 256 + lane16 * 16
        sa_byte, sb_byte = (wmb // 32) * SUPER_K + lane * 4, (wnb // 32) * SUPER_K + lane * 4
        # per operand (A, B, SA, SB): the lane's offset in a slot and the offset of a slot's second K step
        READS = ((a_byte, WMMA_K * 16), (b_byte, WMMA_K * 16), (sa_byte, WMMA_K), (sb_byte, WMMA_K))

        def _planar(off, lane_byte):
            # a pointer offset, not an integer add: LLVM keeps one base VGPR per stage and the fragment
            # displacements in the 16-bit DS offset instead of folding the stage base into every load
            base = fx.index_cast(T.index, fx.ptrtoint(fx.add_offset(base_ptr, off)))
            return base + fx.index_cast(T.index, lane_byte)

        def _stage_addrs(rot):
            """Per unrolled stage: the fragment / scale base addresses of A, B, SA, SB (physical slot: ``_phys``)."""
            addrs = ([], [], [], [])
            for st in range_constexpr(UNROLL):
                slot, par = st // KPAIR, st % KPAIR
                for w, (lb, po) in enumerate(READS):
                    if const_expr(persist):
                        addrs[w].append(_planar(BASE[w] + par * po, lb + _phys(slot, rot) * STAGE[w]))
                    else:
                        addrs[w].append(_planar(BASE[w] + slot * STAGE[w] + par * po, lb))
            return addrs

        def _join(v):  # four 4-dword loads -> one 16-dword fragment
            lo8 = list(range(8))
            return v[0].shuffle(v[1], lo8).shuffle(v[2].shuffle(v[3], lo8), list(range(16)))

        def _load_frag(addr, idx, disp=0):
            return _join(
                [Vec(lds_load_b128(addr, disp + idx * GEO[0] + GEO[1] * j)) for j in range_constexpr(4)]
            )

        def _rmem(n, v):
            t = fx.make_rmem_tensor(n, fx.Int32)
            t.store(v)
            return t

        # opsel: which half of its scale VGPR (ROW0 / ROW1) an operand's 16 rows use
        def _wmma(sel_n, sel_m):
            f8 = fx.Float8E4M3FN
            op = fx.rocdl.WMMAScale(16, 16, WMMA_K, f8, f8, fx.Float32, opsel_a=sel_n, opsel_b=sel_m)
            return fx.make_mma_atom(op)

        wmma = [[_wmma(sel_n, sel_m) for sel_m in range_constexpr(2)] for sel_n in range_constexpr(2)]
        c_frags = [fx.make_rmem_tensor(8, fx.Float32) for _ in range_constexpr(n_acc)]

        def _mma(wm, wn, act, wt, sa_k, sb_k):
            # WMMA "A" = the B fragment (N rows), "B" = the A fragment: each lane's 8 results are 8 consecutive N
            acc = c_frags[wm * n_rep + wn]
            fx.gemm(wmma[wn % 2][wm % 2], acc, wt, act, acc, scale_a=sb_k[wn // 2], scale_b=sa_k[wm // 2])

        seed_a = [fx.make_rmem_tensor(16, fx.Int32) for _ in range_constexpr(half_m)]
        seed_b = [fx.make_rmem_tensor(16, fx.Int32) for _ in range_constexpr(half_n)]
        seed_sa = [fx.make_rmem_tensor(1, fx.Int32) for _ in range_constexpr(N_SA)]
        seed_sb = [fx.make_rmem_tensor(1, fx.Int32) for _ in range_constexpr(N_SB)]

        def _chain(d, pos, t):
            d.setdefault(pos, []).append(t)

        # epilogue store geometry: lane tid stores 16-byte chunk tid % CH of rows tid // CH + i * RPI
        EPC = 16 // OB  # output elements per chunk
        CH = tile_n // EPC
        RPI = BLOCK // CH
        c16, r0 = tid % CH, tid // CH
        GRP = 65536 // (RPI * C_ROW_B)  # iterations per LDS base: displacements stay 16-bit DS offsets
        wave_id = [as_ir_value(rocdl.wave_id())]
        par = _llvm.inline_asm(T.i32, wave_id, "s_and_b32 $0, $1, 1", "=s,s,~{scc}", has_side_effects=True)
        wave_parity = fx.Int32(par)

        def _c_geo(dec):
            """(m_ext, n_ext, c_addr) of output tile ``dec``: rows / columns past M / N are dropped by the stores
            (and not read by the old-C loads)."""
            _, out_row0, m_valid, blk_n, n_valid, _, _, _, _ = dec
            m_ext = (m_valid < tile_m).select(m_valid, fx.Int32(tile_m))
            m_ext = (m_ext > zero).select(m_ext, zero)
            n_ext = (n_valid < tile_n).select(n_valid, fx.Int32(tile_n))
            c_addr = (
                fx.Int64(fx.ptrtoint(arg_c)) + (fx.Int64(out_row0) * fx.Int64(k_ldc) + fx.Int64(blk_n)) * OB
            )
            return m_ext, n_ext, c_addr

        def _load_c(lds, addr, rows, ext):
            """One TDM load of ``rows`` bf16 rows of the old C at ``addr`` (``ext`` of them inside out) into the LDS
            at ``lds``, padded to C_ROW_B like the staging."""
            row_b = tile_n * 2
            g0 = Vec.from_elements([fx.Int32(1), lds, *_addr_words(addr)], fx.Int32)
            g1 = Vec.from_elements(
                _tdm_group1(0, row_b, rows, fx.Int32(row_b), ext, i32_ldc * 2, C_PAD_B), fx.Int32
            )
            tdm_ops.tensor_load_2d(tdm_ops.TDMDescriptor2D(as_ir_value(g0), as_ir_value(g1)))

        def _c_pre_load(dec):
            """c_pre (wave 3): the first ``c_pre`` rows of tile ``dec``'s old C into their own LDS."""
            m_ext, _, c_addr = _c_geo(dec)
            _load_c(lds0 + PRE_BASE, c_addr, c_pre, m_ext)

        def _tile(dec, rot, nxt=None):
            """One output tile ``dec``: mainloop + epilogue. Persistent (``nxt`` = (next tile, whether there is
            one)): this tile's first two slots were loaded already (physical slot = logical ^ ``rot``), and the
            epilogue loads the next tile's while it stores; returns the next tile's ``rot``."""
            klen, supers = dec[7], dec[8]
            _prepare, t_step, last_slot = _make_prepare(_desc(dec), supers, rot)
            addr_a, addr_b, addr_sa, addr_sb = _stage_addrs(rot)
            for cf in c_frags:
                cf.store(Vec.filled(8, 0.0, fx.Float32))

            def _seed_thunks(stage, parity=0):
                """Producers of the next stage's scales and first-half fragments: (early, tail)."""

                def _scale(seed, addrs, i):  # one scale VGPR: the E8M0 bytes of 32 rows x 128 K, 4 per lane
                    def load():
                        seed[i].store(
                            Vec.from_elements([lds_load_b32(addrs[stage], i * SUPER_K)[0]], fx.Int32)
                        )

                    return load

                head = [_scale(seed_sa, addr_sa, i) for i in range_constexpr(N_SA)]
                head += [_scale(seed_sb, addr_sb, i) for i in range_constexpr(N_SB)]
                a_th = [
                    lambda i=i: seed_a[i].store(_load_frag(addr_a[stage], i)) for i in range_constexpr(half_m)
                ]
                b_th = [
                    lambda i=i: seed_b[i].store(_load_frag(addr_b[stage], i)) for i in range_constexpr(half_n)
                ]
                return (head + a_th, b_th) if parity == 0 else (head + b_th, a_th)

            def _stage(stage, future_delta, fence_out, has_next, parity=0, more=None):
                """One 128-wide K step: four quadrants of the wave tile, at most three fragment groups live; the
                second-half fragments of this step and the first half of the next are read in between the WMMAs.
                At a slot's last step the slot is refilled with the K offset ``future_delta`` (None: not).
                ``more`` (drain): whether a later step runs, else its slot fence and barrier are skipped."""
                next_stage, future_slot, boundary = (
                    (stage + 1) % UNROLL,
                    stage // KPAIR,
                    stage % KPAIR == KPAIR - 1,
                )
                sa_k = [seed_sa[i].load()[0] for i in range_constexpr(N_SA)]
                sb_k = [seed_sb[i].load()[0] for i in range_constexpr(N_SB)]
                a0, b0 = seed_a, seed_b
                rocdl.sched_barrier(0)
                refill = boundary and future_delta is not None
                prepared = _prepare(future_slot, future_delta) if const_expr(refill) else None
                n_slots = half_m * half_n
                nxt = {}

                def _quad(wm0, wn0, act, wt, produce, n_fast, pre=None):
                    if const_expr(pre is not None):
                        pre()
                    last = max(produce) if produce else -1
                    for pos in range_constexpr(len(act) * len(wt)):
                        i, j = (
                            (pos // len(wt), pos % len(wt)) if n_fast else (pos % len(act), pos // len(act))
                        )
                        _mma(wm0 + i, wn0 + j, act[i], wt[j], sa_k, sb_k)
                        if const_expr(pos in produce):
                            for thunk in produce[pos]:
                                thunk()
                        if const_expr(pos == last):
                            for _ in range_constexpr(2 * len(produce)):
                                rocdl.sched_mfma(1)
                                rocdl.sched_dsrd(4 // 2)
                            rocdl.sched_barrier(0)

                def _mk(kind, key):
                    n = half_m if kind == "a" else half_n
                    addr = addr_a[stage] if kind == "a" else addr_b[stage]
                    nxt[key] = [None] * n

                    def _go(i):
                        nxt[key][i] = _rmem(16, _load_frag(addr, n + i))

                    return {i: [lambda i=i: _go(i)] for i in range_constexpr(n)}

                def _sig():
                    rocdl.sched_barrier(0)
                    rocdl.s_wait_dscnt(0)
                    rocdl.sched_barrier(0)
                    if const_expr(boundary and has_next and more is None):
                        tdm_ops.tensor_wait(fence_out)
                        rocdl.s_barrier_signal(_WG_BARRIER)
                    elif const_expr(boundary and has_next):
                        if more:
                            tdm_ops.tensor_wait(fence_out)
                            rocdl.s_barrier_signal(_WG_BARRIER)
                    rocdl.sched_barrier(0)

                def _wait_refill():
                    if const_expr(boundary and has_next and more is None):
                        # (LLVM hoists the wait above the slack WMMAs)
                        rocdl.s_barrier_wait(_WG_BARRIER)
                        if const_expr(refill):
                            tdm_ops.tensor_load_2d(prepared)
                    elif const_expr(boundary and has_next):
                        if more:
                            rocdl.s_barrier_wait(_WG_BARRIER)
                    rocdl.sched_barrier(0)

                slack = max(1, n_slots // 4)
                early, tail = _seed_thunks(next_stage, parity) if const_expr(has_next) else ([], [])
                q2, q3 = {slack - 1: [_wait_refill]}, {}
                for i, t in enumerate(early):  # Q2 after the slack, then the front of Q3 ...
                    p = slack + i
                    if p < n_slots:
                        _chain(q2, p, t)
                    else:
                        _chain(q3, min(p - n_slots, n_slots - 1), t)
                for i, t in enumerate(tail):
                    # ... and the last fragment group's reuse slots at the end of Q3
                    _chain(q3, n_slots - len(tail) + i, t)

                def fence():
                    rocdl.sched_barrier(0)

                if const_expr(parity == 0):  # (A0,B0) -> (A0,B1) -> (A1,B1) -> (A1,B0)
                    _quad(0, 0, a0, b0, _mk("b", "b1"), False)
                    _quad(0, half_n, a0, nxt["b1"], _mk("a", "a1"), True, pre=fence)
                    _quad(half_m, half_n, nxt["a1"], nxt["b1"], q2, True, pre=_sig)
                    _quad(half_m, 0, nxt["a1"], b0, q3, True, pre=fence)
                else:  # (A0,B0) -> (A1,B0) -> (A1,B1) -> (A0,B1)
                    _quad(0, 0, a0, b0, _mk("a", "a1"), True)
                    _quad(half_m, 0, nxt["a1"], b0, _mk("b", "b1"), False, pre=fence)
                    _quad(half_m, half_n, nxt["a1"], nxt["b1"], q2, False, pre=_sig)
                    _quad(0, half_n, a0, nxt["b1"], q3, False, pre=fence)

            # the output tile: rows / columns past M / N dropped by the stores (and not read by the old-C load)
            m_ext, n_ext, c_addr = _c_geo(dec)
            free_slot = (last_slot + (NB - 1)) % NB  # c_early: the previous K step's slot (logical)
            if const_expr(persist):
                free_slot = free_slot ^ rot

            # ---- prologue: fill every slot (past the last K step: reload it), wait for slot 0, read its seeds ----
            if const_expr(not persist):  # (persistent: loaded by the previous tile's epilogue)
                if const_expr(use_cluster):
                    cluster.cluster_barrier()
                for i in range_constexpr(NB):
                    tdm_ops.tensor_load_2d(_prepare(i, fx.Int32(i) * t_step))
            if const_expr(c_pre):  # wave 3 has this tile's early old-C rows in flight after its slots
                if wave == 3:
                    tdm_ops.tensor_wait(NB)
                else:
                    tdm_ops.tensor_wait(NB - 1)
            else:
                tdm_ops.tensor_wait(NB - 1)
            gpu.barrier()
            for group in _seed_thunks(0):
                for thunk in group:
                    thunk()

            n_full = (supers + (NB - 1)) // NB - 1
            drain = supers - n_full * NB  # 1..NB slots left after the steady revolutions
            slot_delta = [fx.Int32(c + NB) * t_step for c in range_constexpr(NB)]
            n_drain = drain * KPAIR  # K steps of the drain (a half last step skips its second one)
            if const_expr(HALF_TAIL):
                n_drain = n_drain - (klen - (supers - 1) * SUPER_K <= SUPER_K // 2).select(fx.Int32(1), zero)

            def _run_steady(parity):
                for rev in range(n_full):
                    rev_delta = rev * NB * t_step
                    for g in range_constexpr(UNROLL):
                        delta = rev_delta + slot_delta[g // KPAIR]
                        _stage(g, delta, NB - 2, True, parity)
                    if const_expr(use_cluster):
                        if (rev % CLUSTER_SYNC_REVS) == (CLUSTER_SYNC_REVS - 1):
                            cluster.cluster_barrier()

            def _c_load():
                """c_early: the old C tile (bf16 rows padded to C_ROW_B) into the free slot (the previous K
                step's, never refilled: see ``_prepare``); waited for by the epilogue's tensor_wait(0)."""
                src, ext = c_addr, m_ext
                if const_expr(c_pre):  # (the early rows are in their own LDS)
                    src = c_addr + fx.Int64(c_pre) * fx.Int64(i32_ldc) * 2
                    ext = (m_ext > c_pre).select(m_ext - c_pre, zero)
                _load_c(lds0 + free_slot * PITCH + c_pre * C_ROW_B, src, tile_m - c_pre, ext)

            rot_n = rot
            if const_expr(persist):
                # the next tile: its first slot goes into the slot the epilogue does not stage in (c_early: the last
                # K step's, after the mainloop; else the free one, at the last K step's start), its second one into
                # the staging slot once the stores have read it
                nd, more_tiles = nxt
                last_phys = last_slot ^ rot
                rot_n = last_phys if const_expr(c_early) else last_phys ^ 1
                prep_n, t_step_n, _ = _make_prepare(_desc(nd), nd[8], rot_n)

            def _steady():
                # odd waves run the quadrants B-first: the two wave pairs read different fragment halves at a time
                if wave_parity == 0:
                    _run_steady(0)
                else:
                    _run_steady(1)
                rocdl.s_wait_dscnt(0)
                rocdl.sched_barrier(0)

            _steady()

            def _more(g):  # (drain) whether a K step runs after step g
                return (fx.Int32(g) < n_drain - 1) if const_expr(c_early or persist) else None

            def _drain():  # (no refills: the next tile's loads go out at the epilogue)
                for g in range_constexpr(UNROLL):
                    if g < n_drain:
                        if const_expr((c_early or persist) and g % KPAIR == 0):
                            # the last K step begins: the free slot is free
                            if fx.Int32(g) == (drain - 1) * KPAIR:
                                if const_expr(use_cluster):
                                    cluster.cluster_barrier()  # (in every partner: loads multicast into it)
                                if const_expr(c_early):
                                    if wave == 3:
                                        _c_load()
                                else:
                                    if more_tiles:
                                        tdm_ops.tensor_load_2d(prep_n(0, zero))
                        _stage(g, None, NB - 2 - g // KPAIR, g < UNROLL - 1, more=_more(g))

            _drain()

            # ---- epilogue: accumulators -> rows in LDS (bf16, or fp32 for fp32 out / beta = 1 without c_early)
            # -> 16-byte buffer stores; beta = 1: + the old C (c_early: from the free slot, added in registers and
            # staged in place; else read at the store's offset), rounded once; rows / columns past M / N dropped
            accs = [c_frags[i].load() for i in range_constexpr(n_acc)]
            rocdl.s_wait_dscnt(0)

            tdm_ops.tensor_wait(0)
            if const_expr(use_cluster):
                cluster.cluster_barrier()  # no multicast into this LDS is still in flight
            else:
                gpu.barrier()
            stg_off = zero
            if const_expr(c_early):  # staged in place over the old C
                stg_off = free_slot * PITCH
            if const_expr(persist):
                if const_expr(c_early):
                    if more_tiles:
                        tdm_ops.tensor_load_2d(prep_n(0, zero))
                else:
                    stg_off = last_phys * PITCH
            # c_pre: the early rows (wave row 0's first fragments) are read and staged in place in their own LDS
            pre_sel = (wave_m == 0).select(fx.Int32(PRE_BASE) - stg_off, zero) if const_expr(c_pre) else zero

            def _stage_full(acc_v):
                for wm in range_constexpr(m_rep):
                    sel = pre_sel if const_expr(wm * 16 < c_pre) else zero
                    for wn in range_constexpr(n_rep):
                        h = acc_v[wm * n_rep + wn]
                        row, col = wmb + wm * 16 + lane16, wnb + wn * 16 + kgrp * 8
                        if const_expr(c_early):
                            at = lds0 + stg_off + sel + (wmb + lane16) * C_ROW_B + (wnb + kgrp * 8) * 2
                            old = Vec(lds_load_b128(at, wm * 16 * C_ROW_B + wn * 32))
                            h = h + old.bitcast(fx.BFloat16).to(fx.Float32)
                        h = h if const_expr(STG == 4) else h.to(fx.BFloat16)
                        fx.ptr_store(h.bitcast(fx.Int8), base_ptr + stg_off + sel + row * C_ROW_B + col * STG)

            _stage_full(accs)
            gpu.barrier()
            ldc_b = i32_ldc * OB
            c_res = create_buffer_resource_from_addr(c_addr, num_records_bytes=m_ext * ldc_b)
            # one column per lane, so the column mask is folded into the lane's base (past num_records, and every
            # later row of it too: dropped)
            lane_b = (c16 * EPC < n_ext).select(r0 * ldc_b + c16 * 16, m_ext * ldc_b)
            step_b = RPI * ldc_b
            NPRE = c_pre // RPI  # store iterations of the early rows (read from their own LDS)
            N_IT = tile_m // RPI
            AB = acc_batch if const_expr(beta1 and STG == 4) else 1
            olds = {}
            for i in range_constexpr(N_IT):
                if const_expr(AB > 1 and i % AB == 0):
                    for j in range_constexpr(i, min(i + AB, N_IT)):
                        olds[j] = Vec(
                            buffer_load(c_res, (lane_b + step_b * j) // 4, vec_width=4, dtype=fx.Int32)
                        )
                ig = i if i < NPRE else i - NPRE
                if const_expr(ig % GRP == 0):
                    base = (PRE_BASE, zero) if const_expr(i < NPRE) else (0, stg_off)
                    rd = _planar(base[0] + i * RPI * C_ROW_B, base[1] + r0 * C_ROW_B + c16 * EPC * STG)
                off = lane_b + step_b * i
                if const_expr(STG == 2):
                    v = lds_load_b128(rd, (ig % GRP) * RPI * C_ROW_B)
                else:
                    acc_v = [
                        Vec(lds_load_b128(rd, (ig % GRP) * RPI * C_ROW_B + 16 * j))
                        for j in range_constexpr(STG // OB)
                    ]
                    acc_v = acc_v[0].shuffle(acc_v[1], list(range(8))) if const_expr(OB == 2) else acc_v[0]
                    acc_v = acc_v.bitcast(fx.Float32)
                    if const_expr(beta1):
                        old = (
                            olds[i]
                            if const_expr(AB > 1)
                            else Vec(buffer_load(c_res, off // 4, vec_width=4, dtype=fx.Int32))
                        )
                        acc_v = acc_v + (
                            old.bitcast(fx.BFloat16).to(fx.Float32)
                            if const_expr(OB == 2)
                            else old.bitcast(fx.Float32)
                        )
                    v = (acc_v.to(fx.BFloat16) if const_expr(OB == 2) else acc_v).bitcast(fx.Int32)
                buffer_store(v, c_res, off, offset_is_bytes=True)
            if const_expr(persist):
                rocdl.s_wait_dscnt(0)
                # the staging slot is read (in every workgroup of the cluster: the loads multicast into it)
                if const_expr(use_cluster):
                    cluster.cluster_barrier()
                else:
                    gpu.barrier()
                if more_tiles:
                    tdm_ops.tensor_load_2d(prep_n(1, t_step_n))
                    if const_expr(c_pre):  # (the stores have read this tile's early rows)
                        if wave == 3:
                            _c_pre_load(nd)
            return rot_n

        if const_expr(persist):
            # persistent: cluster c (a workgroup without one) runs cluster tiles c, c + NC, ...; its workgroup
            # (lx, ly) takes tile (xg * cluster_m + lx, yg * cluster_n + ly) of cluster tile (xg, yg)
            c_id, n_cl = fx.Int32(bid_x) // cluster_m, fx.Int32(fx.grid_dim.x) // cluster_m
            lxp, lyp = fx.Int32(bid_x) % cluster_m, fx.Int32(bid_y)
            # cluster tiles along M and N (the entry's cluster divides the tile counts)
            mtg = (k_m + (tile_m - 1)) // tile_m // cluster_m
            ntg = (k_n + (tile_n - 1)) // tile_n // cluster_n
            # chunks of 32 m tiles x all n groups (the grid's order), the last short
            n_tiles = mtg * ntg
            RX = max(1, 32 // cluster_m)
            full = mtg // RX * RX
            rem = mtg - full
            rem = (rem > zero).select(rem, fx.Int32(1))
            supers_d = (i32_k + (SUPER_K - 1)) // SUPER_K

            def _decode_lin(tau):
                head = tau < full * ntg
                tail = tau - full * ntg
                xg = head.select(tau // (RX * ntg) * RX + tau % RX, full + tail % rem)
                yg = head.select((tau // RX) % ntg, tail // rem)
                blk_m, blk_n = (xg * cluster_m + lxp) * tile_m, (yg * cluster_n + lyp) * tile_n
                return blk_m, blk_m, i32_m - blk_m, blk_n, i32_n - blk_n, zero, zero, i32_k, supers_d

            n_iter = (n_tiles - c_id + (n_cl - 1)) // n_cl
            # a cluster with no tile (uniform over it)
            _end_unless_lt(c_id, n_tiles)
            if const_expr(use_cluster):
                cluster.cluster_barrier()  # every partner resident before the first multicast
            d0 = _decode_lin(c_id)
            prep0, t_step0, _ = _make_prepare(_desc(d0), d0[8], zero)
            for i in range_constexpr(NB):
                tdm_ops.tensor_load_2d(prep0(i, fx.Int32(i) * t_step0))
            if const_expr(c_pre):
                if wave == 3:
                    _c_pre_load(d0)
            rot = zero
            for it in range(n_iter):
                tau = c_id + it * n_cl
                more_tiles = it + 1 < n_iter
                nxt_tau = more_tiles.select(tau + n_cl, tau)
                rot = _tile(_decode_lin(tau), rot, (_decode_lin(nxt_tau), more_tiles))
        else:
            _tile(dec, 0)

    # Launch: grid.x runs up to 32 M tiles (a power of two dividing them), grid.y the N tiles, grid.z the M chunks
    # (persistent: n_cus workgroups).
    gx = (i32_m + (tile_m - 1)) // tile_m
    gx = (gx + (cluster_m - 1)) // cluster_m * cluster_m
    gy = ((i32_n + (tile_n - 1)) // tile_n + (cluster_n - 1)) // cluster_n * cluster_n
    pow2 = gx & -gx
    capped = (pow2 < 32).select(pow2, fx.Int32(32))
    m_run = ((gx > 32) & (pow2 >= 8) & ((capped % cluster_m) == 0)).select(capped, gx)
    grid = (m_run, gy, gx // m_run)
    if const_expr(persist):  # n_cus workgroups in clusters along x, at most one cluster per tile
        n_cl = n_cus // (cluster_m * cluster_n)
        n_ct = gx // cluster_m * (gy // cluster_n)
        n_cl = (n_ct < n_cl).select(n_ct, fx.Int32(n_cl))
        grid = (n_cl * cluster_m, cluster_n, 1)
    attrs = {"rocdl.cluster_dims": f"{cluster_m},{cluster_n},1"} if use_cluster else {}
    kernel_gemm_mxfp8(
        arg_c,
        arg_a,
        arg_b,
        arg_sa,
        arg_sb,
        arg_g0,
        arg_g1,
        i32_m,
        i32_n,
        i32_k,
        i32_lda,
        i32_ldb,
        i32_ldc,
        i32_ldsa,
        i32_ldsb,
        value_attrs=attrs,
    ).launch(
        grid=grid,
        block=(BLOCK, 1, 1),
        stream=stream,
        cluster=(cluster_m, cluster_n, 1) if use_cluster else None,
    )


_launch_gemm_mxfp8.compile_hints["llvm_options"] = {
    "amdgpu-expert-scheduling-mode": True,
    "amdgpu-kernarg-preload": True,
    "amdgpu-kernarg-preload-count": 16,
}
