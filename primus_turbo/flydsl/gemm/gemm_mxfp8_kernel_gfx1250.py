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

"""MXFP8 NT GEMMs for gfx1250: one mainloop for three modes, fp32 accumulation, ``out`` bf16 or fp32, optionally
``out += result`` (beta = 1, rounded once).

* ``gemm_mxfp8_gfx1250``: dense ``out[M, N] (+)= (a * sa)[M, K] @ (b * sb)[N, K]^T``;
* ``grouped_gemm_mxfp8_gfx1250``: routed experts fwd / dgrad, ``out[offs[g] + i] = a[offs_pad[g] + i] @ b[g]^T``;
* ``grouped_gemm_mxfp8_variable_k_gfx1250``: routed experts wgrad, ``out[g] (+)= a[:, T_g] @ b[:, T_g]^T``.

Operands, in the layout the MX quantizers write: E4M3 ``a`` and ``b`` in 16x16 blocks ``[rows/16][K/16][16][16]``
(each 16x16 block's 256 bytes contiguous: a K step of 16 rows is one 2 KiB TDM row), one E8M0 scale byte per 32 K
packed ``[ceil(rows/32)][K/128][32][4]``; K is a multiple of 128 (the quantizers pad it). ``a``'s storage holds
whole 16-row blocks: rows past M in its last block feed only output rows past M, which are not stored. A half
last K step (kpair 2, K % 256 == 128) loads whole block rows of ``a`` and ``b``, 2048 B past their last one (the
TDM clamps the data, not the addressing). The quantizers allocate that slack; without it the entry points use
kpair 1, which has no partial step.

The mainloop is aiter's gfx1250 tile: 2x2 waves of up to 128x128, ``v_wmma_scale_f32_16x16x128_f8f6f4`` with one
scale VGPR feeding two WMMAs, ``num_buffers`` LDS slots of ``kpair`` 128-wide K steps filled by per-wave TDM
descriptors (wave 0: A, 1: B, 2: A scales, 3: B scales), a split signal / wait barrier per slot, cluster multicast
of the shared tiles. Added here: A in 16x16 blocks like B, mx32 scales, M / N / K tails by TDM out-of-bounds
zero fill (a half last K step loads half rows), an LDS-staged epilogue with 16-byte buffer stores, beta = 1 (the
old C fetched during the last K step where it fits), persistent workgroups and the grouped modes. A grouped-M
cluster along M whose m tiles straddle two experts (or the end) loads B per workgroup instead of multicasting it;
its dead workgroups run the K loop (the cluster barriers) and store nothing. The routed experts' tuned configs
(``gemm_mxfp8_gfx1250_configs``) add tile heights of 64-row multiples up to 384, a per-wave epilogue staging
(``epi_priv``) with a slot ring that keeps loading across tiles (``refill_next``), and scheduling variants
(``SCHED_*``), none of which changes what is computed.
"""

from __future__ import annotations

import flydsl.compiler as flyc
import flydsl.expr as fx
import torch
from flydsl._mlir import ir
from flydsl._mlir.dialects import arith as _arith
from flydsl._mlir.dialects import llvm as _llvm
from flydsl._mlir.dialects import rocdl as _rocdl
from flydsl.expr import const_expr, gpu, range_constexpr, rocdl
from flydsl.expr.arith import _to_raw as _raw
from flydsl.expr.rocdl import cluster, tdm_ops
from flydsl.expr.typing import Constexpr, T, as_ir_value
from flydsl.expr.typing import Vector as Vec

from primus_turbo.flydsl.gemm.gemm_mxfp8_gfx1250_configs import (
    DENSE,
    GROUPED_M,
    SCHED_ASYNC_STORES,
    SCHED_CARRY_DECODE,
    SCHED_DRAIN_NO_FENCE,
    SCHED_FIRST_STEP_SETS_C,
    SCHED_IDLE_DEAD_HALVES,
    SCHED_IDLE_DEAD_WAVES,
    SCHED_KEEP_STORE_REGS,
    SCHED_NT_STORES,
    SCHED_PROLOGUE_CLUSTER,
    SCHED_RING_NO_BARRIER,
    SCHED_RING_SYNC,
    SCHED_SPLIT_STEP,
    SCHED_STAGE_AHEAD,
    SCHED_STATIC_SLOTS,
    VARIABLE_K,
    MXGemmConfig,
    pick_config,
    pick_grouped_config,
)
from primus_turbo.flydsl.grouped_gemm.grouped_gemm_bf16_kernel_gfx1250 import _make_lds_copy_ops
from primus_turbo.flydsl.utils.buffer_ops import (
    buffer_load,
    buffer_store,
    create_buffer_resource_from_addr,
)
from primus_turbo.pytorch.core.utils import get_num_cus, is_gfx1250

WAVE = 32
WMMA_K = 128  # K per WMMA = per scale word (4 E8M0 bytes)
C_PAD_B = 16  # bytes after every row of the epilogue's C staging
LDS_BYTES = 320 * 1024
CLUSTER_SYNC_REVS = 8  # a cluster barrier every this many pipeline revolutions keeps multicast partners close
ON_RING = 1 << 8  # (refill_next) a flag above the slot rotation: the tile's first K steps came in on the ring
_WG_BARRIER = -1
_E8M0 = (torch.uint8, getattr(torch, "float8_e8m0fnu", torch.uint8))


def _tdm_group1(mask, tile0: int, tile1: int, dim0, dim1, stride, pad: int):
    """GROUP1 of a 2-D TDM load of 1-byte elements, inner dim0 (``tile0`` bytes per row), outer dim1 (``tile1`` rows),
    early timeout on; ``pad`` bytes of LDS padding after every row; ``dim0`` / ``dim1`` are the (>= 0) extents from
    the descriptor's address, past which the load zero-fills."""
    cfg = 1 << 21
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
    mode: Constexpr[int],
    n_groups: Constexpr[int],
    out_f32: Constexpr[bool],
    beta1: Constexpr[bool],
    c_early: Constexpr[bool],
    persist: Constexpr[bool],
    n_cus: Constexpr[int],
    epi_priv: Constexpr[bool],
    refill_next: Constexpr[bool],
    sched: Constexpr[int],
    # beta = 1 through the fp32 staging (fp32 out, or bf16 without c_early): the old C of this many store
    # iterations is loaded before their adds and stores. The loads and stores share one buffer, so the compiler
    # keeps them in program order; one at a time, every iteration waits a memory round trip.
    acc_batch: Constexpr[int] = 32,
):
    """``arg_g0`` / ``arg_g1``: grouped-M: the tight and the 32-padded row offsets of the experts (int64, G + 1);
    variable-K: the 128-padded token offsets (``arg_g0``). Unused in dense mode. ``c_early`` (beta = 1 into bf16,
    kpair 2, whole N tiles): the old C tile comes into the free A + B slot during the last K step. ``persist``
    (2 slots of kpair 2, bf16 staging, or ``epi_priv``): ``n_cus`` workgroups, each loading its next tile during the
    stores. ``epi_priv`` (persistent routed experts into bf16, kpair 1): every wave stages its C rows 16 at a time in
    private blocks past the slots and stores whole rows from there, so the next tile's loads go into the slots at the
    epilogue's start. ``refill_next`` (epi_priv): where a tile and the next have >= NB K steps each, the refills past
    the tile's last K step (its last revolution and its drain) load the next tile's first NB K steps into the slots
    they free. ``sched``: the ``SCHED_*`` bits (scheduling only: the same results)."""
    # tile_m: 2 waves of a multiple of 32 rows (one scale VGPR per 32 rows, quadrants of an even 16-row count);
    # tile_n: the epilogue's 16-byte chunks of a row must tile the 128 lanes
    assert tile_m % 64 == 0 and 64 <= tile_m <= 384 and tile_n in (128, 256)
    assert kpair in (1, 2) and num_buffers in (2, 3, 4)
    assert not c_early or (beta1 and not out_f32 and kpair == 2)
    assert (
        not persist
        or epi_priv
        or (num_buffers == 2 and kpair == 2 and not out_f32 and (c_early or not beta1))
    )
    assert not epi_priv or (
        persist
        and mode in (VARIABLE_K, GROUPED_M)
        and not beta1
        and not out_f32
        and kpair == 1
        and tile_n == 256
    )
    assert not refill_next or epi_priv
    assert not sched & SCHED_ASYNC_STORES or (epi_priv and mode == VARIABLE_K)
    assert not sched & SCHED_RING_NO_BARRIER or refill_next
    # the prologue's barrier fences the ring's loads that a drain without the fence leaves in flight
    assert not (sched & SCHED_DRAIN_NO_FENCE and sched & SCHED_RING_NO_BARRIER)
    G, NB, KPAIR = n_groups, num_buffers, kpair
    SUPER_K = WMMA_K * KPAIR
    STG = 4 if out_f32 or (beta1 and not c_early) else 2  # bytes per staged output element
    OB = 4 if out_f32 else 2  # bytes per output element
    C_ROW_B = tile_n * STG + C_PAD_B
    # LDS plan: NB slots of A and B (16x16 blocks) and the two scale tiles; the epilogue stages C over
    # them. Slot j of A and B is one [B_j | A_j] block where a free slot must hold a whole bf16 C tile (rows padded
    # as staged), else aiter's order: all B slots (64 KiB aligned base), then all A slots.
    STAGE = (tile_m * SUPER_K, tile_n * SUPER_K, tile_m // 32 * SUPER_K, tile_n // 32 * SUPER_K)
    slot_major = (c_early or persist) and not epi_priv
    # (slot-major: a slot of A + B also holds a whole staged bf16 C tile)
    PITCH = max(STAGE[0] + STAGE[1], tile_m * C_ROW_B if slot_major else 0)
    BASE = (STAGE[1] if slot_major else NB * STAGE[1], 0, NB * PITCH, NB * (PITCH + STAGE[2]))
    STAGE = (PITCH, PITCH, STAGE[2], STAGE[3]) if slot_major else STAGE
    ARENA = max(BASE[3] + NB * STAGE[3], tile_m * C_ROW_B)
    # epi_priv: each wave's C staging past the slots, in blocks of 16 rows of its tile_n // 2 bf16 columns
    C_BASE = (BASE[3] + NB * STAGE[3] + 15) // 16 * 16
    PRIV_ROW = tile_n + C_PAD_B
    PRIV_BLK = 16 * PRIV_ROW
    # two blocks a wave, alternating; with asynchronous stores as many as the LDS holds, one per 16 of its rows
    N_PRIV = (
        min(tile_m // 32, (LDS_BYTES - C_BASE) // (4 * PRIV_BLK))
        if epi_priv and sched & SCHED_ASYNC_STORES
        else 2
    )
    C_NT = 1 if sched & SCHED_NT_STORES else 0  # (epi_priv) the C stores' cache policy: TH_STORE_NT
    assert N_PRIV >= 2
    if epi_priv:
        ARENA = C_BASE + 4 * N_PRIV * PRIV_BLK
    assert ARENA <= LDS_BYTES, f"t{tile_m}x{tile_n} nb{NB} kp{KPAIR} needs {ARENA} B of LDS"
    # c_pre (persistent c_early): the old C's first c_pre rows, as many as the LDS past the slots holds, come there
    # during the previous tile's epilogue (once its stores have read them); the last K step fetches only the rest
    # into the free slot
    PRE_BASE = (ARENA + 15) // 16 * 16
    c_pre = min((LDS_BYTES - PRE_BASE) // C_ROW_B // 16 * 16, tile_m // 2) if persist and c_early else 0
    if c_pre:
        ARENA = PRE_BASE + c_pre * C_ROW_B
    # persistent grouped-M, G > 32, the split K step (short of registers): the expert table (5 lane values per 32
    # experts) parked in LDS between the tiles' decodes, a copy per wave, instead of in VGPRs across every K loop
    TAB_LDS = persist and mode == GROUPED_M and G > 32 and sched & SCHED_SPLIT_STEP
    TAB_WAVE = (G + 31) // 32 * 5 * WAVE * 4
    TAB_BASE = (ARENA + 15) // 16 * 16
    if TAB_LDS:
        ARENA = TAB_BASE + 4 * TAB_WAVE
        assert ARENA <= LDS_BYTES, (
            f"t{tile_m}x{tile_n} nb{NB} kp{KPAIR}: the expert table needs {ARENA} B of LDS"
        )
    use_cluster = cluster_m * cluster_n > 1
    UNROLL = KPAIR * NB
    HALF_TAIL = KPAIR == 2 and k_tail  # a last K step of <= 128: half a slot, its second WMMA step skipped
    WM, WN = tile_m // 2, tile_n // 2  # 2x2 waves
    m_rep, n_rep = WM // 16, WN // 16
    half_m, half_n = m_rep // 2, n_rep // 2
    # the split K step: the A groups (m_rep fragments: 3 / 3 / 4 at 160 rows a wave) against two B halves
    GA = (m_rep // 3, m_rep // 3, m_rep - 2 * (m_rep // 3)) if sched & SCHED_SPLIT_STEP else None
    n_acc = m_rep * n_rep
    N_SA, N_SB = WM // 32, WN // 32  # scale VGPRs: one per 32 rows (ROW0 / ROW1 feed two WMMAs)
    BLOCK = 4 * WAVE
    DS_PER_FRAG = 4  # ds_load_b128 per 16-dword fragment
    # fragment geometry (16-row step, 16-byte K-chunk step) of aiter's 16x16 blocks, A's and B's (per 16 rows
    # [K/16][16 rows][16 B]: one TDM row of SUPER_K * 16 bytes per 16 rows)
    GEO = (SUPER_K * 16, 512)
    kname = (
        f"gemm_mxfp8_gfx1250_{('dense', f'grouped{G}', f'vark{G}')[mode]}_t{tile_m}x{tile_n}_nb{NB}_kp{KPAIR}"
        f"_c{cluster_m}x{cluster_n}"
        + ("_kt" if k_tail else "")
        + ("_f32" if out_f32 else "")
        + ("_acc" if beta1 else "")
        + ("_ce" if c_early else "")
        + ("_p" if persist else "")
        + ("_ep" if epi_priv else "")
        + ("_rn" if refill_next else "")
        + (f"_x{sched}" if sched else "")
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

        def _table(arg):  # an offsets table (int64 [G + 1]) as a buffer resource
            return create_buffer_resource_from_addr(fx.Int64(fx.ptrtoint(arg)), num_records_bytes=8 * (G + 1))

        def _addr_words(addr):  # the address words of a TDM descriptor: lo, hi | type
            return [fx.Int32(addr), fx.Int32(addr >> 32) | fx.Int32(-(1 << 31))]

        def _end_unless_lt(a, b):  # the workgroup ends here unless a < b (uniform values)
            asm = "s_cmp_lt_u32 $0, $1\n\ts_cbranch_scc1 1f\n\ts_endpgm\n\t1:"
            ops = [as_ir_value(a), as_ir_value(b)]
            _llvm.inline_asm(None, ops, asm, "s,s,~{scc},~{memory}", has_side_effects=True)

        vk_tab = None
        if const_expr(mode == VARIABLE_K and G <= 32):
            # the experts' token offsets, lane e holding offs[e] / offs[e + 1] (read once; a tile then needs no load)
            rs_vk = _table(arg_g0)
            vk_tab = (
                fx.Int32(buffer_load(rs_vk, lane * 2, vec_width=1, dtype=T.i32)),
                fx.Int32(buffer_load(rs_vk, lane * 2 + 2, vec_width=1, dtype=T.i32)),
            )

        def _decode_vk(bx, by, e):
            """variable-K: output tile (bx, by) of expert e over its tokens [offs[e], offs[e + 1])."""
            blk_m, blk_n = bx * tile_m, by * tile_n
            if const_expr(vk_tab is not None):
                k0 = fx.Int32(rocdl.readlane(T.i32, vk_tab[0], e))
                klen = fx.Int32(rocdl.readlane(T.i32, vk_tab[1], e)) - k0
            else:
                o2 = Vec(buffer_load(_table(arg_g0), e * 2, vec_width=4, is_scalar=True))
                k0, klen = fx.Int32(o2[0]), fx.Int32(o2[2]) - fx.Int32(o2[0])
            supers = (klen + (SUPER_K - 1)) // SUPER_K
            # an empty expert: one zero-extent K step, from the operands' first column (offs[e] may be T, the end)
            k0 = (klen > zero).select(k0, zero)
            supers = (supers > zero).select(supers, fx.Int32(1))
            # (a_row0, out_row0, m_valid, blk_n, n_valid, expert, k0, klen, supers)
            return blk_m, blk_m, i32_m - blk_m, blk_n, i32_n - blk_n, e, k0, klen, supers

        def _gm_table():
            """grouped-M, once per workgroup: lane l of chunk c holds expert 32 c + l's first m tile (a DPP prefix sum
            of the tile counts ceil(len_g / tile_m)), tile count, rows and row offsets; and the number of m tiles."""
            rs0, rs1 = _table(arg_g0), _table(arg_g1)

            def _scan(v):  # inclusive prefix over the wave: row_shr within 16-lane rows, then row 0's total
                for k in (1, 2, 4, 8):
                    v = v + fx.Int32(_rocdl.update_dpp(T.i32, _raw(zero), _raw(v), 0x110 + k, 0xF, 0xF, True))
                return v + (lane >= 16).select(fx.Int32(rocdl.readlane(T.i32, v, 15)), zero)

            acc, chunks = zero, []
            for ch in range_constexpr((G + 31) // 32):
                g = lane + ch * 32
                o0 = fx.Int32(buffer_load(rs0, g * 2, vec_width=1, dtype=T.i32))  # low words (int64 tables)
                o1 = fx.Int32(buffer_load(rs0, g * 2 + 2, vec_width=1, dtype=T.i32))
                ln = (g < G).select(o1 - o0, zero)
                p0 = fx.Int32(buffer_load(rs1, g * 2, vec_width=1, dtype=T.i32))
                n_g = (ln + (tile_m - 1)) // tile_m
                incl = _scan(n_g)
                chunks.append((acc + incl - n_g, n_g, ln, p0, o0))
                acc = acc + fx.Int32(rocdl.readlane(T.i32, incl, 31))
            return chunks, acc

        def _decode_gm(tab, t, blk_n, pair=False):
            """grouped-M: m tile t of the experts' tiles in order; a tile past them is dead (no rows, no B). A ballot
            of the expert whose tiles hold t, its entries by readlane (no load). ``pair`` (cluster_m > 1): also
            whether the cluster's m tiles t - t % cluster_m ... all belong to t's expert (they share its B)."""
            chunks, acc = tab
            first, len_g, in0, out0, expert = zero, zero, zero, zero, zero
            for ch, (excl, n_g, ln, p0, o0) in enumerate(chunks):
                hit = fx.Int32(rocdl.ballot(T.i32, (t >= excl) & (t < excl + n_g)))
                src = fx.Int32(
                    _llvm.call_intrinsic(T.i32, "llvm.cttz.i32", [_raw(hit), _raw(fx.Boolean(False))], [], [])
                )
                found = hit != zero
                expert = found.select(src + ch * 32, expert)
                first = found.select(fx.Int32(rocdl.readlane(T.i32, excl, src)), first)
                len_g = found.select(fx.Int32(rocdl.readlane(T.i32, ln, src)), len_g)
                in0 = found.select(fx.Int32(rocdl.readlane(T.i32, p0, src)), in0)
                out0 = found.select(fx.Int32(rocdl.readlane(T.i32, o0, src)), out0)
            local = (t - first) * tile_m
            rows = len_g - local
            m_valid = (rows < tile_m).select(rows, fx.Int32(tile_m))
            m_valid = (t < acc).select(m_valid, zero)
            n_valid = (t < acc).select(i32_n - blk_n, zero)
            # (a dead tile of a live cluster runs the K steps too: the cluster barriers)
            supers = (i32_k + (SUPER_K - 1)) // SUPER_K
            dec = (in0 + local, out0 + local, m_valid, blk_n, n_valid, expert, zero, i32_k, supers)
            if const_expr(pair):
                t0 = t // cluster_m * cluster_m
                return dec, (t0 >= first) & ((t0 + (cluster_m - 1) - first) * tile_m < len_g)
            return dec

        if const_expr(mode == DENSE and not persist):
            blk_n = fx.Int32(bid_y) * tile_n
            blk_m = (fx.Int32(bid_z) * fx.Int32(fx.grid_dim.x) + fx.Int32(bid_x)) * tile_m
            supers = (i32_k + (SUPER_K - 1)) // SUPER_K
            # m_valid <= 0 for a workgroup past the edge
            dec = (blk_m, blk_m, i32_m - blk_m, blk_n, i32_n - blk_n, zero, zero, i32_k, supers)
        elif const_expr(mode == GROUPED_M and not persist):
            t = fx.Int32(bid_z) * fx.Int32(fx.grid_dim.x) + fx.Int32(bid_x)
            gm_tab = _gm_table()
            acc = gm_tab[1]
            if const_expr(cluster_m > 1):  # (consecutive m tiles: grid.x is a multiple of cluster_m)
                dec, gm_same = _decode_gm(gm_tab, t, fx.Int32(bid_y) * tile_n, pair=True)
                t_end = t // cluster_m * cluster_m
            else:
                dec, t_end = _decode_gm(gm_tab, t, fx.Int32(bid_y) * tile_n), t
            # a tile past the experts' (the grid is an upper bound) ends its workgroup here: uniform, and a cluster
            # (along N) shares the m tile, so whole clusters end (along M: when its first m tile is past them)
            _end_unless_lt(t_end, acc)
        elif const_expr(mode == VARIABLE_K and not persist):
            dec = _decode_vk(fx.Int32(bid_x), fx.Int32(bid_y), fx.Int32(bid_z))
        a_mask = b_mask = 0
        if const_expr(use_cluster):
            lx = fx.Int32(rocdl.cluster_workgroup_id_x())
            ly = fx.Int32(rocdl.cluster_workgroup_id_y())
            # flat id in the cluster = x + y * cluster_m; A is shared along y (same M tile), B along x
            a_mask = fx.Int32(sum(1 << (y * cluster_m) for y in range(cluster_n))) << lx
            b_mask = fx.Int32((1 << cluster_m) - 1) << (ly * cluster_m)
            # m tiles of two experts: B per workgroup (persistent: per tile, from the decode)
            if const_expr(mode == GROUPED_M and cluster_m > 1 and not persist):
                b_mask = gm_same.select(b_mask, zero)

        arena = fx.SharedAllocator(static=False)
        arena.allocate(ARENA)
        base_ptr = arena.base_ptr
        lds0 = fx.Int32(fx.ptrtoint(base_ptr))

        # ---- per-wave TDM descriptor of a tile (wave 0: A, 1: B, 2: A scales, 3: B scales) ----
        def _owner(w, dec):
            """[addr lo, addr hi | type, LDS slot 0, slot step, K step, inner extent, GROUP1 words 0, 2 (dim1
            half), 3, 4, 5, and words 0, 3 of a half K step] of operand ``w`` of the tile ``dec``; the K step and
            inner extent are in the operand's bytes."""
            a_row0, _, m_valid, blk_n, n_valid, expert, k0, klen, _ = dec[:9]
            rows_valid, blk = (m_valid, a_row0) if w % 2 == 0 else (n_valid, blk_n)
            rows = tile_m if w % 2 == 0 else tile_n
            ld, ptr, mask = (
                (i32_lda, arg_a, a_mask),
                (i32_ldb, arg_b, b_mask),
                (i32_ldsa, arg_sa, a_mask),
                (i32_ldsb, arg_sb, b_mask),
            )[w]
            # persistent grouped-M cluster: B multicast only where the cluster's m tiles share an expert
            if const_expr(len(dec) > 9 and w % 2 == 1):
                mask = dec[9].select(mask, zero)
            pad = 0
            eoff = fx.Int64(0)
            if const_expr(mode == GROUPED_M and w % 2 == 1):  # b [G, N, K], its scales [G, N / 32, ...]
                eoff = fx.Int64(expert) * fx.Int64(i32_n // (32 if w == 3 else 1)) * fx.Int64(ld)
            if const_expr(w < 2):  # [R/16][K * 16]: one TDM row per 16 rows
                rows, row0, rows_valid = rows // 16, blk // 16, (rows_valid + 15) // 16
                inner = step = SUPER_K * 16
                total, kb, ld = klen * 16, k0 * 16, ld * 16
            else:  # [R/32][K/128][32][4] (variable-K token offsets are multiples of 128)
                rows, inner = rows // 32, SUPER_K
                step, total, row0 = SUPER_K, (klen + 127) // 128 * 128, blk // 32
                rows_valid, kb = (rows_valid + 31) // 32, k0
            ext1 = (rows_valid > zero).select(rows_valid, zero)
            addr = fx.Int64(fx.ptrtoint(ptr)) + eoff + fx.Int64(row0) * fx.Int64(ld) + fx.Int64(kb)
            g1 = _tdm_group1(mask, inner, rows, total, ext1, ld, pad)
            # a half K step (HALF_TAIL) of the scales: half the row, the rest of the LDS row skipped as padding, so
            # nothing past the data is addressed (the inner extent of a TDM load clamps the data, not the
            # addressing). The pad field holds at most 512 B, the interval 1 KiB: not A's and B's 2 KiB halves,
            # which load the whole step
            g1h = _tdm_group1(mask, inner // 2, rows, total, ext1, ld, pad + inner // 2) if w > 1 else g1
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
            """Physical slot of logical ``slot``: ``slot ^ rot``; epi_priv: the ring's ``(slot + rot) % NB``."""
            if const_expr(not epi_priv):
                return fx.Int32(slot) ^ rot
            s = fx.Int32(slot) + rot
            if const_expr(NB & (NB - 1) == 0):
                return s & (NB - 1)
            return (s >= NB).select(s - NB, s)

        def _make_prepare(d, supers, rot, nxt=None):
            """The load of K offset ``delta`` (this wave's units, clamped to the last K step) into logical slot
            ``slot`` of a tile (descriptor words ``d``); slot j is physical slot ``_phys(j, rot)`` (persistent).
            c_early / persistent: loads past the last K step (re-loads of it) go into the last step's own slot (the
            same bytes), never into the free slot (the old C, or the next tile's first loads, go there).
            ``nxt`` (refill_next): (the next tile's descriptor words, whether its first K steps load on the ring)."""
            t_lo, t_hi, t_lds, t_lds_step, t_step, t_total = d[:6]
            t_g10, t_g12_hi, t_g13, t_g14, t_g15, t_g10h, t_g13h = d[6:]
            last_delta = (supers - 1) * t_step
            last_slot = (supers - 1) % NB

            def _prepare(slot, delta):
                past = delta > last_delta
                a_lo, a_hi, total = t_lo, t_hi, t_total
                w0, w2, w3, w4, w5 = t_g10, t_g12_hi, t_g13, t_g14, t_g15
                if const_expr(nxt is not None):
                    # refill_next: past the last K step, the next tile's K step (delta - supers steps) into this slot
                    d_n, to_next = nxt
                    jn = past & to_next
                    delta_n = delta - supers * t_step
                    slot = jn.select(fx.Int32(slot), past.select(last_slot, fx.Int32(slot)))
                    delta = jn.select(delta_n, past.select(last_delta, delta))
                    a_lo, a_hi, total = (
                        jn.select(d_n[0], t_lo),
                        jn.select(d_n[1], t_hi),
                        jn.select(d_n[5], t_total),
                    )
                    w0, w2, w3, w4, w5 = [
                        jn.select(d_n[6 + i], v) for i, v in enumerate((w0, w2, w3, w4, w5))
                    ]
                else:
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
        lds_load_b32, _ = _make_lds_copy_ops(32)
        lds_load_b128, _ = _make_lds_copy_ops(128)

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
                    if const_expr(
                        persist and not (sched & SCHED_STATIC_SLOTS and epi_priv and not refill_next)
                    ):
                        addrs[w].append(_planar(BASE[w] + par * po, lb + _phys(slot, rot) * STAGE[w]))
                    else:
                        addrs[w].append(_planar(BASE[w] + slot * STAGE[w] + par * po, lb))
            return addrs

        def _join(v):  # four 4-dword loads -> one 16-dword fragment
            lo8 = list(range(8))
            return v[0].shuffle(v[1], lo8).shuffle(v[2].shuffle(v[3], lo8), list(range(16)))

        def _load_frag(addr, idx):
            return _join([Vec(lds_load_b128(addr, idx * GEO[0] + GEO[1] * j)) for j in range_constexpr(4)])

        def _rmem(n, v):
            t = fx.make_rmem_tensor(n, fx.Int32)
            t.store(v)
            return t

        def _wmma(sel_n, sel_m):  # opsel: which half of its scale VGPR (ROW0 / ROW1) an operand's 16 rows use
            f8 = fx.Float8E4M3FN
            op = fx.rocdl.WMMAScale(16, 16, WMMA_K, f8, f8, fx.Float32, opsel_a=sel_n, opsel_b=sel_m)
            return fx.make_mma_atom(op)

        wmma = [[_wmma(sel_n, sel_m) for sel_m in range_constexpr(2)] for sel_n in range_constexpr(2)]
        c_frags = [fx.make_rmem_tensor(8, fx.Float32) for _ in range_constexpr(n_acc)]

        c_zero = None
        if const_expr(sched & SCHED_FIRST_STEP_SETS_C):
            c_zero = fx.make_rmem_tensor(8, fx.Float32)
            c_zero.store(Vec.filled(8, 0.0, fx.Float32))

        def _mma(wm, wn, act, wt, sa_k, sb_k, c0=False):
            # WMMA "A" = the B fragment (N rows), "B" = the A fragment: each lane's 8 results are 8 consecutive N
            # (c0: the WMMA writes its accumulator, C = 0)
            acc = c_frags[wm * n_rep + wn]
            src = c_zero if const_expr(c0) else acc
            fx.gemm(wmma[wn % 2][wm % 2], acc, wt, act, src, scale_a=sb_k[wn // 2], scale_b=sa_k[wm // 2])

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
            _, out_row0, m_valid, blk_n, n_valid, expert, _, _, _ = dec[:9]
            m_ext = (m_valid < tile_m).select(m_valid, fx.Int32(tile_m))
            if const_expr(mode == GROUPED_M):  # rows past m_out: a bad offset table must not store there
                rows_left = i32_m - out_row0
                m_ext = (m_ext < rows_left).select(m_ext, rows_left)
            m_ext = (m_ext > zero).select(m_ext, zero)
            n_ext = (n_valid < tile_n).select(n_valid, fx.Int32(tile_n))
            c_addr = (
                fx.Int64(fx.ptrtoint(arg_c)) + (fx.Int64(out_row0) * fx.Int64(i32_ldc) + fx.Int64(blk_n)) * OB
            )
            if const_expr(mode == VARIABLE_K):  # out [G, M, ldc]
                c_addr = c_addr + fx.Int64(expert) * fx.Int64(i32_m) * fx.Int64(i32_ldc) * OB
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
            pnxt = None
            tn_prev = None
            if const_expr(sched & SCHED_RING_NO_BARRIER):
                # rot's ON_RING bit: this tile's first K steps came in on the ring
                tn_prev, rot = rot >> 8, rot & (ON_RING - 1)
            if const_expr(refill_next):  # (uniform over a cluster: its tiles are one expert's)
                nd, more_tiles = nxt
                to_next = more_tiles & (supers >= NB) & (nd[8] >= NB)
                d_next = _desc(nd)
                pnxt = (d_next, to_next)
            _prepare, t_step, last_slot = _make_prepare(_desc(dec), supers, rot, pnxt)
            addr_a, addr_b, addr_sa, addr_sb = _stage_addrs(rot)
            for cf in c_frags:
                cf.store(Vec.filled(8, 0.0, fx.Float32))

            def _seed_thunks(stage, parity=0):
                """Producers of the next stage's scales and first-half fragments: (early, tail)."""

                def _scale(seed, addr, i):  # one scale VGPR: the E8M0 bytes of 32 rows x 128 K, 4 per lane
                    def load():
                        seed[i].store(Vec.from_elements([lds_load_b32(addr, i * SUPER_K)[0]], fx.Int32))

                    return load

                head = [_scale(seed_sa, addr_sa[stage], i) for i in range_constexpr(N_SA)]
                head += [_scale(seed_sb, addr_sb[stage], i) for i in range_constexpr(N_SB)]
                a_th = [
                    (lambda i=i: seed_a[i].store(_load_frag(addr_a[stage], i)))
                    for i in range_constexpr(GA[0] if const_expr(GA is not None) else half_m)
                ]
                b_th = [
                    (lambda i=i: seed_b[i].store(_load_frag(addr_b[stage], i)))
                    for i in range_constexpr(half_n)
                ]
                return (head + a_th, b_th) if parity == 0 else (head + b_th, a_th)

            def _stage(
                stage,
                future_delta,
                fence_out,
                has_next,
                parity=0,
                more=None,
                half=False,
                fence_if=None,
                zero_c=False,
            ):
                """One 128-wide K step: four quadrants of the wave tile, at most three fragment groups live; the
                second-half fragments of this step and the first half of the next are read in between the WMMAs.
                At a slot's last step the slot is refilled with the K offset ``future_delta`` (None: not).
                ``more`` (drain): whether a later step runs, else its slot fence and barrier are skipped.
                ``half``: only the wave's first m half (SCHED_IDLE_DEAD_HALVES). ``fence_if`` (refill_next drain,
                SCHED_DRAIN_NO_FENCE): whether the barrier also fences the loads of the next K step (False: never,
                the next tile's prologue does; None: always). ``zero_c``: the step's WMMAs write the accumulators
                (the tile's first K step, SCHED_FIRST_STEP_SETS_C)."""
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
                        _mma(wm0 + i, wn0 + j, act[i], wt[j], sa_k, sb_k, zero_c)
                        if const_expr(pos in produce):
                            for thunk in produce[pos]:
                                thunk()
                        if const_expr(pos == last):
                            for _ in range_constexpr(2 * len(produce)):
                                rocdl.sched_mfma(1)
                                rocdl.sched_dsrd(DS_PER_FRAG // 2)
                            rocdl.sched_barrier(0)

                def _mk(kind, key):
                    n = half_m if kind == "a" else half_n
                    addr = addr_a[stage] if kind == "a" else addr_b[stage]
                    nxt[key] = [None] * n

                    def _go(i):
                        nxt[key][i] = _rmem(16, _load_frag(addr, n + i))

                    return {i: [lambda i=i: _go(i)] for i in range_constexpr(n)}

                def _mk_rows(key, first, n):  # (the split step) A fragments first .. first + n into nxt[key]
                    nxt[key] = [None] * n

                    def _go(i):
                        nxt[key][i] = _rmem(16, _load_frag(addr_a[stage], first + i))

                    return {i: [lambda i=i: _go(i)] for i in range_constexpr(n)}

                def _sig():
                    rocdl.sched_barrier(0)
                    rocdl.s_wait_dscnt(0)
                    rocdl.sched_barrier(0)
                    if const_expr(boundary and has_next and more is None):
                        if const_expr(fence_if is None):
                            tdm_ops.tensor_wait(fence_out)
                        elif const_expr(fence_if is not False):
                            if fence_if:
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
                early, tail = (
                    _seed_thunks(next_stage, 0 if const_expr(GA is not None) else parity)
                    if const_expr(has_next)
                    else ([], [])
                )
                q2, q3 = {slack - 1: [_wait_refill]}, {}
                for i, t in enumerate(early):  # Q2 after the slack, then the front of Q3 ...
                    p = slack + i
                    if p < n_slots:
                        _chain(q2, p, t)
                    else:
                        _chain(q3, min(p - n_slots, n_slots - 1), t)
                for i, t in enumerate(tail):  # ... and the last fragment group's reuse slots at the end of Q3
                    _chain(q3, n_slots - len(tail) + i, t)

                def fence():
                    rocdl.sched_barrier(0)

                def _run_thunks(slots):  # (half) a skipped quadrant's reads and waits, in their order
                    for pos in sorted(slots):
                        for thunk in slots[pos]:
                            thunk()

                if const_expr(GA is not None):  # the split step: A0B0, A0B1, A1B1, A1B0, A2B0, A2B1
                    head = early[: N_SA + N_SB] if const_expr(has_next) else []
                    a_seed = early[N_SA + N_SB :] if const_expr(has_next) else []
                    a1o, a2o = GA[0], GA[0] + GA[1]
                    n4 = GA[2] * half_n
                    s4 = max(1, n4 // 4)
                    q3x, q4x, q5x = {}, {s4 - 1: [_wait_refill]}, {}
                    for i, t in enumerate(head):
                        _chain(q4x, min(s4 + 2 * len(a_seed) - 1 + i, n4 - 1), t)
                    for i, t in enumerate(a_seed):
                        _chain(q4x, min(s4 + 2 * i, n4 - 1), t)
                    for i, t in enumerate(tail):
                        _chain(q5x, min(2 * i, n4 - 1), t)
                    a0g = a0[: GA[0]]
                    _quad(0, 0, a0g, b0, _mk("b", "b1"), False)
                    _quad(0, half_n, a0g, nxt["b1"], _mk_rows("a1", a1o, GA[1]), True, pre=fence)
                    _quad(a1o, half_n, nxt["a1"], nxt["b1"], _mk_rows("a2", a2o, GA[2]), True, pre=fence)
                    _quad(a1o, 0, nxt["a1"], b0, q3x, True, pre=fence)
                    _quad(a2o, 0, nxt["a2"], b0, q4x, True, pre=_sig)
                    _quad(a2o, half_n, nxt["a2"], nxt["b1"], q5x, True, pre=fence)
                elif const_expr(half and parity == 0):  # (A0,B0) -> (A0,B1); A1's reads and WMMAs skipped
                    _quad(0, 0, a0, b0, _mk("b", "b1"), False)
                    _quad(0, half_n, a0, nxt["b1"], {}, True, pre=fence)
                    _sig()
                    _run_thunks(q2)
                    _run_thunks(q3)
                elif const_expr(half):  # (A0,B0) -> (A0,B1), B1 read during the first quadrant
                    _quad(0, 0, a0, b0, _mk("b", "b1"), True)
                    _sig()
                    _run_thunks(q2)
                    _quad(0, half_n, a0, nxt["b1"], q3, False, pre=fence)
                elif const_expr(parity == 0):  # (A0,B0) -> (A0,B1) -> (A1,B1) -> (A1,B0)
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
            if const_expr(sched & SCHED_RING_NO_BARRIER):
                if tn_prev == zero:  # (else the last drain stage's barrier came after these loads landed)
                    gpu.barrier()
            elif const_expr(sched & SCHED_PROLOGUE_CLUSTER and use_cluster):  # (the partners enter in step)
                cluster.cluster_barrier()
            else:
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

            def _run_steady(parity, half=False):
                for rev in range(n_full):
                    rev_delta = rev * NB * t_step
                    for g in range_constexpr(UNROLL):
                        delta = rev_delta + slot_delta[g // KPAIR]
                        _stage(g, delta, NB - 2, True, parity, half=half)
                    if const_expr(use_cluster):
                        if (rev % CLUSTER_SYNC_REVS) == (CLUSTER_SYNC_REVS - 1):
                            cluster.cluster_barrier()

            def _run_steady_idle():
                # a dead wave (SCHED_IDLE_DEAD_WAVES): _run_steady's loads, waits and barriers, nothing else
                for rev in range(n_full):
                    rev_delta = rev * NB * t_step
                    for g in range_constexpr(UNROLL):
                        if const_expr(g % KPAIR == KPAIR - 1):
                            prepared = _prepare(g // KPAIR, rev_delta + slot_delta[g // KPAIR])
                            tdm_ops.tensor_wait(NB - 2)
                            rocdl.s_barrier_signal(_WG_BARRIER)
                            rocdl.s_barrier_wait(_WG_BARRIER)
                            tdm_ops.tensor_load_2d(prepared)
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
                # epi_priv: every slot is free at the epilogue's start, the next tile starts at slot 0; with
                # refill_next (to_next) the ring turns on and the next tile starts where this one ends
                if const_expr(epi_priv):
                    rot_n = zero
                    if const_expr(refill_next):
                        rot_n = to_next.select((rot + supers) % NB, zero)
                        if const_expr(sched & SCHED_RING_NO_BARRIER):
                            rot_n = rot_n | to_next.select(fx.Int32(ON_RING), zero)
                prep_n, t_step_n, _ = _make_prepare(
                    d_next if const_expr(refill_next) else _desc(nd), nd[8], rot_n
                )

            def _steady():
                # odd waves run the quadrants B-first: the two wave pairs read different fragment halves at a time
                if const_expr(GA is not None):  # (the split step: one block order for every wave)
                    _run_steady(0)
                elif const_expr(sched & SCHED_IDLE_DEAD_WAVES):
                    if fx.Int32(wave_m * WM) < dec[2]:
                        if const_expr(sched & SCHED_IDLE_DEAD_HALVES):
                            if fx.Int32(wave_m * WM + WM // 2) < dec[2]:
                                if wave_parity == 0:
                                    _run_steady(0)
                                else:
                                    _run_steady(1)
                            else:
                                if wave_parity == 0:
                                    _run_steady(0, True)
                                else:
                                    _run_steady(1, True)
                        else:
                            if wave_parity == 0:
                                _run_steady(0)
                            else:
                                _run_steady(1)
                    else:
                        _run_steady_idle()
                else:
                    if wave_parity == 0:
                        _run_steady(0)
                    else:
                        _run_steady(1)
                rocdl.s_wait_dscnt(0)
                rocdl.sched_barrier(0)

            if const_expr(not (refill_next and sched & SCHED_FIRST_STEP_SETS_C)):
                _steady()

            def _more(g):  # (drain) whether a K step runs after step g
                return (fx.Int32(g) < n_drain - 1) if const_expr(c_early or persist) else None

            def _drain():  # (no refills: the next tile's loads go out at the epilogue)
                for g in range_constexpr(UNROLL):
                    if g < n_drain:
                        if const_expr((c_early or persist) and not epi_priv and g % KPAIR == 0):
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

            if const_expr(refill_next):

                def _in_step():
                    if const_expr(sched & SCHED_RING_SYNC and use_cluster):
                        cluster.cluster_barrier()  # the partners in step before the next tile's multicast loads

                # the drain refills too, NB - 1 loads in flight throughout: past the last K step the next tile's
                # (to_next), else a re-load of the last K step into its slot (the same bytes, landed before the
                # epilogue's loads go out)
                def _drain_step(g, zero_c=False):
                    fi = None
                    if const_expr(sched & SCHED_DRAIN_NO_FENCE):
                        # (a full drain's last step is the tile's last)
                        fi = False if const_expr(g == UNROLL - 1) else _more(g)
                    _stage(g, (n_full * NB + (g + NB)) * t_step, NB - 2, True, fence_if=fi, zero_c=zero_c)

                if const_expr(sched & SCHED_FIRST_STEP_SETS_C):
                    # a tile without steady revolutions starts with C = 0 in the drain's first step; the two whole
                    # drains merge at the epilogue, on the accumulators alone
                    if n_full > zero:
                        _steady()
                        _in_step()
                        for g in range_constexpr(UNROLL):
                            if g < n_drain:
                                _drain_step(g)
                    else:
                        rocdl.s_wait_dscnt(0)
                        rocdl.sched_barrier(0)
                        _in_step()
                        _drain_step(0, True)
                        for g in range_constexpr(1, UNROLL):
                            if g < n_drain:
                                _drain_step(g)
                else:
                    _in_step()
                    for g in range_constexpr(UNROLL):
                        if g < n_drain:
                            _drain_step(g)
            else:
                _drain()

            # ---- epilogue: accumulators -> rows in LDS (bf16, or fp32 for fp32 out / beta = 1 without c_early)
            # -> 16-byte buffer stores; beta = 1: + the old C (c_early: from the free slot, added in registers and
            # staged in place; else read at the store's offset), rounded once; rows / columns past M / N dropped
            accs = [c_frags[i].load() for i in range_constexpr(n_acc)]
            rocdl.s_wait_dscnt(0)
            if const_expr(epi_priv):
                # every load of this tile has landed and every partner has read its slots: the next tile's loads
                # go out, then each wave stages 16 rows at a time in its own block (two, alternating: a block is
                # rewritten after its reads, in order within the wave) and stores whole rows of 16-byte chunks
                def _loads_next():
                    tdm_ops.tensor_wait(0)
                    if const_expr(use_cluster):
                        cluster.cluster_barrier()
                    else:
                        gpu.barrier()
                    if more_tiles:
                        for i in range_constexpr(NB):
                            tdm_ops.tensor_load_2d(prep_n(i, fx.Int32(i) * t_step_n))

                if const_expr(refill_next):  # (the next tile's loads are in flight already where to_next)
                    if to_next.select(zero, fx.Int32(1)) != zero:
                        _loads_next()
                else:
                    _loads_next()
                ldc_b = i32_ldc * OB
                c_res = create_buffer_resource_from_addr(c_addr, num_records_bytes=m_ext * ldc_b)
                rr, cc = lane // 16, lane % 16  # read-back: chunk cc of the block's rows rr + 2 i
                col = wnb + cc * EPC
                lane_b = (col < n_ext).select((wmb + rr) * ldc_b + col * OB, m_ext * ldc_b)
                own = wave * (N_PRIV * PRIV_BLK)
                n_sync = m_rep - N_PRIV if const_expr(sched & SCHED_ASYNC_STORES) else m_rep
                if const_expr(sched & SCHED_ASYNC_STORES):
                    rocdl.s_wait_asynccnt(0)  # the previous tile's asynchronous stores have read the blocks
                held = []
                for wm in range_constexpr(n_sync):
                    blk = C_BASE + (wm % 2) * PRIV_BLK
                    for wn in range_constexpr(n_rep):
                        h = accs[wm * n_rep + wn].to(fx.BFloat16)
                        at = blk + lane16 * PRIV_ROW + (wn * 16 + kgrp * 8) * 2
                        fx.ptr_store(h.bitcast(fx.Int8), base_ptr + own + at)
                    rd = _planar(blk, own + rr * PRIV_ROW + cc * 16)
                    for i in range_constexpr(8):
                        v = lds_load_b128(rd, i * 2 * PRIV_ROW)
                        off = lane_b + (wm * 16 + 2 * i) * ldc_b
                        buffer_store(v, c_res, off, offset_is_bytes=True, cache_modifier=C_NT)
                        if const_expr(sched & SCHED_ASYNC_STORES and sched & SCHED_KEEP_STORE_REGS):
                            held += [v, off]
                if const_expr(sched & SCHED_ASYNC_STORES):
                    # the last row blocks, one block each (after the sync ones' reads: in order within the wave),
                    # written straight from the LDS (whole tiles: no row / column mask) by asynchronous stores,
                    # a wave-uniform base plus the lane's 32-bit offset; ASYNCcnt retires out of order, so the
                    # next epilogue drains them all before it stages again
                    c_uni = rocdl.readfirstlane(T.i64, c_addr)
                    # (lane_b is the plain offset on whole tiles; it and the LDS base are made per tile, from the
                    # lane id read here, so the store addresses are not hoisted out of the tile loop and spilled)
                    ln = fx.Int32(
                        _llvm.inline_asm(
                            T.i32, [], "v_mbcnt_lo_u32_b32 $0, -1, 0", "=v", has_side_effects=True
                        )
                    )
                    l_lane = lds0 + own + (ln >> 4) * PRIV_ROW + (ln & 15) * 16
                    ptr1, ptr3 = ir.Type.parse("!llvm.ptr<1>"), ir.Type.parse("!llvm.ptr<3>")

                    def _stage_blk(wm):
                        for wn in range_constexpr(n_rep):
                            h = accs[wm * n_rep + wn].to(fx.BFloat16)
                            at = (
                                C_BASE
                                + (wm - n_sync) * PRIV_BLK
                                + lane16 * PRIV_ROW
                                + (wn * 16 + kgrp * 8) * 2
                            )
                            fx.ptr_store(h.bitcast(fx.Int8), base_ptr + own + at)

                    def _issue_blk(wm):
                        for i in range_constexpr(8):
                            g_off = _arith.extui(T.i64, _raw(lane_b + (wm * 16 + 2 * i) * ldc_b))
                            gp = _llvm.inttoptr(ptr1, _arith.addi(_raw(c_uni), g_off))
                            lp = _llvm.inttoptr(
                                ptr3, _raw(l_lane + (C_BASE + (wm - n_sync) * PRIV_BLK + i * 2 * PRIV_ROW))
                            )
                            nt = {"aux": ir.IntegerAttr.get(T.i32, C_NT)} if const_expr(C_NT) else {}
                            _rocdl.global_store_async_from_lds_b128(gp, lp, 0, **nt)
                        rocdl.sched_barrier(0)

                    if const_expr(sched & SCHED_STAGE_AHEAD):
                        # each block's stores wait for its own staging only (dscnt retires in order)
                        _stage_blk(n_sync)
                        for wm in range_constexpr(n_sync + 1, m_rep):
                            _stage_blk(wm)
                            rocdl.s_wait_dscnt(n_rep)
                            _issue_blk(wm - 1)
                        rocdl.s_wait_dscnt(0)
                        _issue_blk(m_rep - 1)
                    else:
                        for wm in range_constexpr(n_sync, m_rep):
                            _stage_blk(wm)
                            # (the asynchronous stores read the LDS outside the DS order)
                            rocdl.s_wait_dscnt(0)
                            _issue_blk(wm)
                    # SCHED_KEEP_STORE_REGS: the sync stores' data and offsets stay allocated to here, so the staging
                    # above does not take their registers and wait (s_wait_xcnt) for those stores to be read out
                    for x in held:
                        _llvm.call_intrinsic(None, "llvm.fake.use", [_raw(x)], [], [])
                return rot_n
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
            for wm in range_constexpr(m_rep):
                sel = pre_sel if const_expr(wm * 16 < c_pre) else zero
                for wn in range_constexpr(n_rep):
                    h = accs[wm * n_rep + wn]
                    row, col = wmb + wm * 16 + lane16, wnb + wn * 16 + kgrp * 8
                    if const_expr(c_early):
                        at = lds0 + stg_off + sel + (wmb + lane16) * C_ROW_B + (wnb + kgrp * 8) * 2
                        old = Vec(lds_load_b128(at, wm * 16 * C_ROW_B + wn * 32))
                        h = h + old.bitcast(fx.BFloat16).to(fx.Float32)
                    h = h if const_expr(STG == 4) else h.to(fx.BFloat16)
                    fx.ptr_store(h.bitcast(fx.Int8), base_ptr + stg_off + sel + row * C_ROW_B + col * STG)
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
            tab_rd = _planar(TAB_BASE, wave * TAB_WAVE + lane * 4) if const_expr(TAB_LDS) else None

            def _tab_park(tab):
                if const_expr(not TAB_LDS):
                    return tab
                chunks, acc = tab
                for c, vals in enumerate(chunks):
                    for k, v in enumerate(vals):
                        at = TAB_BASE + (c * 5 + k) * WAVE * 4 + wave * TAB_WAVE + lane * 4
                        fx.ptr_store(Vec.from_elements([v], fx.Int32).bitcast(fx.Int8), base_ptr + at)
                return None, acc

            def _tab_load(tab):
                if const_expr(not TAB_LDS):
                    return tab
                chunks = [
                    tuple(
                        fx.Int32(lds_load_b32(tab_rd, (c * 5 + k) * WAVE * 4)[0]) for k in range_constexpr(5)
                    )
                    for c in range_constexpr((G + 31) // 32)
                ]
                return chunks, tab[1]

            # persistent: cluster c (a workgroup without one) runs cluster tiles c, c + NC, ...; its workgroup
            # (lx, ly) takes tile (xg * cluster_m + lx, yg * cluster_n + ly) of cluster tile (xg, yg)
            c_id, n_cl = fx.Int32(bid_x) // cluster_m, fx.Int32(fx.grid_dim.x) // cluster_m
            lxp, lyp = fx.Int32(bid_x) % cluster_m, fx.Int32(bid_y)
            # cluster tiles along M and N (the entry's cluster divides the tile counts)
            mtg = (i32_m + (tile_m - 1)) // tile_m // cluster_m
            ntg = (i32_n + (tile_n - 1)) // tile_n // cluster_n
            if const_expr(mode == VARIABLE_K):  # m tile fastest, then n tile, then expert
                n_tiles = mtg * ntg * G

                def _decode_lin(tau):
                    xg, yg = tau % mtg, (tau // mtg) % ntg
                    return _decode_vk(xg * cluster_m + lxp, yg * cluster_n + lyp, tau // (mtg * ntg))
            elif const_expr(mode == DENSE):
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
            elif const_expr(cluster_m == 1):  # GROUPED_M: the same order over the experts' m tiles
                gm_tab = _tab_park(_gm_table())
                n_m = gm_tab[1]
                n_tiles = n_m * ntg
                full = n_m // 32 * 32
                rem = n_m - full
                rem = (rem > zero).select(rem, fx.Int32(1))

                def _decode_lin(tau):
                    head = tau < full * ntg
                    tail = tau - full * ntg
                    t = head.select(tau // (32 * ntg) * 32 + tau % 32, full + tail % rem)
                    yg = head.select((tau // 32) % ntg, tail // rem)
                    return _decode_gm(_tab_load(gm_tab), t, (yg * cluster_n + lyp) * tile_n)
            else:  # GROUPED_M in clusters along M: cluster tiles of cluster_m consecutive m tiles, the same order
                # (a pair past the experts' last m tile: its dead workgroups run the K steps and store nothing); the
                # decode carries whether the cluster's m tiles share an expert (B multicast, else B per workgroup)
                gm_tab = _tab_park(_gm_table())
                n_mg = (gm_tab[1] + (cluster_m - 1)) // cluster_m
                n_tiles = n_mg * ntg
                RX = max(1, 32 // cluster_m)
                full = n_mg // RX * RX
                rem = n_mg - full
                rem = (rem > zero).select(rem, fx.Int32(1))

                def _decode_lin(tau):
                    head = tau < full * ntg
                    tail = tau - full * ntg
                    xg = head.select(tau // (RX * ntg) * RX + tau % RX, full + tail % rem)
                    yg = head.select((tau // RX) % ntg, tail // rem)
                    dec_t, same = _decode_gm(
                        _tab_load(gm_tab), xg * cluster_m + lxp, (yg * cluster_n + lyp) * tile_n, pair=True
                    )
                    return (*dec_t, same)

            n_iter = (n_tiles - c_id + (n_cl - 1)) // n_cl
            _end_unless_lt(c_id, n_tiles)  # a cluster with no tile (uniform over it)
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
            if const_expr(sched & SCHED_CARRY_DECODE):  # (the next tile's decode carried into its iteration)
                cur = d0
                for it in range(n_iter):
                    tau = c_id + it * n_cl
                    more_tiles = it + 1 < n_iter
                    nd = _decode_lin(more_tiles.select(tau + n_cl, tau))
                    rot = _tile(cur, rot, (nd, more_tiles))
                    cur = nd
            else:
                for it in range(n_iter):
                    tau = c_id + it * n_cl
                    more_tiles = it + 1 < n_iter
                    nxt_tau = more_tiles.select(tau + n_cl, tau)
                    rot = _tile(_decode_lin(tau), rot, (_decode_lin(nxt_tau), more_tiles))
            if const_expr(epi_priv and sched & SCHED_ASYNC_STORES):
                rocdl.s_wait_asynccnt(0)  # (the stores read this workgroup's LDS)
        else:
            _tile(dec, 0)

    # Launch: grid.x runs up to 32 M tiles (a power of two dividing them), grid.y the N tiles, grid.z the M chunks
    # (grouped-M: the m tiles of all experts, at most ceil(M / tile_m) + G; variable-K: grid.z = the expert;
    # persistent: n_cus workgroups).
    gx = (i32_m + (tile_m - 1)) // tile_m + (G if mode == GROUPED_M else 0)
    gx = (gx + (cluster_m - 1)) // cluster_m * cluster_m
    gy = ((i32_n + (tile_n - 1)) // tile_n + (cluster_n - 1)) // cluster_n * cluster_n
    pow2 = gx & -gx
    capped = (pow2 < 32).select(pow2, fx.Int32(32))
    m_run = ((gx > 32) & (pow2 >= 8) & ((capped % cluster_m) == 0)).select(capped, gx)
    grid = (m_run, gy, gx // m_run)
    if const_expr(mode == VARIABLE_K):
        grid = (gx, gy, G)
    if const_expr(persist):  # n_cus workgroups in clusters along x; variable-K: at most one cluster per tile
        n_cl = n_cus // (cluster_m * cluster_n)
        if const_expr(mode != GROUPED_M):
            n_ct = gx // cluster_m * (gy // cluster_n) * (G if mode == VARIABLE_K else 1)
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

_COMPILED: dict = {}  # constexprs -> compiled launcher
# Host plans: a call signature -> (launcher, its int arguments, constexprs, the bytes of storage after b the config
# relies on, out shape), made by the full path; a later call with the same signature only checks alignment, that
# slack and that a is on the current device, and launches. The signature has every other property the full path
# checks, each tensor's device included.
_PLANS: dict = {}
_MAX_PLANS = 4096
_WHO = ("gemm_mxfp8_gfx1250", "grouped_gemm_mxfp8_gfx1250", "grouped_gemm_mxfp8_variable_k_gfx1250")
_NAMES = ("a", "b", "a_scale", "b_scale", "out", "group_offs", "group_offs_padded")


def _divisor_cluster(tiles: int, c: int) -> int:
    """The largest power of two <= ``c`` that divides ``tiles``."""
    while tiles % c:
        c //= 2
    return c


def constexprs(mode, cfg, M, N, G, k_tail, out_f32, beta1) -> tuple:
    """The constexpr tail of ``_launch_gemm_mxfp8`` (the compiled-kernel key) of a call. A dense cluster shrinks to
    what the tile counts divide (a workgroup wholly past M or N must not sit in a multicast group); a grouped-M one
    keeps cluster_m (the kernel multicasts B where the m tiles share an expert; past the last m tile, persistent or
    not, its workgroups run the K steps and store nothing). beta = 1 into bf16 fetches the old C early
    (``c_early``) with kpair 2 and whole N tiles: the last K step leaves one A + B slot free, and it holds a C tile.
    A persistent config runs persistent for a bf16 out (beta = 1: with c_early); ``epi_priv`` (grouped-M /
    variable-K into bf16 without beta = 1) also allows 2 to 4 slots of kpair 1, else run non-persistent."""
    ok = ((2, 2), (2, 1), (3, 1), (4, 1)) if cfg.epi_priv else ((2, 2),)
    if cfg.persist and (cfg.num_buffers, cfg.kpair) not in ok:
        raise ValueError(
            f"persist=True needs num_buffers 2 and kpair 2 (epi_priv: or 2 to 4 slots of kpair 1), got {tuple(cfg)}"
        )
    if mode == GROUPED_M:
        cm = cfg.cluster_m
    else:
        cm = _divisor_cluster(-(-M // cfg.tile_m), cfg.cluster_m)
    cn = _divisor_cluster(-(-N // cfg.tile_n), cfg.cluster_n)
    c_early = bool(beta1 and not out_f32 and N % cfg.tile_n == 0 and cfg.kpair == 2)
    persist = bool(cfg.persist and not out_f32 and (c_early or not beta1))
    ep = bool(
        cfg.epi_priv
        and mode in (VARIABLE_K, GROUPED_M)
        and persist
        and not beta1
        and cfg.kpair == 1
        and cfg.tile_n == 256
    )
    if persist and (cfg.kpair == 1 or cfg.num_buffers != 2) and not ep:  # (else the staging is a slot)
        persist = False
    n_cus = get_num_cus() if persist else 0  # one workgroup per CU
    rn = bool(ep and cfg.refill_next)
    sched = int(cfg.sched)
    if sched & SCHED_ASYNC_STORES and not (
        ep and mode == VARIABLE_K and M % cfg.tile_m == 0 and N % cfg.tile_n == 0
    ):
        sched &= ~SCHED_ASYNC_STORES  # (the asynchronous stores have no row / column mask)
    return (
        *cfg[:4],
        cm,
        cn,
        bool(k_tail),
        mode,
        G,
        bool(out_f32),
        bool(beta1),
        c_early,
        persist,
        n_cus,
        ep,
        rn,
        sched,
    )


def _slack(t: torch.Tensor) -> int:
    """Bytes of ``t``'s storage after its last element."""
    end = t.storage_offset() + sum((n - 1) * st for n, st in zip(t.shape, t.stride())) + 1
    return t.untyped_storage().nbytes() - end * t.element_size()


def _a_slack(a) -> int:
    """Bytes of ``a``'s storage after its last 16-row block (its rows past M there included)."""
    return _slack(a) - (-a.shape[0] % 16) * a.shape[1]


def _tail_safe(cfg: MXGemmConfig, K: int, a, b) -> tuple:
    """(config, the bytes of storage it relies on after ``a``'s last block and after ``b``) for a K that may end in a
    half step (kpair 2, K % 256 == 128): the step loads half rows of the scales, but whole block rows of a and b,
    2048 B past their last one. Without that slack: the kpair-1 config (never persistent) and None."""
    if cfg.kpair == 1 or K % (2 * WMMA_K) == 0:
        return cfg, 0
    if min(_a_slack(a), _slack(b)) >= 16 * WMMA_K:
        return cfg, 16 * WMMA_K
    return cfg._replace(kpair=1, num_buffers=min(4, 2 * cfg.num_buffers), persist=False), None


def _sig(t):
    return t.shape, t.is_contiguous(), t.dtype, t.get_device()


def _plan_key(mode, a, sa, b, sb, out_dtype, out, accumulate, config, tabs, m_out):
    g0, g1 = tabs
    return (
        (mode, config, out_dtype, accumulate, m_out, a.get_device(), a.shape, a.stride(), a.dtype),
        (b.shape, b.is_contiguous(), b.dtype, b.get_device()),
        (sa.shape, sa.is_contiguous(), sa.dtype, sa.get_device()),
        (sb.shape, sb.is_contiguous(), sb.dtype, sb.get_device()),
        out is not None and (out.shape, out.stride(), out.dtype, out.get_device()),
        g0 is not None and _sig(g0),
        g1 is not None and _sig(g1),
    )


def _planned(key, a, sa, b, sb, out_dtype, out, tabs):
    """The call through the plan of its signature ``key``, or None: no plan, or a per-call condition the plan
    does not cover fails (the full path then decides)."""
    plan = _PLANS.get(key)
    if plan is None:
        return None
    g0, g1 = tabs
    cur = torch._C._cuda_getDevice()
    fn, ints, const, slack, shape = plan
    res = torch.empty(shape, dtype=out_dtype, device=a.device) if out is None else out
    o, pa, pb = res.data_ptr(), a.data_ptr(), b.data_ptr()
    # launched if out, a and b are 16-byte aligned, a (so every tensor: the key has their devices) is on the
    # current device, a's storage holds its last 16-row block, and a and b have the storage slack the plan's
    # config relies on (else the full path); an unused offset table: any valid pointer
    if (
        not (o | pa | pb) & 15
        and a.get_device() == cur
        and _a_slack(a) >= slack
        and not (slack and _slack(b) < slack)
    ):
        p0, p1 = o if g0 is None else g0.data_ptr(), o if g1 is None else g1.data_ptr()
        stream = torch._C._cuda_getCurrentRawStream(cur)  # (the raw handle: no Stream object per launch)
        fn(o, pa, pb, sa.data_ptr(), sb.data_ptr(), p0, p1, *ints, stream, *const)
        return res
    return None


def gemm_mxfp8_gfx1250_planned(a, a_scale, b, b_scale, out_dtype=torch.bfloat16, out=None, accumulate=False):
    """``gemm_mxfp8_gfx1250`` for a call whose signature already has a plan (an earlier call passed every check
    with it), else None without checking anything: lets a caller skip its own checks on the plan's calls."""
    key = _plan_key(DENSE, a, a_scale, b, b_scale, out_dtype, out, accumulate, None, (None, None), None)
    return _planned(key, a, a_scale, b, b_scale, out_dtype, out, (None, None))


def _gemm(mode, a, sa, b, sb, out_dtype, out, accumulate, config, tabs=(None, None), m_out=None):
    """The entry points' shared body: the plan of the call's signature where there is one, else every check, the
    config (``config`` or the static pick, made safe for the K tail), the compiled launcher of the call's
    constexprs and the plan for the next call. ``tabs``: the mode's two offset tables, ``m_out``: grouped-M's."""
    g0, g1 = tabs
    key = _plan_key(mode, a, sa, b, sb, out_dtype, out, accumulate, config, tabs, m_out)
    res = _planned(key, a, sa, b, sb, out_dtype, out, tabs)
    if res is not None:
        return res
    cur = torch._C._cuda_getDevice()
    who = _WHO[mode]
    if not is_gfx1250():
        raise RuntimeError(f"{who}: runs on gfx1250 only")
    tabs = [t for t in tabs if t is not None]
    G = tabs[0].numel() - 1 if tabs else 1
    grouped = mode == GROUPED_M
    if a.dim() != 2 or b.dim() != 2 + grouped or a.shape[1] != b.shape[-1] or (grouped and b.shape[0] != G):
        raise ValueError(
            f"{who}: a [rows, K] and b [{'G, ' * grouped}N, K], got {tuple(a.shape)}, {tuple(b.shape)}"
        )
    bad = any(t.dtype != torch.int64 or not t.is_contiguous() or t.numel() != G + 1 for t in tabs)
    if bad or G < 0 or len(tabs) != (0, 2, 1)[mode]:
        raise ValueError(f"{who}: group offsets must be contiguous int64 [G + 1]")
    K, N = a.shape[1], b.shape[-2]
    M = m_out if grouped else a.shape[0]
    shape = (G, M, N) if mode == VARIABLE_K else (M, N)
    if out_dtype not in (torch.bfloat16, torch.float32):
        raise NotImplementedError(f"{who}: out_dtype {out_dtype} (bf16 or fp32)")
    if out is None and accumulate:
        raise ValueError(f"{who}: accumulate=True needs out")
    if out is None:
        out = torch.empty(shape, dtype=out_dtype, device=a.device)
    elif out.dtype != out_dtype or tuple(out.shape) != shape:
        raise ValueError(f"{who}: out must be {out_dtype} {shape}, got {out.dtype} {tuple(out.shape)}")
    if out.numel() == 0:
        return out
    if K == 0:
        return out if accumulate else out.zero_()
    fp8 = torch.float8_e4m3fn
    if a.dtype != fp8 or b.dtype != fp8 or not a.is_contiguous() or not b.is_contiguous():
        raise ValueError(f"{who}: a / b must be float8_e4m3fn and dense (16x16 blocks)")
    if _a_slack(a) < 0:
        raise ValueError(
            f"{who}: a's storage must hold its last 16-row block ({-a.shape[0] % 16} rows past its {a.shape[0]})"
        )
    if K % WMMA_K or N % (32 if grouped else 16):
        raise ValueError(
            f"{who}: K ({K}) must be a multiple of 128 and N ({N}) of {32 if grouped else 16} (b in 16x16 blocks"
            f"{', scales per 32 rows of an expert' * grouped})"
        )
    want = ((-(-a.shape[0] // 32), K // WMMA_K, 32, 4), (*b.shape[:-2], -(-N // 32), K // WMMA_K, 32, 4))
    if (tuple(sa.shape), tuple(sb.shape)) != want or not (sa.is_contiguous() and sb.is_contiguous()):
        raise ValueError(
            f"{who}: scales must be packed and contiguous, {want[0]} and {want[1]}, got "
            f"{tuple(sa.shape)}, {tuple(sb.shape)}"
        )
    if sa.dtype not in _E8M0 or sb.dtype not in _E8M0:
        raise ValueError(f"{who}: scales must be E8M0 bytes, got {sa.dtype}, {sb.dtype}")
    ldc = out.stride(-2)
    if out.stride(-1) != 1 or ldc % 8 or ldc < N or (mode == VARIABLE_K and out.stride(0) != M * ldc):
        raise ValueError(
            f"{who}: the out row stride (>= N) must be a multiple of 8 (16-byte output rows); variable-K: "
            f"out [G, M, ldc] with expert stride M * ldc"
        )
    off = [
        f"{n} is on {t.device}" for n, t in zip(_NAMES, (a, b, sa, sb, out, *tabs)) if t.get_device() != cur
    ]
    if off:
        raise ValueError(f"{who}: every tensor must be on the current device cuda:{cur} ({', '.join(off)})")
    if (a.data_ptr() | b.data_ptr() | out.data_ptr()) % 16:
        raise ValueError(f"{who}: a, b and out must be 16-byte aligned")
    bf16 = out.dtype == torch.bfloat16
    cfg = config or (
        pick_config(M, N, K, accumulate and bf16)
        if mode == DENSE
        else pick_grouped_config(mode, N, K, bf16, M, G=G, beta1=accumulate)
    )
    # variable-K: any expert may have an odd count of 128 tokens
    cfg, slack = _tail_safe(cfg, WMMA_K if mode == VARIABLE_K else K, a, b)
    k_tail = mode == VARIABLE_K or K % (WMMA_K * cfg.kpair) != 0
    const = constexprs(mode, cfg, M, N, G, k_tail, not bf16, accumulate)
    ints = (M, N, K, K, K, ldc, K, K)  # (a's and b's rows and the scales' 32-row groups are K bytes apart)
    ptrs = [t.data_ptr() for t in (out, a, b, sa, sb, out if g0 is None else g0, out if g1 is None else g1)]
    fn = _COMPILED.get(const)
    if fn is not None:
        fn(*ptrs, *ints, torch._C._cuda_getCurrentRawStream(cur), *const)
    else:
        typed = [flyc.from_c_void_p(fx.Int8, p, assumed_align=16) for p in ptrs]
        # compiles and runs this call (None: compile only)
        fn = flyc.compile(_launch_gemm_mxfp8, *typed, *ints, torch.cuda.current_stream(), *const)
        if fn is None:
            return out
        _COMPILED[const] = fn
    if slack is not None:
        if len(_PLANS) >= _MAX_PLANS:
            _PLANS.clear()
        _PLANS[key] = (fn, ints, const, slack, shape)
    return out


def gemm_mxfp8_gfx1250(
    a: torch.Tensor,
    a_scale: torch.Tensor,
    b: torch.Tensor,
    b_scale: torch.Tensor,
    out_dtype: torch.dtype = torch.bfloat16,
    out: torch.Tensor | None = None,
    config: MXGemmConfig | None = None,
    accumulate: bool = False,
) -> torch.Tensor:
    """``out[M, N] (+)= (a * a_scale) @ (b * b_scale)^T`` with E4M3 ``a [M, K]`` and ``b [N, K]`` dense in the
    16x16 order ``[rows/16][K/16][16][16]`` (``a``'s storage holding its last, possibly partial, 16-row block) and
    E8M0 scales (uint8 or float8_e8m0fnu) packed ``[ceil(rows/32), K/128, 32, 4]``; K a multiple of 128, N of 16.
    ``out`` bf16 or fp32; ``accumulate``: ``out = round(out + fp32 result)``. ``config`` overrides the static
    per-shape pick."""
    return _gemm(DENSE, a, a_scale, b, b_scale, out_dtype, out, accumulate, config)


def grouped_gemm_mxfp8_gfx1250(
    a: torch.Tensor,
    a_scale: torch.Tensor,
    b: torch.Tensor,
    b_scale: torch.Tensor,
    group_offs: torch.Tensor,
    group_offs_padded: torch.Tensor,
    m_out: int,
    out_dtype: torch.dtype = torch.bfloat16,
    out: torch.Tensor | None = None,
    config: MXGemmConfig | None = None,
) -> torch.Tensor:
    """Routed experts fwd / dgrad: ``out[offs[g] + i] = a[offs_pad[g] + i] @ b[g]^T`` for ``i < offs[g + 1] -
    offs[g]``. ``a [M_pad, K]`` (16x16 blocks) holds each expert's rows from ``group_offs_padded[g]`` (int64
    [G + 1], multiples of 32: Turbo's rowwise-padded MX layout), ``b [G, N, K]`` (16x16 blocks per expert, N a
    multiple of 32), scales
    packed ``[ceil(M_pad/32), ..]`` / ``[G, N/32, ..]``, ``group_offs`` (int64 [G + 1]) the tight offsets of the
    ``m_out`` output rows. Device tables only: no host sync."""
    tabs = (group_offs, group_offs_padded)
    return _gemm(GROUPED_M, a, a_scale, b, b_scale, out_dtype, out, False, config, tabs, m_out)


def grouped_gemm_mxfp8_variable_k_gfx1250(
    a: torch.Tensor,
    a_scale: torch.Tensor,
    b: torch.Tensor,
    b_scale: torch.Tensor,
    group_offs: torch.Tensor,
    out_dtype: torch.dtype = torch.bfloat16,
    out: torch.Tensor | None = None,
    accumulate: bool = False,
    config: MXGemmConfig | None = None,
) -> torch.Tensor:
    """Routed experts wgrad: ``out[g] (+)= a[:, T_g] @ b[:, T_g]^T`` over expert g's tokens
    ``T_g = [group_offs[g], group_offs[g + 1])`` (int64 [G + 1], multiples of 128: the column copies' layout).
    ``a [M, T]`` (dY^T) and ``b [N, T]`` (X^T) in 16x16 blocks, scales packed ``[ceil(M/32), T/128, 32, 4]`` /
    ``[ceil(N/32), ..]``; ``out [G, M, N]`` bf16 or fp32, ``accumulate``: ``out[g] = round(out[g] + result)`` (the
    fused main_grad update; an empty expert leaves its slice unchanged, or zero without ``accumulate``)."""
    return _gemm(VARIABLE_K, a, a_scale, b, b_scale, out_dtype, out, accumulate, config, (group_offs, None))
