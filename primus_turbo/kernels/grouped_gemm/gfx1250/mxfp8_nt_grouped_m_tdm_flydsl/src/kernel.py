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

"""MXFP8 grouped-M GEMM mainloop for gfx1250, the routed experts' forward and input gradient: ``out[offs[g] + i] =
(a * sa)[offs_pad[g] + i] @ (b * sb)[g]^T``, fp32 accumulation, ``out`` bf16 or fp32.

The operand layout is the harness's (``grouped_gemm/_harness/grouped_gemm_mxfp8_blocked.py``): E4M3 in 16x16 blocks
``[rows/16][K/16][16][16]`` (each block's 256 bytes contiguous: a K step of 16 rows is one 2 KiB TDM row), one E8M0
scale byte per 32 K packed ``[ceil(rows/32)][K/128][32][4]``. Rows of ``a`` past an expert's last one feed only output
rows that are not stored. A half last K step (kpair 2, K % 256 == 128) loads whole block rows of ``a`` and ``b``, 2048 B
past their last one (the TDM clamps the data, not the addressing): ``entry.py`` runs it only where the storage holds
that slack, else kpair 1, which has no partial step.

The mainloop is aiter's gfx1250 tile: 2x2 waves of up to 128x128, ``v_wmma_scale_f32_16x16x128_f8f6f4`` with one
scale VGPR feeding two WMMAs, ``num_buffers`` LDS slots of ``kpair`` 128-wide K steps filled by per-wave TDM
descriptors (wave 0: A, 1: B, 2: A scales, 3: B scales), a split signal / wait barrier per slot, cluster multicast
of the shared tiles. Added here: A in 16x16 blocks like B, mx32 scales, M / N / K tails by TDM out-of-bounds
zero fill (a half last K step loads half rows), an LDS-staged epilogue with 16-byte buffer stores, persistent
workgroups and the experts: an m tile belongs to one expert, found by a ballot over a table of the experts' tile
counts. A cluster along M whose m tiles straddle two experts (or the end) loads B per workgroup instead of
multicasting it (``SCHED_B_SPANS``: multicasts it within each expert's run of them); its dead workgroups run the K
loop (the cluster barriers) and store nothing. The tuned configurations (``config.py``) add tile heights of 64-row
multiples up to 384, a 256x384 tile (2x2 waves of 128x192: its K step streams B in three groups past the two A
halves; persistent with ``SCHED_P384``), a per-wave epilogue staging (``epi_priv``) with a slot ring that keeps loading
across tiles (``refill_next``), and scheduling variants (``SCHED_*``), none of which changes what is computed.
"""

from __future__ import annotations

import flydsl.compiler as flyc
import flydsl.expr as fx
from flydsl._mlir.dialects import llvm as _llvm
from flydsl._mlir.dialects import rocdl as _rocdl
from flydsl.expr import const_expr, gpu, range_constexpr, rocdl
from flydsl.expr.arith import _to_raw as _raw
from flydsl.expr.rocdl import cluster, tdm_ops
from flydsl.expr.typing import Constexpr, T, as_ir_value
from flydsl.expr.typing import Vector as Vec

from primus_turbo.common.flydsl.buffer_ops.buffer_ops import (
    buffer_load,
    buffer_store,
    create_buffer_resource_from_addr,
)

from .config import (
    SCHED_B0_EARLY,
    SCHED_B384_EARLY_SIGNAL,
    SCHED_B_SPANS,
    SCHED_EPI_TDM,
    SCHED_EXPERT_GROUPS,
    SCHED_GRID_SPANS,
    SCHED_HALF_GRID,
    SCHED_HEAD_TIE,
    SCHED_IDLE_DEAD_HALVES,
    SCHED_IDLE_DEAD_WAVES,
    SCHED_MMA_REUSE,
    SCHED_N_FIRST,
    SCHED_NO_XDL_ARB_STALL,
    SCHED_NP_FIRST_SETS_C,
    SCHED_P384,
    SCHED_P384_FIRST_SETS_C,
    SCHED_P384_SNAKE,
    SCHED_PROLOGUE_CLUSTER,
    SCHED_RING_SYNC,
    SCHED_SB1_SEED,
    SCHED_SB_GROUPS,
    SCHED_SEAM_DECODE,
    SCHED_SEAM_PIPE,
    SCHED_SLOT3_EARLY,
    SCHED_SPLIT_STEP,
    SCHED_STATIC_SLOTS,
)

WAVE = 32
WMMA_K = 128  # K per WMMA = per scale word (4 E8M0 bytes)
C_PAD_B = 16  # bytes after every row of the epilogue's C staging
TDM_ROW_B = 128 * 2 + C_PAD_B  # (SCHED_EPI_TDM) a staged row of a 128-column block
LDS_BYTES = 320 * 1024
CLUSTER_SYNC_REVS = 8  # a cluster barrier every this many pipeline revolutions keeps multicast partners close
# 256 x 384 (the B-split step): WMMAs between the last read of a fragment's (a scale VGPR's) registers and the load
# into them; a load right after the WMMA that reads them waits for the whole matrix pipe
B384_DEFER = 3
B384_DEFER_S = 2
ON_RING = 1 << 8  # (refill_next) a flag above the slot rotation: the tile's first K steps came in on the ring
# (SCHED_P384) a persistent 256 x 384 workgroup's LDS: per operand (A, B, SA, SB) the offsets of its three slots. Below
# P384_TOP the next tile's first slot, its second slot's A and every scale slot, which stay live through the write-back;
# from P384_TOP the C staging in four rounds of one 32-row block a wave (round 0 over the second slot's B, rounds 1
# and 2 over the third slot's A and B)
P384_OFF = ((49152, 81920, 174080), (0, 122880, 206848), (114688, 115712, 116736), (117760, 119296, 120832))
# the waves' 16-byte stand-in loads where a tile has no write-back before it (the same TENSORcnt)
P384_DUMMY = 122368
P384_TOP = 122880
P384_ROW = 192 * 2 + 16  # a staged row of a wave's 192 columns
P384_PIECE = 32 * P384_ROW
_WG_BARRIER = -1


def _mma_reuse(on, pos, n_act, n_wt, n_fast):
    """(SCHED_MMA_REUSE) the hint of WMMA ``pos`` of a quadrant of ``n_act`` x ``n_wt`` WMMAs issued with the weight
    fragment running fastest (``n_fast``) or the activation fragment: 1 (matrix_a_reuse) when the quadrant's next WMMA
    reads the same weight fragment, 2 (matrix_b_reuse) the same activation fragment, else 0."""
    if not on or pos + 1 >= n_act * n_wt:
        return 0
    ij = [(p // n_wt, p % n_wt) if n_fast else (p % n_act, p // n_act) for p in (pos, pos + 1)]
    return 1 if ij[0][1] == ij[1][1] else 2 if ij[0][0] == ij[1][0] else 0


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


def _p384_bases(reach):
    """(SCHED_P384) per operand: each slot's (LDS base offset, displacement), the slots sharing a base where their reads
    (``reach[w]`` bytes past a slot's offset) stay within the 16-bit DS offset from it."""
    out = []
    for w, offs in enumerate(P384_OFF):
        row, cur = [], None
        for o in offs:
            if cur is None or o < cur or o - cur + reach[w] >= 65536:
                cur = o
            row.append((cur, o - cur))
        out.append(row)
    return out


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
    n_groups: Constexpr[int],
    out_f32: Constexpr[bool],
    persist: Constexpr[bool],
    n_cus: Constexpr[int],
    epi_priv: Constexpr[bool],
    refill_next: Constexpr[bool],
    sched: Constexpr[int],
    device: Constexpr[
        int
    ],  # not read: a compiled launcher runs on one GPU only, so each GPU compiles its own
):
    """``arg_g0`` / ``arg_g1``: the tight and the 32-padded row offsets of the experts (int64, G + 1). ``persist`` (2 slots of
    kpair 2 with bf16 staging, ``epi_priv`` or ``SCHED_P384``): ``n_cus`` workgroups, each loading its next tile during
    the stores. ``epi_priv`` (persistent, into bf16, kpair 1): every wave stages its C rows 16 at a time in private blocks
    past the slots and stores whole rows from there, so the next tile's loads go into the slots at the epilogue's start.
    ``refill_next`` (epi_priv): where a tile and the next have >= NB K steps each, the refills past the tile's last K
    step (its last revolution and its drain) load the next tile's first NB K steps into the slots they free.
    ``sched``: the ``SCHED_*`` bits (scheduling only: the same results)."""
    # tile_m: 2 waves of a multiple of 32 rows (one scale VGPR per 32 rows, quadrants of an even 16-row count);
    # tile_n: the epilogue's 16-byte chunks of a row must tile the 128 lanes (384: in three column blocks)
    assert tile_m % 64 == 0 and 64 <= tile_m <= 384 and tile_n in (128, 256, 384)
    # 256 x 384: the waves' 128 x 192 accumulators take 768 VGPRs, so the K step holds the two A halves and streams
    # B in three groups (the B-split step); 3 slots of kpair 1 fill 247.5 KiB of LDS
    P384 = bool(sched & SCHED_P384)
    PBASE = P384  # the 256 x 384 plan: three unevenly spaced slots, the C staging above them
    assert tile_n != 384 or (
        tile_m == 256
        and kpair == 1
        and num_buffers in (2, 3)
        and (not persist or PBASE)
        and not out_f32
        and not sched & (SCHED_SPLIT_STEP | SCHED_IDLE_DEAD_WAVES)
    )
    assert kpair in (1, 2) and num_buffers in (2, 3, 4)
    assert not persist or epi_priv or P384 or (num_buffers == 2 and kpair == 2 and not out_f32)
    # (the entry point runs it where K is a multiple of 3 K steps, at least 6: a tile's last three K steps are in slots
    # 0, 1, 2 and the next tile starts at slot 0)
    assert not P384 or (
        persist
        and tile_n == 384
        and num_buffers == 3
        and not epi_priv
        and not k_tail
        and n_groups <= 32
        and cluster_m > 1
    )
    assert not epi_priv or (persist and not out_f32 and kpair == 1 and tile_n == 256)
    assert not refill_next or epi_priv
    # (the entry point clears both where they do not apply; the remainder groups need the spans)
    assert not sched & (SCHED_B_SPANS | SCHED_EXPERT_GROUPS) or (
        (persist or sched & SCHED_GRID_SPANS) and cluster_m > 1 and cluster_m & (cluster_m - 1) == 0
    )
    assert not sched & SCHED_EXPERT_GROUPS or sched & SCHED_B_SPANS
    assert not sched & SCHED_GRID_SPANS or (not persist and sched & SCHED_B_SPANS)
    assert not sched & SCHED_N_FIRST or persist
    assert not sched & SCHED_EPI_TDM or (tile_n == 384 and not (persist or out_f32))
    assert not sched & SCHED_NP_FIRST_SETS_C or not (persist or sched & SCHED_IDLE_DEAD_WAVES)
    G, NB, KPAIR = n_groups, num_buffers, kpair
    SUPER_K = WMMA_K * KPAIR
    STG = 4 if out_f32 else 2  # bytes per staged output element
    OB = 4 if out_f32 else 2  # bytes per output element
    C_ROW_B = tile_n * STG + C_PAD_B
    # LDS plan: NB slots of A and B (16x16 blocks) and the two scale tiles; the epilogue stages C over
    # them. Slot j of A and B is one [B_j | A_j] block where a free slot must hold a whole bf16 C tile (rows padded
    # as staged), else aiter's order: all B slots (64 KiB aligned base), then all A slots.
    STAGE = (tile_m * SUPER_K, tile_n * SUPER_K, tile_m // 32 * SUPER_K, tile_n // 32 * SUPER_K)
    slot_major = persist and not epi_priv and not P384
    # (slot-major: a slot of A + B also holds a whole staged bf16 C tile)
    PITCH = max(STAGE[0] + STAGE[1], tile_m * C_ROW_B if slot_major else 0)
    BASE = (STAGE[1] if slot_major else NB * STAGE[1], 0, NB * PITCH, NB * (PITCH + STAGE[2]))
    STAGE = (PITCH, PITCH, STAGE[2], STAGE[3]) if slot_major else STAGE
    ARENA = max(BASE[3] + NB * STAGE[3], tile_m * C_ROW_B)
    # epi_priv: each wave's C staging past the slots, in blocks of 16 rows of its tile_n // 2 bf16 columns
    C_BASE = (BASE[3] + NB * STAGE[3] + 15) // 16 * 16
    PRIV_ROW = tile_n + C_PAD_B
    PRIV_BLK = 16 * PRIV_ROW
    if epi_priv:
        ARENA = C_BASE + 8 * PRIV_BLK
    if PBASE:
        assert STAGE == (32768, 49152, 1024, 1536)
        ARENA = LDS_BYTES
    assert ARENA <= LDS_BYTES, f"t{tile_m}x{tile_n} nb{NB} kp{KPAIR} needs {ARENA} B of LDS"
    # persistent grouped-M, G > 32, the split K step (short of registers): the expert table (5 lane values per 32
    # experts, SCHED_EXPERT_GROUPS 6) parked in LDS between the tiles' decodes, a copy per wave, instead of in VGPRs
    # across every K loop
    TAB_LDS = persist and G > 32 and sched & SCHED_SPLIT_STEP
    TAB_VALS = 6 if sched & SCHED_EXPERT_GROUPS else 5
    TAB_WAVE = (G + 31) // 32 * TAB_VALS * WAVE * 4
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
    # the B-split step (tile_n 384): the B groups (n_rep fragments: 4 / 4 / 4) against the two A halves
    GB = (n_rep // 3,) * 3 if tile_n == 384 else None
    # (SCHED_HALF_GRID) a tile of <= tile_m / 2 rows: the 4 waves in a row of 1 x 4, each the tile's first tile_m / 2
    # rows x tile_n / 4 columns (HM_REP x HN_REP fragments, H_SA + H_SB scale VGPRs), on the accumulators c_frags[: 48]
    HALF_GRID = bool(sched & SCHED_HALF_GRID)
    # (SCHED_SB_GROUPS, the B-split step) B1's / B2's scale VGPRs with that group's first fragment, the next step's
    # SB0 with B0's seed group (up to 4 B scale VGPRs live)
    SBG = bool(sched & SCHED_SB_GROUPS)
    assert not SBG or GB is not None
    # (SCHED_SB1_SEED, with SCHED_SB_GROUPS) B0's both scale VGPRs come with its seed group: the step reads neither
    SB1S = bool(sched & SCHED_SB1_SEED)
    assert not SB1S or SBG
    # B0's scale VGPRs in the seeds
    NSB0 = GB[0] // 2 if SB1S else (GB[0] // 2 - 1 if GB is not None else None)
    # (SCHED_P384's B-split step) the next step's B0 fragment 0 and B scale VGPR 0 read early in a revolution's
    # first steps; the slot-free signal 8 WMMAs ahead of the barrier wait, not 4; each quadrant's WMMAs snaking
    # through its A fragments
    B0_EARLY = bool(sched & SCHED_B0_EARLY)
    assert not B0_EARLY or (P384 and SBG)
    EARLY_SIG = bool(sched & SCHED_B384_EARLY_SIGNAL)
    SNAKE = bool(sched & SCHED_P384_SNAKE)
    assert not (EARLY_SIG or SNAKE) or (P384 and half_m == 4 and GB == (4, 4, 4))
    HEAD_TIE = bool(sched & SCHED_HEAD_TIE)
    RU = bool(sched & SCHED_MMA_REUSE)
    assert not SNAKE or RU
    # (SCHED_P384_FIRST_SETS_C) the steady loop's first revolution peeled, its first K step writing C
    PEEL = bool(sched & SCHED_P384_FIRST_SETS_C)
    S3E = bool(sched & SCHED_SLOT3_EARLY)
    assert not PEEL or (P384 and S3E)
    assert not (HEAD_TIE or S3E or sched & SCHED_SEAM_PIPE) or P384
    assert not sched & SCHED_SEAM_DECODE or (sched & SCHED_SEAM_PIPE and S3E)
    assert not HALF_GRID or (GB is not None and not persist)
    HM_REP, HN_REP = tile_m // 2 // 16, tile_n // 4 // 16
    H_SA, H_SB = tile_m // 2 // 32, tile_n // 4 // 32
    n_acc = m_rep * n_rep
    N_SA, N_SB = WM // 32, WN // 32  # scale VGPRs: one per 32 rows (ROW0 / ROW1 feed two WMMAs)
    BLOCK = 4 * WAVE
    DS_PER_FRAG = 4  # ds_load_b128 per 16-dword fragment
    # fragment geometry (16-row step, 16-byte K-chunk step) of aiter's 16x16 blocks, A's and B's (per 16 rows
    # [K/16][16 rows][16 B]: one TDM row of SUPER_K * 16 bytes per 16 rows)
    GEO = (SUPER_K * 16, 512)
    P384_BASES = (
        _p384_bases((m_rep * GEO[0], n_rep * GEO[0], N_SA * SUPER_K, N_SB * SUPER_K)) if PBASE else None
    )
    kname = (
        f"gemm_mxfp8_gfx1250_grouped{G}_t{tile_m}x{tile_n}_nb{NB}_kp{KPAIR}"
        f"_c{cluster_m}x{cluster_n}"
        + ("_kt" if k_tail else "")
        + ("_f32" if out_f32 else "")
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
        k_n, k_ldc = i32_n, i32_ldc

        def _table(arg):  # an offsets table (int64 [G + 1]) as a buffer resource
            return create_buffer_resource_from_addr(fx.Int64(fx.ptrtoint(arg)), num_records_bytes=8 * (G + 1))

        def _addr_words(addr):  # the address words of a TDM descriptor: lo, hi | type
            return [fx.Int32(addr), fx.Int32(addr >> 32) | fx.Int32(-(1 << 31))]

        def _opq(v):
            """(SCHED_P384) an SGPR copy of ``v`` that LLVM cannot hoist out of the tile loop, nor anything computed
            from it: what the seam builds stays out of the SGPRs live across the K loop."""
            # (for constants and SGPR sources only: kernel arguments, workgroup ids, the wave id, the LDS base)
            return fx.Int32(
                _llvm.inline_asm(
                    T.i32, [as_ir_value(fx.Int32(v))], "s_mov_b32 $0, $1", "=s,s", has_side_effects=True
                )
            )

        def _end_unless_lt(a, b):  # the workgroup ends here unless a < b (uniform values)
            asm = "s_cmp_lt_u32 $0, $1\n\ts_cbranch_scc1 1f\n\ts_endpgm\n\t1:"
            ops = [as_ir_value(a), as_ir_value(b)]
            _llvm.inline_asm(None, ops, asm, "s,s,~{scc},~{memory}", has_side_effects=True)

        def _gm_table():
            """grouped-M, once per workgroup: lane l of chunk c holds expert 32 c + l's first m tile (a DPP prefix sum
            of the tile counts ceil(len_g / tile_m)), tile count, rows and row offsets; and the number of m tiles."""
            rs0, rs1 = _table(arg_g0), _table(arg_g1)

            def _scan(v):  # inclusive prefix over the wave: row_shr within 16-lane rows, then row 0's total
                for k in (1, 2, 4, 8):
                    v = v + fx.Int32(_rocdl.update_dpp(T.i32, _raw(zero), _raw(v), 0x110 + k, 0xF, 0xF, True))
                return v + (lane >= 16).select(fx.Int32(rocdl.readlane(T.i32, v, 15)), zero)

            acc, chunks = zero, []
            acc_w = zero  # (SCHED_EXPERT_GROUPS) the experts' whole groups of cluster_m m tiles
            for ch in range_constexpr((G + 31) // 32):
                g = lane + ch * 32
                o0 = fx.Int32(buffer_load(rs0, g * 2, vec_width=1, dtype=T.i32))  # low words (int64 tables)
                o1 = fx.Int32(buffer_load(rs0, g * 2 + 2, vec_width=1, dtype=T.i32))
                ln = (g < G).select(o1 - o0, zero)
                p0 = fx.Int32(buffer_load(rs1, g * 2, vec_width=1, dtype=T.i32))
                n_g = (ln + (tile_m - 1)) // tile_m
                incl = _scan(n_g)
                if const_expr(sched & SCHED_EXPERT_GROUPS):  # (+ the expert's first whole group)
                    w_g = n_g >> (cluster_m.bit_length() - 1)
                    incl_w = _scan(w_g)
                    chunks.append((acc + incl - n_g, n_g, ln, p0, o0, acc_w + incl_w - w_g))
                    acc_w = acc_w + fx.Int32(rocdl.readlane(T.i32, incl_w, 31))
                else:
                    chunks.append((acc + incl - n_g, n_g, ln, p0, o0))
                acc = acc + fx.Int32(rocdl.readlane(T.i32, incl, 31))
            if const_expr(sched & SCHED_EXPERT_GROUPS):
                return chunks, acc, acc_w
            return chunks, acc

        def _gm_table_loads(ln):
            """(SCHED_P384) the loads of ``_gm_table`` for lane ``ln`` (an opaque lane id, so they stay in the tile
            loop): per chunk (expert, o0, o1, p0)."""

            # (the resource from an opaque address: rebuilt every tile, not held across the K loop)
            def _tab_t(arg):
                a = fx.Int64(fx.ptrtoint(arg))
                lo, hi = _opq(fx.Int32(a)), _opq(fx.Int32(a >> 32))
                a = (fx.Int64(hi) << 32) | (fx.Int64(lo) & fx.Int64(0xFFFFFFFF))
                return create_buffer_resource_from_addr(a, num_records_bytes=8 * (G + 1))

            rs0, rs1 = _tab_t(arg_g0), _tab_t(arg_g1)
            raw = []
            for ch in range_constexpr((G + 31) // 32):
                g = ln + ch * 32
                o0 = fx.Int32(buffer_load(rs0, g * 2, vec_width=1, dtype=T.i32))
                o1 = fx.Int32(buffer_load(rs0, g * 2 + 2, vec_width=1, dtype=T.i32))
                p0 = fx.Int32(buffer_load(rs1, g * 2, vec_width=1, dtype=T.i32))
                raw.append((g, o0, o1, p0))
            return raw

        def _gm_table_finish(ln, raw):
            """(SCHED_P384) ``_gm_table`` of its loads ``raw`` (lane ``ln``)."""

            def _scan(v):
                for k in (1, 2, 4, 8):
                    v = v + fx.Int32(_rocdl.update_dpp(T.i32, _raw(zero), _raw(v), 0x110 + k, 0xF, 0xF, True))
                return v + (ln >= 16).select(fx.Int32(rocdl.readlane(T.i32, v, 15)), zero)

            acc, chunks, acc_w = zero, [], zero
            for g, o0, o1, p0 in raw:
                ln_g = (g < G).select(o1 - o0, zero)
                n_g = (ln_g + (tile_m - 1)) // tile_m
                incl = _scan(n_g)
                if const_expr(sched & SCHED_EXPERT_GROUPS):
                    w_g = n_g >> (cluster_m.bit_length() - 1)
                    incl_w = _scan(w_g)
                    chunks.append((acc + incl - n_g, n_g, ln_g, p0, o0, acc_w + incl_w - w_g))
                    acc_w = acc_w + fx.Int32(rocdl.readlane(T.i32, incl_w, 31))
                else:
                    chunks.append((acc + incl - n_g, n_g, ln_g, p0, o0))
                acc = acc + fx.Int32(rocdl.readlane(T.i32, incl, 31))
            if const_expr(sched & SCHED_EXPERT_GROUPS):
                return chunks, acc, acc_w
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

        def _decode_gm_run(tab, xg, lx, blk_n):
            """grouped-M clusters along M (SCHED_B_SPANS: persistent, or SCHED_GRID_SPANS): ``_decode_gm``'s
            tuple of the m tile that the workgroup at x position ``lx`` takes in cluster row ``xg``, and the x
            positions of the cluster's m tiles of the same expert as bits (they multicast B; 0: B alone). The
            rows take the m tiles cluster_m at a time in order; SCHED_EXPERT_GROUPS: the first rows take every
            expert's whole groups of cluster_m m tiles, the others the experts' remaining m tiles, packed in
            order."""
            chunks, acc = tab[0], tab[1]
            if const_expr(sched & SCHED_EXPERT_GROUPS):
                n_w = tab[2]
                whole = xg < n_w
                q0 = (xg - n_w) * cluster_m  # (a remainder row) its first position among the remainders
                q = q0 + lx
                live = whole | (q < acc - n_w * cluster_m)
            else:
                t0 = xg * cluster_m
                t = t0 + lx
                live = t < acc
            first, len_g, in0, out0, expert, w0 = zero, zero, zero, zero, zero, zero
            for ch, vals in enumerate(chunks):
                excl, n_g, ln, p0, o0 = vals[:5]
                if const_expr(sched & SCHED_EXPERT_GROUPS):
                    in_w = (xg >= vals[5]) & (xg < vals[5] + (n_g >> (cluster_m.bit_length() - 1)))
                    r0 = excl - vals[5] * cluster_m  # the expert's first remainder position
                    in_r = (q >= r0) & (q < r0 + (n_g & (cluster_m - 1)))
                    sel = whole.select(in_w, in_r)
                else:
                    sel = (t >= excl) & (t < excl + n_g)
                hit = fx.Int32(rocdl.ballot(T.i32, sel))
                src = fx.Int32(
                    _llvm.call_intrinsic(T.i32, "llvm.cttz.i32", [_raw(hit), _raw(fx.Boolean(False))], [], [])
                )
                found = hit != zero
                expert = found.select(src + ch * 32, expert)
                first = found.select(fx.Int32(rocdl.readlane(T.i32, excl, src)), first)
                len_g = found.select(fx.Int32(rocdl.readlane(T.i32, ln, src)), len_g)
                in0 = found.select(fx.Int32(rocdl.readlane(T.i32, p0, src)), in0)
                out0 = found.select(fx.Int32(rocdl.readlane(T.i32, o0, src)), out0)
                if const_expr(sched & SCHED_EXPERT_GROUPS):
                    w0 = found.select(fx.Int32(rocdl.readlane(T.i32, vals[5], src)), w0)
            n_e = (len_g + (tile_m - 1)) // tile_m
            if const_expr(sched & SCHED_EXPERT_GROUPS):
                rem = n_e & (cluster_m - 1)
                r0 = first - w0 * cluster_m
                lt = whole.select((xg - w0) * cluster_m + lx, n_e - rem + q - r0)
                lo = whole.select(zero, r0 - q0)
                hi = whole.select(fx.Int32(cluster_m), r0 + rem - q0)
            else:
                lt = t - first
                lo, hi = first - t0, first + n_e - t0
            lo = (lo > zero).select(lo, zero)
            hi = (hi < cluster_m).select(hi, fx.Int32(cluster_m))
            run = (hi > lo).select(hi - lo, zero)
            local = lt * tile_m
            rows = len_g - local
            m_valid = (rows < tile_m).select(rows, fx.Int32(tile_m))
            m_valid = live.select(m_valid, zero)
            n_valid = live.select(i32_n - blk_n, zero)
            supers = (i32_k + (SUPER_K - 1)) // SUPER_K
            dec = (in0 + local, out0 + local, m_valid, blk_n, n_valid, expert, zero, i32_k, supers)
            bits = ((fx.Int32(1) << run) - 1) << lo
            return dec, (live & (run > fx.Int32(1))).select(bits, zero)

        if const_expr(not persist):
            t = fx.Int32(bid_z) * fx.Int32(fx.grid_dim.x) + fx.Int32(bid_x)
            gm_tab = _gm_table()
            acc = gm_tab[1]
            if const_expr(sched & SCHED_GRID_SPANS):  # cluster row t // cluster_m, as a persistent cluster's
                dec_t, spans = _decode_gm_run(gm_tab, t // cluster_m, t % cluster_m, fx.Int32(bid_y) * tile_n)
                dec = (*dec_t, spans)
                t_end = t // cluster_m * cluster_m
            elif const_expr(cluster_m > 1):  # (consecutive m tiles: grid.x is a multiple of cluster_m)
                dec, gm_same = _decode_gm(gm_tab, t, fx.Int32(bid_y) * tile_n, pair=True)
                t_end = t // cluster_m * cluster_m
            else:
                dec, t_end = _decode_gm(gm_tab, t, fx.Int32(bid_y) * tile_n), t
            # a tile past the experts' (the grid is an upper bound) ends its workgroup here: uniform, and a cluster
            # (along N) shares the m tile, so whole clusters end (along M: when its first m tile is past them)
            _end_unless_lt(t_end, acc)
        a_mask = b_mask = 0
        if const_expr(use_cluster):
            lx = fx.Int32(rocdl.cluster_workgroup_id_x())
            ly = fx.Int32(rocdl.cluster_workgroup_id_y())
            # flat id in the cluster = x + y * cluster_m; A is shared along y (same M tile), B along x
            a_mask = fx.Int32(sum(1 << (y * cluster_m) for y in range(cluster_n))) << lx
            b_mask = fx.Int32((1 << cluster_m) - 1) << (ly * cluster_m)
            # m tiles of two experts: B per workgroup (persistent, SCHED_GRID_SPANS: per tile, from the decode)
            if const_expr(cluster_m > 1 and not persist and not sched & SCHED_GRID_SPANS):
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
            # a persistent cluster: B multicast only where the cluster's m tiles share an expert
            if const_expr(len(dec) > 9 and w % 2 == 1):
                if const_expr(sched & SCHED_B_SPANS):  # (the decode's bits: x positions in this y row)
                    mask = dec[9] << (ly * cluster_m)
                else:
                    mask = dec[9].select(mask, zero)
            pad = 0
            eoff = fx.Int64(0)
            if const_expr(w % 2 == 1):  # b [G, N, K], its scales [G, N / 32, ...]
                eoff = fx.Int64(expert) * fx.Int64(i32_n // (32 if w == 3 else 1)) * fx.Int64(ld)
            if const_expr(w < 2):  # [R/16][K * 16]: one TDM row per 16 rows
                rows, row0, rows_valid = rows // 16, blk // 16, (rows_valid + 15) // 16
                inner = step = SUPER_K * 16
                total, kb, ld = klen * 16, k0 * 16, ld * 16
            else:  # [R/32][K/128][32][4]
                rows, inner = rows // 32, SUPER_K
                step, total, row0 = SUPER_K, (klen + 127) // 128 * 128, blk // 32
                rows_valid, kb = (rows_valid + 31) // 32, k0
            ext1 = (rows_valid > zero).select(rows_valid, zero)
            addr = (fx.Int64(fx.ptrtoint(ptr))) + eoff + fx.Int64(row0) * fx.Int64(ld) + fx.Int64(kb)
            early = True
            g1 = _tdm_group1(mask, inner, rows, total, ext1, ld, pad, early)
            # a half K step (HALF_TAIL) of the scales: half the row, the rest of the LDS row skipped as padding, so
            # nothing past the data is addressed (the inner extent of a TDM load clamps the data, not the
            # addressing). The pad field holds at most 512 B, the interval 1 KiB: not A's and B's 2 KiB halves,
            # which load the whole step
            g1h = (
                _tdm_group1(mask, inner // 2, rows, total, ext1, ld, pad + inner // 2, early) if w > 1 else g1
            )
            if const_expr(PBASE):
                # (slots 0 and 1 in words 2 and 3, slot 2 last: the slots are not evenly spaced)
                words = [
                    *_addr_words(addr),
                    lds0 + P384_OFF[w][0],
                    lds0 + P384_OFF[w][1],
                    fx.Int32(step),
                    total,
                ]
                tail = [lds0 + P384_OFF[w][2]]
            else:
                words = [*_addr_words(addr), lds0 + BASE[w], fx.Int32(STAGE[w]), fx.Int32(step), total]
                tail = []
            return words + [g1[0], g1[2] & fx.Int32(-65536), g1[3], g1[4], g1[5], g1h[0], g1h[3]] + tail

        def _desc(dec):
            d = [zero] * (14 if const_expr(PBASE) else 13)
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

        def _make_prepare(d, supers, rot, nxt=None, seam=False):
            """The load of K offset ``delta`` (this wave's units, clamped to the last K step) into logical slot
            ``slot`` of a tile (descriptor words ``d``); slot j is physical slot ``_phys(j, rot)`` (persistent).
            Persistent: loads past the last K step (re-loads of it) go into the last step's own slot (the same
            bytes), never into the free slot (the next tile's first loads go there).
            ``nxt`` (refill_next): (the next tile's descriptor words, whether its first K steps load on the ring)."""
            t_lo, t_hi, t_lds, t_lds_step, t_step, t_total = d[:6]
            t_g10, t_g12_hi, t_g13, t_g14, t_g15, t_g10h, t_g13h = d[6:13]
            last_delta = (supers - 1) * t_step
            last_slot = (supers - 1) % NB

            def _prepare(slot, delta):
                if const_expr(PBASE):
                    # (a constant slot of the three, never past the last K step: the tile has a multiple of 3, at
                    # least 6. ``seam``: the next tile's loads made in this tile's seam, from opaque copies)
                    lds = (t_lds, t_lds_step, d[13])[slot]
                    total = t_total
                    g10, g13, g14 = t_g10, t_g13, t_g14
                    lo, hi = tdm_ops.add_addr_with_carry(t_lo, t_hi, delta)
                    w0 = [fx.Int32(lo), fx.Int32(hi)]
                    w1 = [g10, (total & 0xFFFF) << 16, ((total >> 16) & 0xFFFF) | t_g12_hi, g13, g14, t_g15]
                    if const_expr(seam):
                        return _p384_desc([1, lds, *w0], w1 + [0, 0])
                    g0 = Vec.from_elements([fx.Int32(1), lds, *w0], fx.Int32)
                    g1 = Vec.from_elements(w1 + [zero, zero], fx.Int32)
                    return tdm_ops.TDMDescriptor2D(as_ir_value(g0), as_ir_value(g1))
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
                    if const_expr(persist):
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

        def _pin(addr):
            """(SCHED_P384) an LDS address the register allocator keeps live (an asm result cannot be rematerialized)
            instead of holding the lane offset it adds to across the tile loop."""
            v = _llvm.inline_asm(
                T.i32,
                [as_ir_value(fx.Int32(fx.index_cast(T.i32, addr)))],
                "v_mov_b32 $0, $1",
                "=v,v",
                has_side_effects=True,
            )
            return fx.index_cast(T.index, fx.Int32(v))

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

        def _split_addrs():
            """(the B-split step: kpair 1) per operand and stage: (LDS base, displacement). A base serves the stages
            whose loads stay within the 16-bit DS offset from it (A: 2, B: 1, the scales: all), so the K loop holds
            7 base VGPRs, not one per stage and operand"""
            out = []
            for w, (lb, _) in enumerate(READS):
                if const_expr(PBASE):
                    # (the slots' own offsets, P384_BASES; pinned: not rebuilt from the lane offsets)
                    bases = {b: _pin(_planar(b, lb)) for b in sorted({b for b, _ in P384_BASES[w]})}
                    out.append([(bases[b], disp) for b, disp in P384_BASES[w]])
                else:
                    reach = (m_rep, n_rep, N_SA, N_SB)[w] * (GEO[0] if w < 2 else SUPER_K)
                    per = (65536 - reach) // STAGE[w] + 1
                    bases = {
                        g: _planar(BASE[w] + g * per * STAGE[w], lb)
                        for g in range_constexpr((UNROLL + per - 1) // per)
                    }
                    out.append([(bases[st // per], st % per * STAGE[w]) for st in range_constexpr(UNROLL)])
            return out

        def _join(v):  # four 4-dword loads -> one 16-dword fragment
            lo8 = list(range(8))
            return v[0].shuffle(v[1], lo8).shuffle(v[2].shuffle(v[3], lo8), list(range(16)))

        def _load_frag(addr, idx, disp=0):
            return _join(
                [Vec(lds_load_b128(addr, disp + idx * GEO[0] + GEO[1] * j)) for j in range_constexpr(4)]
            )

        def _rmem(v):
            t = fx.make_rmem_tensor(16, fx.Int32)
            t.store(v)
            return t

        # opsel: which half of its scale VGPR (ROW0 / ROW1) an operand's 16 rows use
        def _wmma(sel_n, sel_m, ru=0):
            f8 = fx.Float8E4M3FN
            # (SCHED_MMA_REUSE) ru 1: matrix_a_reuse, 2: matrix_b_reuse
            reuse = dict(reuse_a=ru == 1, reuse_b=ru == 2) if const_expr(ru) else {}
            op = fx.rocdl.WMMAScale(16, 16, WMMA_K, f8, f8, fx.Float32, opsel_a=sel_n, opsel_b=sel_m, **reuse)
            return fx.make_mma_atom(op)

        wmma = [[_wmma(sel_n, sel_m) for sel_m in range_constexpr(2)] for sel_n in range_constexpr(2)]
        wmma_ru = None  # (SCHED_MMA_REUSE) indexed by _mma_reuse's hint
        if const_expr(RU):
            wmma_ru = [wmma] + [
                [[_wmma(sel_n, sel_m, r + 1) for sel_m in range_constexpr(2)] for sel_n in range_constexpr(2)]
                for r in range_constexpr(2)
            ]
        c_frags = [fx.make_rmem_tensor(8, fx.Float32) for _ in range_constexpr(n_acc)]

        c_zero = None
        if const_expr(PEEL or sched & SCHED_NP_FIRST_SETS_C):
            c_zero = fx.make_rmem_tensor(8, fx.Float32)
            c_zero.store(Vec.filled(8, 0.0, fx.Float32))

        def _mma(wm, wn, act, wt, sa_k, sb_k, c0=False, ru=0):
            # WMMA "A" = the B fragment (N rows), "B" = the A fragment: each lane's 8 results are 8 consecutive N
            # (c0: the WMMA writes its accumulator, C = 0)
            acc = c_frags[wm * n_rep + wn]
            src = c_zero if const_expr(c0) else acc
            fx.gemm(
                (wmma_ru[ru] if const_expr(ru) else wmma)[wn % 2][wm % 2],
                acc,
                wt,
                act,
                src,
                scale_a=sb_k[wn // 2],
                scale_b=sa_k[wm // 2],
            )

        seed_a = [fx.make_rmem_tensor(16, fx.Int32) for _ in range_constexpr(half_m)]
        seed_b = [
            fx.make_rmem_tensor(16, fx.Int32) for _ in range_constexpr(GB[0] if GB is not None else half_n)
        ]
        seed_sa = [fx.make_rmem_tensor(1, fx.Int32) for _ in range_constexpr(N_SA)]
        seed_sb = [fx.make_rmem_tensor(1, fx.Int32) for _ in range_constexpr(N_SB)]

        def _chain(d, pos, t):
            d.setdefault(pos, []).append(t)

        def _mem_fence():
            # (SCHED_SB_GROUPS: between the two scale reads of a group; no instruction) LLVM does not pair them into
            # a ds_load_2addr_b32, which past slot 0 needs a base VGPR computed right before it: a whole-pipe wait
            _llvm.inline_asm(None, [], "", "~{memory}", has_side_effects=True)

        def _head_tie(v):
            """(SCHED_HEAD_TIE) ``v`` through an empty asm that writes its VGPR (tied: no instruction, no copy)."""
            return fx.Int32(
                _llvm.inline_asm(T.i32, [as_ir_value(fx.Int32(v))], "", "=v,0", has_side_effects=True)
            )

        # epilogue store geometry: lane tid stores 16-byte chunk tid % CH of rows tid // CH + i * RPI (of each of the
        # CB column blocks of a row)
        EPC = 16 // OB  # output elements per chunk
        CB = 3 if tile_n == 384 else 1
        CH = tile_n // CB // EPC
        RPI = BLOCK // CH
        c16, r0 = tid % CH, tid // CH
        GRP = 65536 // (RPI * C_ROW_B)  # iterations per LDS base: displacements stay 16-bit DS offsets
        wave_id = [as_ir_value(rocdl.wave_id())]
        par = _llvm.inline_asm(T.i32, wave_id, "s_and_b32 $0, $1, 1", "=s,s,~{scc}", has_side_effects=True)
        wave_parity = fx.Int32(par)

        def _c_geo(dec):
            """(m_ext, n_ext, c_addr) of output tile ``dec``: rows / columns past M / N are dropped by the stores."""
            _, out_row0, m_valid, blk_n, n_valid, expert, _, _, _ = dec[:9]
            m_ext = (m_valid < tile_m).select(m_valid, fx.Int32(tile_m))
            rows_left = i32_m - out_row0
            m_ext = (m_ext < rows_left).select(m_ext, rows_left)
            m_ext = (m_ext > zero).select(m_ext, zero)
            n_ext = (n_valid < tile_n).select(n_valid, fx.Int32(tile_n))
            c_addr = (
                fx.Int64(fx.ptrtoint(arg_c)) + (fx.Int64(out_row0) * fx.Int64(k_ldc) + fx.Int64(blk_n)) * OB
            )
            return m_ext, n_ext, c_addr

        def _dummy_desc():
            """(SCHED_P384) a 16-byte TDM load into this wave's stand-in LDS: one TENSORcnt op where a tile has none of
            the schedule's (the first tile's write-back before it, the last tile's next tile)."""
            a = fx.Int64(fx.ptrtoint(arg_a))
            g0 = [
                1,
                _opq(lds0) + P384_DUMMY + _opq(wave) * 16,
                _opq(fx.Int32(a)),
                _opq(fx.Int32(a >> 32)) | (-(1 << 31)),
            ]
            # (_tdm_group1(0, 16, 1, 16, 1, 16, 0): 1 row of 16 bytes)
            return _p384_desc(g0, [1 << 21, 16 << 16, 1 << 16, 16 << 16, 1, 16, 0, 0])

        def _p384_desc(g0, g1):
            """(SCHED_P384) a seam's TDM descriptor whose constant words (Python ints) are opaque SGPR copies: LLVM does
            not hoist them out of the tile loop as VGPR vectors held across the K loop."""
            g0 = Vec.from_elements([_opq(w) if isinstance(w, int) else w for w in g0], fx.Int32)
            g1 = Vec.from_elements([_opq(w) if isinstance(w, int) else w for w in g1], fx.Int32)
            return tdm_ops.TDMDescriptor2D(as_ir_value(g0), as_ir_value(g1))

        p384_ad = []  # (SCHED_P384) the B-split step's read addresses, made before the tile loop

        def _tile(dec, rot, nxt=None):
            """One output tile ``dec``: mainloop + epilogue. Persistent (``nxt`` = (next tile, whether there is
            one)): this tile's first two slots were loaded already (physical slot = logical ^ ``rot``), and the
            epilogue loads the next tile's while it stores; returns the next tile's ``rot``."""
            klen, supers = dec[7], dec[8]
            pnxt = None
            if const_expr(refill_next):  # (uniform over a cluster: its tiles are one expert's)
                nd, more_tiles = nxt
                to_next = more_tiles & (supers >= NB) & (nd[8] >= NB)
                d_next = _desc(nd)
                pnxt = (d_next, to_next)
            _prepare, t_step, last_slot = _make_prepare(_desc(dec), supers, rot, pnxt)
            if const_expr(PBASE):  # (the B-split step reads through _split_addrs)
                addr_a, addr_b, addr_sa, addr_sb = (
                    [None] * UNROLL,
                    [None] * UNROLL,
                    [None] * UNROLL,
                    [None] * UNROLL,
                )
            else:
                addr_a, addr_b, addr_sa, addr_sb = _stage_addrs(rot)
            if const_expr(not (PEEL or sched & SCHED_NP_FIRST_SETS_C)):
                for cf in c_frags:
                    cf.store(Vec.filled(8, 0.0, fx.Float32))

            # (the B-split step) per operand and stage: (LDS base, displacement); SCHED_P384: made once, before the tile
            # loop (static slots), so the lanes' read offsets are not held across the K loops to rebuild them
            if const_expr(PBASE):
                split_ad = p384_ad[0]
            else:
                split_ad = _split_addrs() if const_expr(GB is not None) else None
            ad_a, ad_b, ad_sa, ad_sb = split_ad or [
                [(x, 0) for x in xs] for xs in (addr_a, addr_b, addr_sa, addr_sb)
            ]

            def _seed_thunks(stage, parity=0):
                """Producers of the next stage's scales and first-half fragments: (early, tail)."""

                def _scale(seed, ad, i):  # one scale VGPR: the E8M0 bytes of 32 rows x 128 K, 4 per lane
                    def load():
                        addr, disp = ad[stage]
                        seed[i].store(
                            Vec.from_elements([lds_load_b32(addr, disp + i * SUPER_K)[0]], fx.Int32)
                        )

                    return load

                sa_s, sb_s = seed_sa, seed_sb
                head = [_scale(sa_s, ad_sa, i) for i in range_constexpr(N_SA if GB is None else N_SA // 2)]
                head += [_scale(sb_s, ad_sb, i) for i in range_constexpr(N_SB if GB is None else NSB0)]
                a_th = [
                    (lambda i=i: seed_a[i].store(_load_frag(ad_a[stage][0], i, ad_a[stage][1])))
                    for i in range_constexpr(GA[0] if const_expr(GA is not None) else half_m)
                ]
                b_dst = seed_b
                b_th = [
                    (lambda i=i: b_dst[i].store(_load_frag(ad_b[stage][0], i, ad_b[stage][1])))
                    for i in range_constexpr(GB[0] - 1 if GB is not None else half_n)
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
                extra=None,
                tie=False,
                s3e=None,
            ):
                """One 128-wide K step: four quadrants of the wave tile, at most three fragment groups live; the
                second-half fragments of this step and the first half of the next are read in between the WMMAs.
                At a slot's last step the slot is refilled with the K offset ``future_delta`` (None: not).
                ``more`` (drain): whether a later step runs, else its slot fence and barrier are skipped.
                ``half``: only the wave's first m half (SCHED_IDLE_DEAD_HALVES). ``fence_if`` (refill_next drain):
                whether the barrier also fences the loads of the next K step (None: always). ``zero_c``: the step's
                WMMAs write the accumulators (the tile's first K step, SCHED_NP_FIRST_SETS_C /
                SCHED_P384_FIRST_SETS_C). ``extra`` (SCHED_P384): loads issued past the barrier ahead of the refill.
                ``tie`` (SCHED_HEAD_TIE, the B-split step): A0's first scale VGPR goes through ``_head_tie`` ahead of
                the step's first read group. ``s3e`` (SCHED_SLOT3_EARLY, a tile's first K step): whether the step
                loads the third slot's A / B past an extra barrier (a runtime value: the steady loop's first
                revolution)."""
                next_stage, future_slot, boundary = (
                    (stage + 1) % UNROLL,
                    stage // KPAIR,
                    stage % KPAIR == KPAIR - 1,
                )
                sa_cur, sb_cur = seed_sa, seed_sb
                if const_expr(GB is not None):  # (the rest of the scales come in during the step)
                    sa_k = [sa_cur[i].load()[0] for i in range_constexpr(N_SA // 2)] + [None] * (
                        N_SA - N_SA // 2
                    )
                    nsb = NSB0
                    sb_k = [sb_cur[i].load()[0] for i in range_constexpr(nsb)] + [None] * (N_SB - nsb)
                else:
                    sa_k = [sa_cur[i].load()[0] for i in range_constexpr(N_SA)]
                    sb_k = [sb_cur[i].load()[0] for i in range_constexpr(N_SB)]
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
                        _mma(
                            wm0 + i,
                            wn0 + j,
                            act[i],
                            wt[j],
                            sa_k,
                            sb_k,
                            zero_c,
                            _mma_reuse(RU, pos, len(act), len(wt), n_fast),
                        )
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
                        nxt[key][i] = _rmem(_load_frag(addr, n + i))

                    return {i: [lambda i=i: _go(i)] for i in range_constexpr(n)}

                def _mk_rows(key, first, n):  # (the split step) A fragments first .. first + n into nxt[key]
                    nxt[key] = [None] * n

                    def _go(i):
                        nxt[key][i] = _rmem(_load_frag(addr_a[stage], first + i))

                    return {i: [lambda i=i: _go(i)] for i in range_constexpr(n)}

                def _quad_b(wm0, wn0, act, wt, produce, pre=None):
                    # (the B-split step) a B-slow quadrant whose thunks stay where they are: a load into the
                    # registers of a fragment last read just before it is not hoisted above those reads
                    if const_expr(pre is not None):
                        pre()
                    for pos in range_constexpr(len(act) * len(wt)):
                        i, j = pos % len(act), pos // len(act)
                        if const_expr(SNAKE):
                            # (SCHED_P384_SNAKE) every second B fragment's column runs its A fragments backwards:
                            # the next WMMA shares the B fragment within a column (matrix_a_reuse) and the A fragment
                            # across columns (matrix_b_reuse). The B2 quadrants' last column runs forwards, so A0's
                            # last reads stay where the next step's A0 seed reads follow them
                            straight_end = wn0 == GB[0] + GB[1]
                            if const_expr(j == 1 or (j == 3 and not straight_end)):
                                i = 3 - i
                            ru = 1 if pos % 4 != 3 else (2 if j < 2 or (j == 2 and not straight_end) else 0)
                            _mma(wm0 + i, wn0 + j, act[i], wt[j], sa_k, sb_k, zero_c, ru)
                        else:
                            _mma(
                                wm0 + i,
                                wn0 + j,
                                act[i],
                                wt[j],
                                sa_k,
                                sb_k,
                                zero_c,
                                _mma_reuse(RU, pos, len(act), len(wt), False),
                            )
                        if const_expr(pos in produce):
                            rocdl.sched_barrier(0)
                            for thunk in produce[pos]:
                                thunk()
                            rocdl.sched_barrier(0)

                def _fence():
                    # (s3e: the tile's first K step) the third slot's A / B load went out at the extra barrier, behind
                    # this wave's last write-back store: one more TDM op the wait leaves in flight
                    if const_expr(s3e is not None):
                        if s3e:
                            tdm_ops.tensor_wait(fence_out + 1)
                        else:
                            tdm_ops.tensor_wait(fence_out)
                    else:
                        tdm_ops.tensor_wait(fence_out)

                def _sig():
                    rocdl.sched_barrier(0)
                    rocdl.s_wait_dscnt(0)
                    rocdl.sched_barrier(0)
                    if const_expr(boundary and has_next and more is None):
                        if const_expr(fence_if is None):
                            _fence()
                        elif const_expr(fence_if is not False):
                            if fence_if:
                                _fence()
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
                        if const_expr(extra is not None):
                            for thunk in extra:
                                thunk()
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
                for i, t in enumerate(tail):
                    # ... and the last fragment group's reuse slots at the end of Q3
                    _chain(q3, n_slots - len(tail) + i, t)

                def fence():
                    rocdl.sched_barrier(0)

                def _run_thunks(slots):  # (half) a skipped quadrant's reads and waits, in their order
                    for pos in sorted(slots):
                        for thunk in slots[pos]:
                            thunk()

                if const_expr(GB is not None):
                    # the B-split step: A0B0, A1B0, A1B1, A0B1, A0B2, A1B2, every quadrant B-slow; the A halves stay,
                    # B1 / B2 / the next step's B0 come into the fragments of the B group before them as those are
                    # last read, the next step's A0 into A0's (12 fragments live), and so do their scale VGPRs (6
                    # live: A1's come with A1, the seeds hold A0's and B0's). Each load is B384_DEFER (a scale's
                    # B384_DEFER_S) WMMAs past the last read of the registers it takes; B0's last fragment and scale
                    # VGPR, past the step before, are the step's own. The slot is signalled free once B2's loads
                    # have landed, and the next slot is read past the barrier
                    DF, DS = B384_DEFER, B384_DEFER_S
                    assert 2 <= DS <= DF <= half_m and GB[0] == GB[1] == GB[2]
                    nh = N_SA // 2 + nsb
                    head = early[:nh] if const_expr(has_next) else []
                    a_seed = early[nh:] if const_expr(has_next) else []
                    b1o, b2o = GB[0], GB[0] + GB[1]
                    nq = half_m * GB[2]
                    qs = [{} for _ in range_constexpr(6)]
                    nxt.update(a1=[None] * half_m, b1=[None] * GB[1], b2=[None] * GB[2])

                    def _at(p, t):  # step position p: after WMMA p % nq of quadrant p // nq
                        _chain(qs[p // nq], p % nq, t)

                    def _fr(w, key, j, idx):  # fragment idx of A / B (operand w: 0 / 1) into nxt[key][j]
                        def load():
                            addr, disp = split_ad[w][stage]
                            frag = _load_frag(addr, idx, disp)
                            if const_expr(key is None):
                                seed_b[j].store(frag)
                            else:
                                nxt[key][j] = _rmem(frag)

                        return load

                    # scale VGPR i of this K step (operand w: 2 A, 3 B) into lst[i]
                    def _sc(lst, w, i, sep=False):
                        def load():
                            if const_expr(sep):
                                _mem_fence()
                            addr, disp = split_ad[w][stage]
                            lst[i] = lds_load_b32(addr, disp + i * SUPER_K)[0]

                        return load

                    def _end(j):  # (B-slow) the last WMMA of a quadrant's B fragment j
                        return half_m * j + half_m - 1

                    # (a scale before the fragment refilled with it. The step's first loads come DF - 1 WMMAs in:
                    # the registers freed at the end of the step before are then DF back, and at the loop's head a
                    # load's hazard check that reaches the block's start waits for the whole pipe. A1's scale VGPRs
                    # one position each: two would merge into a load whose address is computed right before it)
                    s0 = DF - 1
                    if const_expr(tie):  # (first at s0; the step's later WMMAs read the asm's result)

                        def _tie():
                            sa_k[0] = _head_tie(sa_k[0])

                        _at(s0, _tie)
                    if const_expr(not SB1S):
                        _at(s0, _sc(sb_k, 3, nsb))
                    _at(s0, _fr(1, None, GB[0] - 1, GB[0] - 1))
                    for i in range_constexpr(N_SA // 2, N_SA):
                        _at(s0 + i - N_SA // 2, _sc(sa_k, 2, i))
                    for j in range_constexpr(half_m):
                        _at(s0 + j, _fr(0, "a1", j, half_m + j))
                    for g, (key, o) in enumerate((("b1", b1o), ("b2", b2o))):  # B1 / B2 into B0's / B1's
                        q0 = (1 + 2 * g) * nq
                        for k in range_constexpr(GB[1 + g] // 2):  # (a B scale VGPR serves two fragments)
                            if const_expr(SBG):  # (fresh registers: ahead of the group's first fragment)
                                _at(q0 + _end(0) + DF, _sc(sb_k, 3, o // 2 + k, k > 0))
                            else:
                                _at(q0 + _end(2 * k + 1) + DS, _sc(sb_k, 3, o // 2 + k))
                        for j in range_constexpr(GB[1 + g]):
                            _at(q0 + _end(j) + DF, _fr(1, key, j, o + j))
                    a0_end = 4 * nq + nq - half_m  # (A0 fragment i is last read at a0_end + i)
                    # (SCHED_B384_EARLY_SIGNAL: past the step's last LDS read, the WMMAs up to the wait read registers
                    # only; the new slot is still first read past the wait)
                    _at(a0_end + DF - (8 if EARLY_SIG else 4), _sig)
                    _at(a0_end + DF, _wait_refill)
                    # (SCHED_B0_EARLY, a steady step but a revolution's last: the next step's first WMMA needs B0's
                    # fragment 0 and B scale VGPR 0 only, so they take A0 fragment 3's seed position and it takes
                    # theirs; the next step reads A0 fragment 3 from its fourth WMMA)
                    early_b0 = B0_EARLY and refill and next_stage != 0
                    for i, t in enumerate(a_seed):
                        if const_expr(early_b0 and i == 3):
                            _at(a0_end + i + DF, head[N_SA // 2])
                            _at(a0_end + i + DF, tail[0])
                            _at(5 * nq + _end(0) + DF, t)
                        else:
                            _at(a0_end + i + DF, t)
                    # (A0's scale VGPR i: its fragments 2 i, 2 i + 1)
                    for i, t in enumerate(head[: N_SA // 2]):
                        _at(max(a0_end + 2 * i + 1 + DS, a0_end + DF), t)
                    for k, t in enumerate(head[N_SA // 2 :]):  # B0 into B2's
                        if const_expr(early_b0):
                            if const_expr(k > 0):
                                _at(5 * nq + _end(0) + DF, t)
                        elif const_expr(SBG):  # (with B0's seed group, ahead of its fragments)
                            if const_expr(k > 0):
                                _at(5 * nq + _end(0) + DF, _mem_fence)
                            _at(5 * nq + _end(0) + DF, t)
                        else:
                            _at(5 * nq + _end(2 * k + 1) + DS, t)
                    for j, t in enumerate(tail):
                        if const_expr(not early_b0 or j > 0):
                            _at(5 * nq + _end(j) + DF, t)
                    if const_expr(s3e is not None):
                        # (SCHED_SLOT3_EARLY) the tile's first step, past its second quadrant

                        def _slot3():
                            # every wave's write-back stores of rounds 1 and 2 (over the third slot's A / B) done,
                            # then the barrier: wave 1's queue is B0', s0, s1, s2, B1', s3 (B1' may stay in flight),
                            # the others' end in s3; waves 2 and 3 loaded the third slot's scales with the first slots
                            if s3e:
                                if wave == 1:
                                    tdm_ops.tensor_wait(2)
                                else:
                                    tdm_ops.tensor_wait(1)
                                rocdl.s_barrier_signal(_WG_BARRIER)
                                rocdl.s_barrier_wait(_WG_BARRIER)
                                if wave < 2:
                                    tdm_ops.tensor_load_2d(_prepare(2, fx.Int32(2) * t_step))

                        _at(2 * nq - 1, _slot3)
                    _quad_b(0, 0, a0, b0, qs[0])
                    _quad_b(half_m, 0, nxt["a1"], b0, qs[1], pre=fence)
                    _quad_b(half_m, b1o, nxt["a1"], nxt["b1"], qs[2], pre=fence)
                    _quad_b(0, b1o, a0, nxt["b1"], qs[3], pre=fence)
                    _quad_b(0, b2o, a0, nxt["b2"], qs[4], pre=fence)
                    _quad_b(half_m, b2o, nxt["a1"], nxt["b2"], qs[5], pre=fence)
                elif const_expr(GA is not None):  # the split step: A0B0, A0B1, A1B1, A1B0, A2B0, A2B1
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

            # the output tile: rows / columns past M / N dropped by the stores
            m_ext, n_ext, c_addr = _c_geo(dec)
            free_slot = (last_slot + (NB - 1)) % NB  # the previous K step's slot (logical)
            if const_expr(persist and not P384):
                free_slot = free_slot ^ rot

            # ---- prologue: fill every slot (past the last K step: reload it), wait for slot 0, read its seeds ----
            if const_expr(not persist):  # (persistent: loaded by the previous tile's epilogue)
                if const_expr(use_cluster):
                    cluster.cluster_barrier()
                for i in range_constexpr(NB):
                    tdm_ops.tensor_load_2d(_prepare(i, fx.Int32(i) * t_step))
            if const_expr(P384):
                # (behind the first slot: five of this wave's TDM ops, see the P384 epilogue)
                tdm_ops.tensor_wait(5)
            else:
                tdm_ops.tensor_wait(NB - 1)
            if const_expr(sched & SCHED_PROLOGUE_CLUSTER and use_cluster):  # (the partners enter in step)
                cluster.cluster_barrier()
            else:
                gpu.barrier()
            if const_expr(not HALF_GRID):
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

            def _run_steady_peeled(parity):
                # (SCHED_NP_FIRST_SETS_C) _run_steady with its first revolution out of the loop, the first K step
                # writing C (per wave parity: each peel feeds its own loop, which keeps the accumulators' registers)
                for g in range_constexpr(UNROLL):
                    _stage(g, slot_delta[g // KPAIR], NB - 2, True, parity, zero_c=g == 0)
                for rev in range(1, n_full):
                    rev_delta = rev * NB * t_step
                    for g in range_constexpr(UNROLL):
                        delta = rev_delta + slot_delta[g // KPAIR]
                        _stage(g, delta, NB - 2, True, parity)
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

            rot_n = rot
            if const_expr(PBASE):
                # (the next tile starts at slot 0 too; its descriptor is made past the steady loop)
                nd, more_tiles = nxt[0], nxt[1]
                rot_n = zero
            elif const_expr(persist):
                # the next tile: its first slot goes into the slot the epilogue does not stage in (the free
                # one, at the last K step's start), its second one into
                # the staging slot once the stores have read it
                nd, more_tiles = nxt
                last_phys = last_slot ^ rot
                rot_n = last_phys ^ 1
                # epi_priv: every slot is free at the epilogue's start, the next tile starts at slot 0; with
                # refill_next (to_next) the ring turns on and the next tile starts where this one ends
                if const_expr(epi_priv):
                    rot_n = zero
                    if const_expr(refill_next):
                        rot_n = to_next.select((rot + supers) % NB, zero)
                prep_n, t_step_n, _ = _make_prepare(
                    d_next if const_expr(refill_next) else _desc(nd), nd[8], rot_n
                )

            def _steady():
                # odd waves run the quadrants B-first: the two wave pairs read different fragment halves at a time
                if const_expr(GA is not None or GB is not None):
                    # (the split steps: one block order for every wave)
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

            # (SCHED_NP_FIRST_SETS_C, n_full > 0) _steady's orders, the first revolution peeled
            def _steady_peeled_np():
                if const_expr(GA is not None or GB is not None):
                    _run_steady_peeled(0)
                else:
                    if wave_parity == 0:
                        _run_steady_peeled(0)
                    else:
                        _run_steady_peeled(1)
                rocdl.s_wait_dscnt(0)
                rocdl.sched_barrier(0)

            def _steady_p384():
                # (SCHED_P384, n_full >= 1) _run_steady(0) whose first K step's barrier is followed by the third slot's
                # load (its LDS held the write-back before) ahead of the first slot's refill (SCHED_SLOT3_EARLY: the
                # step loads it past an extra barrier of its own)
                for rev in range(n_full):
                    rev_delta = rev * NB * t_step

                    def _k2(rev=rev):
                        if rev == zero:
                            tdm_ops.tensor_load_2d(_prepare(2, fx.Int32(2) * t_step))

                    for g in range_constexpr(UNROLL):
                        _stage(
                            g,
                            rev_delta + slot_delta[g],
                            NB - 2,
                            True,
                            0,
                            extra=[_k2] if g == 0 and not S3E else None,
                            tie=HEAD_TIE and g == 0,
                            s3e=(rev == zero) if S3E and g == 0 else None,
                        )
                    if const_expr(use_cluster):
                        if (rev % CLUSTER_SYNC_REVS) == (CLUSTER_SYNC_REVS - 1):
                            cluster.cluster_barrier()
                rocdl.s_wait_dscnt(0)
                rocdl.sched_barrier(0)

            def _steady_p384_peeled():
                # (SCHED_P384_FIRST_SETS_C, n_full >= 1) _steady_p384 with its first revolution out of the loop, the
                # tile's first K step writing C (the accumulators are not zeroed)
                for g in range_constexpr(UNROLL):
                    _stage(g, slot_delta[g], NB - 2, True, 0, zero_c=g == 0, s3e=True if g == 0 else None)
                for i in range(n_full - 1):
                    for g in range_constexpr(UNROLL):
                        _stage(
                            g, (i + 1) * NB * t_step + slot_delta[g], NB - 2, True, 0, tie=HEAD_TIE and g == 0
                        )
                    if const_expr(use_cluster):
                        if (i % CLUSTER_SYNC_REVS) == (CLUSTER_SYNC_REVS - 2):
                            cluster.cluster_barrier()
                rocdl.s_wait_dscnt(0)
                rocdl.sched_barrier(0)

            def _full_steady():
                if const_expr(PEEL):
                    _steady_p384_peeled()
                elif const_expr(P384):
                    _steady_p384()
                elif const_expr(sched & SCHED_NP_FIRST_SETS_C):
                    # (a tile without steady revolutions: zeroed accumulators into the drain)
                    if n_full > zero:
                        _steady_peeled_np()
                    else:
                        for cf in c_frags:
                            cf.store(Vec.filled(8, 0.0, fx.Float32))
                else:
                    _steady()

            if const_expr(not HALF_GRID):
                _full_steady()

            def _more(g):  # (drain) whether a K step runs after step g
                return (fx.Int32(g) < n_drain - 1) if const_expr(persist) else None

            def _drain():  # (no refills: the next tile's loads go out at the epilogue)
                for g in range_constexpr(UNROLL):
                    if g < n_drain:
                        if const_expr(persist and not epi_priv and g % KPAIR == 0):
                            # the last K step begins: the free slot is free
                            if fx.Int32(g) == (drain - 1) * KPAIR:
                                if const_expr(use_cluster):
                                    cluster.cluster_barrier()  # (in every partner: loads multicast into it)
                                if more_tiles:
                                    tdm_ops.tensor_load_2d(prep_n(0, zero))
                        _stage(g, None, NB - 2 - g // KPAIR, g < UNROLL - 1, more=_more(g))

            if const_expr(P384):  # (the last three K steps, in slots 0, 1, 2: the non-persistent drain)
                for g in range_constexpr(UNROLL):
                    _stage(g, None, NB - 2 - g, g < UNROLL - 1)
            elif const_expr(refill_next):

                def _in_step():
                    if const_expr(sched & SCHED_RING_SYNC and use_cluster):
                        cluster.cluster_barrier()  # the partners in step before the next tile's multicast loads

                # the drain refills too, NB - 1 loads in flight throughout: past the last K step the next tile's
                # (to_next), else a re-load of the last K step into its slot (the same bytes, landed before the
                # epilogue's loads go out)
                def _drain_step(g):
                    fi = None
                    _stage(
                        g,
                        (n_full * NB + (g + NB)) * t_step,
                        NB - 2,
                        True,
                        fence_if=fi,
                        zero_c=False,
                    )

                _in_step()
                for g in range_constexpr(UNROLL):
                    if g < n_drain:
                        _drain_step(g)
            elif const_expr(not HALF_GRID):
                _drain()

            if const_expr(HALF_GRID):
                a_hl = kgrp * 256 + lane16 * 16  # (the tile's first rows: no wave row offset)
                b_hl = wave * HN_REP * GEO[0] + kgrp * 256 + lane16 * 16
                sb_hl = wave * H_SB * SUPER_K + lane * 4

                # the next K step's B fragments, A fragments 0 / 1 and scale VGPRs, loaded during the step before
                # (loop-carried across revolutions)
                h_b = [fx.make_rmem_tensor(16, fx.Int32) for _ in range_constexpr(HN_REP)]
                h_a = [fx.make_rmem_tensor(16, fx.Int32) for _ in range_constexpr(2)]
                h_sa = [fx.make_rmem_tensor(1, fx.Int32) for _ in range_constexpr(H_SA)]
                h_sb = [fx.make_rmem_tensor(1, fx.Int32) for _ in range_constexpr(H_SB)]

                # (stage) -> the 4 operands' LDS bases (made once, before the K loop: the displacements of a step's
                # reads stay 16-bit DS offsets, so no address VALU between the WMMAs)
                h_ads = {}

                def _half_ad(stage):
                    return h_ads[stage]

                def _half_seed_thunks(stage):
                    """Producers of K step ``stage``'s seeds: its B fragments, A fragments 0 / 1, scale VGPRs."""
                    a_ad, b_ad, sa_ad, sb_ad = _half_ad(stage)
                    out = []
                    for j in range_constexpr(HN_REP):
                        out.append(lambda j=j: h_b[j].store(_load_frag(b_ad, j)))
                    for i in range_constexpr(H_SB):
                        out.append(
                            lambda i=i: h_sb[i].store(
                                Vec.from_elements([lds_load_b32(sb_ad, i * SUPER_K)[0]], fx.Int32)
                            )
                        )
                    for i in range_constexpr(H_SA):
                        out.append(
                            lambda i=i: h_sa[i].store(
                                Vec.from_elements([lds_load_b32(sa_ad, i * SUPER_K)[0]], fx.Int32)
                            )
                        )
                    for i in range_constexpr(2):
                        out.append(lambda i=i: h_a[i].store(_load_frag(a_ad, i)))
                    return out

                def _half_stage(stage, future_delta, fence_out, has_next):
                    """One 128-wide K step of a tile of <= tile_m / 2 rows on the 1 x 4 wave row (every output element
                    accumulates the same K steps in the same order as on the full grid): the wave's HM_REP x HN_REP
                    WMMAs, A fragment by A fragment, on the seeds the step before loaded; A fragment i + 2 comes in
                    3 WMMAs into fragment i's (past the last read of the registers it may take). Past the step's last
                    read: the full step's fence, barrier and refill, then the next step's seeds during the last two
                    A fragments' WMMAs (into registers of their own: the old seeds are still read)."""
                    refill = future_delta is not None
                    prepared = _prepare(stage, future_delta) if const_expr(refill) else None
                    a_ad = _half_ad(stage)[0]
                    bf = [h_b[j].load() for j in range_constexpr(HN_REP)]
                    sb_k = [h_sb[i].load()[0] for i in range_constexpr(H_SB)]
                    sa_k = [h_sa[i].load()[0] for i in range_constexpr(H_SA)]
                    af = {i: _rmem(h_a[i].load()) for i in range_constexpr(2)}
                    bt = [_rmem(v) for v in bf]
                    nxt = _half_seed_thunks((stage + 1) % UNROLL) if const_expr(has_next) else []
                    late = {}  # WMMA position -> the next step's seed loads after it
                    n_w = HM_REP * HN_REP
                    for k, t in enumerate(nxt):  # spread over the last two A fragments' WMMAs
                        late.setdefault(n_w - 2 * HN_REP + (k * 2 * HN_REP) // max(1, len(nxt)), []).append(t)
                    for i in range_constexpr(HM_REP):
                        for j in range_constexpr(HN_REP):
                            acc = c_frags[i * HN_REP + j]
                            fx.gemm(
                                (
                                    wmma_ru[_mma_reuse(RU, i * HN_REP + j, HM_REP, HN_REP, True)]
                                    if const_expr(RU)
                                    else wmma
                                )[j % 2][i % 2],
                                acc,
                                bt[j],
                                af[i],
                                acc,
                                scale_a=sb_k[j // 2],
                                scale_b=sa_k[i // 2],
                            )
                            if const_expr(j == 2 and i + 2 < HM_REP):
                                rocdl.sched_barrier(0)
                                af[i + 2] = _rmem(_load_frag(a_ad, i + 2))
                                rocdl.sched_barrier(0)
                            if const_expr(i == HM_REP - 3 and j == HN_REP - 1):
                                # every read of the slot has been issued (A's last fragment in the WMMAs before)
                                rocdl.sched_barrier(0)
                                rocdl.s_wait_dscnt(0)
                                rocdl.sched_barrier(0)
                                if const_expr(has_next):
                                    tdm_ops.tensor_wait(fence_out)
                                    rocdl.s_barrier_signal(_WG_BARRIER)
                                    rocdl.s_barrier_wait(_WG_BARRIER)
                                    if const_expr(refill):
                                        tdm_ops.tensor_load_2d(prepared)
                                rocdl.sched_barrier(0)
                            for t in late.get(i * HN_REP + j, []):
                                rocdl.sched_barrier(0)
                                t()
                                rocdl.sched_barrier(0)
                        del af[i]
                    rocdl.sched_barrier(0)

                def _half_kloop():
                    for st in range_constexpr(UNROLL):
                        h_ads[st] = (
                            _planar(BASE[0] + st * STAGE[0], a_hl),
                            _planar(BASE[1] + st * STAGE[1], b_hl),
                            _planar(BASE[2] + st * STAGE[2], lane * 4),
                            _planar(BASE[3] + st * STAGE[3], sb_hl),
                        )
                    if const_expr(sched & SCHED_NP_FIRST_SETS_C):
                        # (the prologue left the accumulators unset)
                        for cf in c_frags[: HM_REP * HN_REP]:
                            cf.store(Vec.filled(8, 0.0, fx.Float32))
                    for t in _half_seed_thunks(0):
                        t()
                    for rev in range(n_full):
                        rev_delta = rev * NB * t_step
                        for g in range_constexpr(UNROLL):
                            _half_stage(g, rev_delta + slot_delta[g], NB - 2, True)
                        if const_expr(use_cluster):
                            if (rev % CLUSTER_SYNC_REVS) == (CLUSTER_SYNC_REVS - 1):
                                cluster.cluster_barrier()
                    for g in range_constexpr(UNROLL):
                        if g < n_drain:
                            _half_stage(g, None, NB - 2 - g, g < UNROLL - 1)
                    rocdl.s_wait_dscnt(0)

            # ---- epilogue: accumulators -> rows in LDS (bf16 or fp32) -> 16-byte buffer stores; rows / columns past
            # M / N dropped
            accs = [] if const_expr(HALF_GRID) else [c_frags[i].load() for i in range_constexpr(n_acc)]
            if const_expr(not HALF_GRID):
                rocdl.s_wait_dscnt(0)

            def _rounds(ln):
                """(SCHED_P384) the write-back's rounds, for lane id ``ln``: ``stage(r)`` writes the
                wave's 32-row block r of C into its LDS from P384_TOP, ``store(r)`` sends it out by one TDM store."""
                l_off = (ln & 15) * P384_ROW + (ln >> 4) * 16
                n_cols = n_ext - wave_n * WN
                n_cols = (n_cols < WN).select(n_cols, fx.Int32(WN))
                n_cols = (n_cols > zero).select(n_cols, zero) * 2
                # (the stores' tile-invariant words and the staging addresses from opaque copies: made here, not held
                # across the K loop; a round's staging is one VGPR base plus DS offsets)
                blk0, ldc_t = _opq(lds0 + P384_TOP + wave * P384_PIECE), _opq(i32_ldc)
                v_blk0 = l_off + _opq(P384_TOP + wave * P384_PIECE)

                def store(r):
                    r0 = wave_m * WM + 32 * r
                    ext1 = m_ext - r0
                    ext1 = (ext1 < 32).select(ext1, fx.Int32(32))
                    ext1 = (ext1 > zero).select(ext1, zero)
                    g_at = c_addr + (fx.Int64(r0) * fx.Int64(ldc_t) + fx.Int64(wave_n * WN)) * 2
                    # (_tdm_group1(0, P384_ROW, 32, n_cols, ext1, ldc * 2, 0), its constant words as ints)
                    g1 = [
                        1 << 21,
                        (n_cols & 0xFFFF) << 16,
                        ((n_cols >> 16) & 0xFFFF) | ((ext1 & 0xFFFF) << 16),
                        ((ext1 >> 16) & 0xFFFF) | fx.Int32(P384_ROW << 16),
                        32,
                        ldc_t * 2,
                        0,
                        0,
                    ]
                    desc = _p384_desc([1, blk0 + 4 * r * P384_PIECE, *_addr_words(g_at)], g1)
                    tdm_ops.tensor_store_2d(desc, cache_policy=0)
                    # (the op reads its descriptor's SGPRs after it issues: none is rewritten before it has)
                    _llvm.inline_asm(
                        None,
                        [as_ir_value(desc.dgroup0), as_ir_value(desc.dgroup1)],
                        "s_wait_xcnt 0x0",
                        "s,s,~{memory}",
                        has_side_effects=True,
                    )
                    rocdl.sched_barrier(0)  # (one store's descriptor made at a time)

                def stage(r):
                    v_blk = v_blk0 + 4 * r * P384_PIECE
                    for wm in range_constexpr(2 * r, 2 * r + 2):
                        for wn in range_constexpr(n_rep):
                            h = accs[wm * n_rep + wn].to(fx.BFloat16)
                            at = v_blk + ((wm % 2) * 16 * P384_ROW + wn * 32)
                            fx.ptr_store(h.bitcast(fx.Int8), base_ptr + at)

                return stage, store

            if const_expr(P384):
                # every wave is past its reads of the slots: the next tile's first slot and its second slot's A /
                # scales load (their LDS is below P384_TOP) and C stages over the rest in four rounds of one 32-row
                # block a wave (its own rows, so no barrier between a block's staging and its TDM store) while the
                # next tile's expert table comes in; wave 1 loads the next tile's second B slot (round 0's LDS) once
                # every wave's round-0 store has read it. A wave's TENSORcnt across the seam, in order: wave 0 A0',
                # A1', s0, s1, s2, s3 (the next tile's waits: its start 5, its first K step 1); wave 1 B0', s0, s1,
                # s2, B1', s3; waves 2 and 3 as wave 0 (the next tile's descriptor is made here, past the K loop's
                # registers). SCHED_SLOT3_EARLY: waves 2 and 3 S0', S1', S2', s0, s1, s2, s3, the same waits; waves 0
                # and 1 load the third slot's A / B in the next tile's first K step (see _stage)
                gpu.barrier()

                def _k01():
                    dn = _desc(nd)
                    prep_n, t_step_n, _ = _make_prepare(dn, nd[8], zero, seam=True)
                    k0 = prep_n(0, zero)
                    tdm_ops.tensor_load_2d(k0)
                    if wave != 1:
                        tdm_ops.tensor_load_2d(prep_n(1, t_step_n))
                    if const_expr(S3E):  # (slot 2's scale slots: below P384_TOP, never staged over)
                        if wave >= 2:
                            # (slot 0's GROUP1, the same words: a second seam descriptor's opaque copies cost 6 SGPR
                            # spills on the 2 x 4 cluster)
                            lo2, hi2 = tdm_ops.add_addr_with_carry(dn[0], dn[1], fx.Int32(2) * t_step_n)
                            g02 = Vec.from_elements([_opq(1), dn[13], fx.Int32(lo2), fx.Int32(hi2)], fx.Int32)
                            tdm_ops.tensor_load_2d(tdm_ops.TDMDescriptor2D(as_ir_value(g02), k0.dgroup1))

                if more_tiles:
                    _k01()
                rocdl.sched_barrier(0)
                # (the lane id read here: the staging offsets are not hoisted out of the tile loop across the K loop)
                ln = fx.Int32(
                    _llvm.inline_asm(T.i32, [], "v_mbcnt_lo_u32_b32 $0, -1, 0", "=v", has_side_effects=True)
                )
                raw = _gm_table_loads(ln)
                _stage_round, _store = _rounds(ln)

                # (wave 1) the next tile's second B slot, its descriptor made here from opaque copies
                def _b1():
                    nb = list(nd)
                    # (blk_n, n_valid, expert: not merged with the first loads' descriptor)
                    for i in (3, 4, 5):
                        nb[i] = _opq(nb[i])
                    d1w = _owner(1, tuple(nb))
                    prep_b, t_step_b, _ = _make_prepare(d1w, nd[8], zero, seam=True)
                    tdm_ops.tensor_load_2d(prep_b(1, t_step_b))

                nn = None
                if const_expr(sched & SCHED_SEAM_PIPE):
                    # (each round's staging is 2 * n_rep DS writes: the wait leaves the next round's in flight;
                    # SCHED_SEAM_DECODE: the decode two tiles ahead past round 2's store, from the table loads above)
                    _stage_round(0)
                    for r in range_constexpr(1, 4):
                        _stage_round(r)
                        rocdl.s_wait_dscnt(2 * n_rep)
                        _store(r - 1)
                        if const_expr(r == 3 and sched & SCHED_SEAM_DECODE):
                            nn = _decode_p384(_gm_table_finish(ln, raw), nxt[2])
                    rocdl.s_wait_dscnt(0)
                else:
                    for r in range_constexpr(4):
                        _stage_round(r)
                        rocdl.s_wait_dscnt(0)
                        if const_expr(r < 3):
                            _store(r)
                if wave == 1:
                    tdm_ops.tensor_wait(2)  # (its round-0 store has read the LDS)
                    rocdl.s_barrier_signal(_WG_BARRIER)
                    rocdl.s_barrier_wait(_WG_BARRIER)
                    if more_tiles:
                        _b1()
                    rocdl.sched_barrier(0)
                    _store(3)
                else:
                    _store(3)
                    tdm_ops.tensor_wait(3)
                    rocdl.s_barrier_signal(_WG_BARRIER)
                    rocdl.s_barrier_wait(_WG_BARRIER)
                if const_expr(nn is not None):
                    return nn
                return ln, raw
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
                ldc_b = k_ldc * OB
                c_res = create_buffer_resource_from_addr(c_addr, num_records_bytes=m_ext * ldc_b)
                rr, cc = lane // 16, lane % 16  # read-back: chunk cc of the block's rows rr + 2 i
                col = wnb + cc * EPC
                lane_b = (col < n_ext).select((wmb + rr) * ldc_b + col * OB, m_ext * ldc_b)
                own = wave * (2 * PRIV_BLK)
                n_sync = m_rep
                nn = None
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
                        buffer_store(v, c_res, off, offset_is_bytes=True, cache_modifier=0)
                return rot_n
            if const_expr(not HALF_GRID):
                tdm_ops.tensor_wait(0)
                if const_expr(use_cluster):
                    cluster.cluster_barrier()  # no multicast into this LDS is still in flight
                else:
                    gpu.barrier()
            stg_off = zero
            if const_expr(persist):
                stg_off = last_phys * PITCH

            def _stage_half(acc_v):
                # (SCHED_HALF_GRID, a tile of <= tile_m / 2 rows: bf16) the 1 x 4 wave row's fragments
                for i in range_constexpr(HM_REP):
                    for j in range_constexpr(HN_REP):
                        h = acc_v[i * HN_REP + j].to(fx.BFloat16)
                        row, c0 = i * 16 + lane16, wave * (HN_REP * 16) + j * 16
                        if const_expr(sched & SCHED_EPI_TDM):
                            at = (
                                (c0 >> 7) * (tile_m * TDM_ROW_B)
                                + row * TDM_ROW_B
                                + ((c0 & 127) + kgrp * 8) * 2
                            )
                        else:
                            at = row * C_ROW_B + (c0 + kgrp * 8) * STG
                        fx.ptr_store(h.bitcast(fx.Int8), base_ptr + at)

            def _stage_full(acc_v):
                for wm in range_constexpr(m_rep):
                    for wn in range_constexpr(n_rep):
                        h = acc_v[wm * n_rep + wn]
                        row, col = wmb + wm * 16 + lane16, wnb + wn * 16 + kgrp * 8
                        h = h if const_expr(STG == 4) else h.to(fx.BFloat16)
                        if const_expr(sched & SCHED_EPI_TDM):
                            # three blocks of 128 columns, each tile_m rows of TDM_ROW_B (a fragment's 16 columns are
                            # one block's)
                            c0 = wnb + wn * 16
                            at = (
                                (c0 >> 7) * (tile_m * TDM_ROW_B)
                                + row * TDM_ROW_B
                                + ((c0 & 127) + kgrp * 8) * 2
                            )
                            fx.ptr_store(h.bitcast(fx.Int8), base_ptr + at)
                        else:
                            fx.ptr_store(h.bitcast(fx.Int8), base_ptr + stg_off + row * C_ROW_B + col * STG)

            if const_expr(HALF_GRID):

                def _epi_front(n):  # the accumulators once every load of the tile has landed in every partner
                    acc_v = [c_frags[i].load() for i in range_constexpr(n)]
                    rocdl.s_wait_dscnt(0)
                    tdm_ops.tensor_wait(0)
                    if const_expr(use_cluster):
                        cluster.cluster_barrier()  # no multicast into this LDS is still in flight
                    else:
                        gpu.barrier()
                    return acc_v

                # a tile of <= tile_m / 2 rows (a dead one too) on the half grid: the same loads, waits, barriers and
                # refills as the full grid's, so multicast partners on either grid stay in step. The K loop, the
                # epilogue's front and the staging are in one branch, so no accumulator leaves it
                if dec[2] <= fx.Int32(tile_m // 2):
                    _half_kloop()
                    _stage_half(_epi_front(HM_REP * HN_REP))
                else:
                    for group in _seed_thunks(0):
                        for thunk in group:
                            thunk()
                    _full_steady()
                    _drain()
                    _stage_full(_epi_front(n_acc))
            else:
                _stage_full(accs)
            gpu.barrier()
            if const_expr(sched & SCHED_EPI_TDM):
                # wave w stores rows 64 w .. 64 w + 63 of each block, then waits for its stores (the workgroup's end
                # frees the LDS they read). A store's rows are its LDS rows whole (TDM_ROW_B: the TDM store does not
                # skip LDS padding), the inner extent (<= 256 B) drops each row's padding and the columns past n_ext,
                # the outer one the rows past m_ext
                rw = tile_m // 4
                for cb in range_constexpr(3):
                    ext0 = n_ext - cb * 128
                    ext0 = (ext0 < 128).select(ext0, fx.Int32(128))
                    ext0 = (ext0 > zero).select(ext0, zero) * 2
                    ext1 = m_ext - wave * rw
                    ext1 = (ext1 < rw).select(ext1, fx.Int32(rw))
                    ext1 = (ext1 > zero).select(ext1, zero)
                    g_at = c_addr + (fx.Int64(wave * rw) * fx.Int64(i32_ldc) + fx.Int64(cb * 128)) * 2
                    lds_at = lds0 + cb * (tile_m * TDM_ROW_B) + wave * (rw * TDM_ROW_B)
                    g0 = Vec.from_elements([fx.Int32(1), lds_at, *_addr_words(g_at)], fx.Int32)
                    g1 = Vec.from_elements(
                        _tdm_group1(0, TDM_ROW_B, rw, ext0, ext1, i32_ldc * 2, 0), fx.Int32
                    )
                    desc = tdm_ops.TDMDescriptor2D(as_ir_value(g0), as_ir_value(g1))
                    tdm_ops.tensor_store_2d(desc)
                    # (the op reads its descriptor's SGPRs after it issues: none is rewritten before it has)
                    _llvm.inline_asm(
                        None,
                        [as_ir_value(desc.dgroup0), as_ir_value(desc.dgroup1)],
                        "s_wait_xcnt 0x0",
                        "s,s,~{memory}",
                        has_side_effects=True,
                    )
                tdm_ops.tensor_wait(0)
                return rot_n
            ldc_b = i32_ldc * OB
            c_res = create_buffer_resource_from_addr(c_addr, num_records_bytes=m_ext * ldc_b)
            # one column per lane, so the column mask is folded into the lane's base (past num_records, and every
            # later row of it too: dropped)
            lane_b = (c16 * EPC < n_ext).select(r0 * ldc_b + c16 * 16, m_ext * ldc_b)
            step_b = RPI * ldc_b
            N_IT = tile_m // RPI
            if const_expr(CB > 1):  # (tile_n 384: bf16) a row's column blocks one after the other
                lane_c = [
                    ((cb * CH + c16) * EPC < n_ext).select(r0 * ldc_b + (cb * CH + c16) * 16, m_ext * ldc_b)
                    for cb in range_constexpr(CB)
                ]
                for i in range_constexpr(N_IT):
                    if const_expr(i % GRP == 0):
                        rd = _planar(i * RPI * C_ROW_B, stg_off + r0 * C_ROW_B + c16 * 16)
                    for cb in range_constexpr(CB):
                        v = lds_load_b128(rd, (i % GRP) * RPI * C_ROW_B + cb * CH * 16)
                        buffer_store(v, c_res, lane_c[cb] + step_b * i, offset_is_bytes=True)
            for i in range_constexpr(N_IT if CB == 1 else 0):
                if const_expr(i % GRP == 0):
                    rd = _planar(i * RPI * C_ROW_B, stg_off + r0 * C_ROW_B + c16 * EPC * STG)
                off = lane_b + step_b * i
                v = lds_load_b128(rd, (i % GRP) * RPI * C_ROW_B)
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
            return rot_n

        if const_expr(persist):
            tab_rd = _planar(TAB_BASE, wave * TAB_WAVE + lane * 4) if const_expr(TAB_LDS) else None

            def _tab_park(tab):
                if const_expr(not TAB_LDS):
                    return tab
                for c, vals in enumerate(tab[0]):
                    for k, v in enumerate(vals):
                        at = TAB_BASE + (c * TAB_VALS + k) * WAVE * 4 + wave * TAB_WAVE + lane * 4
                        fx.ptr_store(Vec.from_elements([v], fx.Int32).bitcast(fx.Int8), base_ptr + at)
                return (None, *tab[1:])

            def _tab_load(tab):
                if const_expr(not TAB_LDS):
                    return tab
                chunks = [
                    tuple(
                        fx.Int32(lds_load_b32(tab_rd, (c * TAB_VALS + k) * WAVE * 4)[0])
                        for k in range_constexpr(TAB_VALS)
                    )
                    for c in range_constexpr((G + 31) // 32)
                ]
                return (chunks, *tab[1:])

            # persistent: cluster c (a workgroup without one) runs cluster tiles c, c + NC, ...; its workgroup
            # (lx, ly) takes tile (xg * cluster_m + lx, yg * cluster_n + ly) of cluster tile (xg, yg)
            c_id, n_cl = fx.Int32(bid_x) // cluster_m, fx.Int32(fx.grid_dim.x) // cluster_m
            lxp, lyp = fx.Int32(bid_x) % cluster_m, fx.Int32(bid_y)
            ntg = (k_n + (tile_n - 1)) // tile_n // cluster_n
            if const_expr(cluster_m == 1):  # the same order over the experts' m tiles
                gm_tab = _tab_park(_gm_table())
                n_m = gm_tab[1]
                n_tiles = n_m * ntg
                full = n_m // 32 * 32
                rem = n_m - full
                rem = (rem > zero).select(rem, fx.Int32(1))

                def _decode_lin(tau):
                    if const_expr(sched & SCHED_N_FIRST):
                        t, yg = tau // ntg, tau % ntg
                    else:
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

                def _decode_lin(tau, tab=None):  # (tab: SCHED_P384's table of this tile, else the parked one)
                    if const_expr(sched & SCHED_N_FIRST):
                        xg, yg = tau // ntg, tau % ntg
                    else:
                        head = tau < full * ntg
                        tail = tau - full * ntg
                        xg = head.select(tau // (RX * ntg) * RX + tau % RX, full + tail % rem)
                        yg = head.select((tau // RX) % ntg, tail // rem)
                    if const_expr(sched & SCHED_B_SPANS):
                        dec_t, same = _decode_gm_run(
                            _tab_load(gm_tab) if const_expr(tab is None) else tab,
                            xg,
                            lxp,
                            (yg * cluster_n + lyp) * tile_n,
                        )
                    else:
                        dec_t, same = _decode_gm(
                            _tab_load(gm_tab) if const_expr(tab is None) else tab,
                            xg * cluster_m + lxp,
                            (yg * cluster_n + lyp) * tile_n,
                            pair=True,
                        )
                    return (*dec_t, same)

            if const_expr(P384):

                def _decode_p384(tab, tau):
                    # (_decode_lin's order, B_SPANS or not, from this tile's table and opaque copies of the shape:
                    # none of it held across the K loop) the decode without its constants k0 = 0, klen, supers
                    n_mg_t = (tab[1] + (cluster_m - 1)) // cluster_m
                    ntg_t = (_opq(i32_n) + (tile_n - 1)) // tile_n // cluster_n
                    full_t = n_mg_t // RX * RX
                    rem_t = n_mg_t - full_t
                    rem_t = (rem_t > zero).select(rem_t, fx.Int32(1))
                    head = tau < full_t * ntg_t
                    tail = tau - full_t * ntg_t
                    xg = head.select(tau // (RX * ntg_t) * RX + tau % RX, full_t + tail % rem_t)
                    yg = head.select((tau // RX) % ntg_t, tail // rem_t)
                    lx_t, blk_n = (
                        _opq(fx.Int32(bid_x)) % cluster_m,
                        (yg * cluster_n + _opq(fx.Int32(bid_y))) * tile_n,
                    )
                    if const_expr(sched & SCHED_B_SPANS):
                        dec_t, same = _decode_gm_run(tab, xg, lx_t, blk_n)
                    else:
                        dec_t, same = _decode_gm(tab, xg * cluster_m + lx_t, blk_n, pair=True)
                    return (*dec_t[:6], same)

                def _full(d7):
                    return (*d7[:6], zero, i32_k, (i32_k + (SUPER_K - 1)) // SUPER_K, d7[6])

                n_iter = (n_tiles - c_id + (n_cl - 1)) // n_cl
                _end_unless_lt(c_id, n_tiles)
                # (past the table's loads, as in the plain persistent entry)
                if const_expr(sched & SCHED_NO_XDL_ARB_STALL):
                    rocdl.disable_xdl_arb_stall()
                if const_expr(use_cluster):
                    cluster.cluster_barrier()  # every partner resident before the first multicast
                p384_ad.append(_split_addrs())
                tab0 = _tab_load(gm_tab)
                d0 = _full(_decode_p384(tab0, c_id))
                d1 = _decode_p384(tab0, (fx.Int32(1) < n_iter).select(c_id + n_cl, c_id))
                prep0, t_step0, _ = _make_prepare(_desc(d0), d0[8], zero)
                # the first tile's first two slots, in a later tile's TENSORcnt order (the write-back before it: 16-byte
                # stand-ins)
                if wave == 1:
                    tdm_ops.tensor_load_2d(prep0(0, zero))
                    for _ in range_constexpr(3):
                        tdm_ops.tensor_load_2d(_dummy_desc())
                    tdm_ops.tensor_load_2d(prep0(1, t_step0))
                    tdm_ops.tensor_load_2d(_dummy_desc())
                else:
                    tdm_ops.tensor_load_2d(prep0(0, zero))
                    tdm_ops.tensor_load_2d(prep0(1, t_step0))
                    if const_expr(S3E):  # (waves 2 and 3: slot 2's scales, as _k01 loads them)
                        if wave >= 2:
                            tdm_ops.tensor_load_2d(prep0(2, fx.Int32(2) * t_step0))
                    for _ in range_constexpr(4):
                        tdm_ops.tensor_load_2d(_dummy_desc())
                # a tile's decode two iterations ahead, from the table its write-back reloads (no table VGPRs across
                # the K loop)
                cur, nxt = d0[:6] + d0[9:], d1
                for it in range(n_iter):
                    more_tiles = it + 1 < n_iter
                    if const_expr(sched & SCHED_SEAM_DECODE):  # (the decode inside the write-back)
                        nn = _tile(
                            _full(cur),
                            zero,
                            (_full(nxt), more_tiles, (it + 2 < n_iter).select(c_id + (it + 2) * n_cl, c_id)),
                        )
                    else:
                        ln, raw = _tile(_full(cur), zero, (_full(nxt), more_tiles))
                        nn = _decode_p384(
                            _gm_table_finish(ln, raw), (it + 2 < n_iter).select(c_id + (it + 2) * n_cl, c_id)
                        )
                    cur, nxt = nxt, nn
                tdm_ops.tensor_wait(0)  # (the last stores read this workgroup's LDS)
            else:
                n_iter = (n_tiles - c_id + (n_cl - 1)) // n_cl
                # a cluster with no tile (uniform over it)
                _end_unless_lt(c_id, n_tiles)
                # (past the tables' loads: ahead of them, their scalar loads become vector loads)
                if const_expr(sched & SCHED_NO_XDL_ARB_STALL):
                    rocdl.disable_xdl_arb_stall()
                if const_expr(use_cluster):
                    cluster.cluster_barrier()  # every partner resident before the first multicast
                d0 = _decode_lin(c_id)
                prep0, t_step0, _ = _make_prepare(_desc(d0), d0[8], zero)
                for i in range_constexpr(NB):
                    tdm_ops.tensor_load_2d(prep0(i, fx.Int32(i) * t_step0))
                rot = zero
                for it in range(n_iter):
                    tau = c_id + it * n_cl
                    more_tiles = it + 1 < n_iter
                    nxt_tau = more_tiles.select(tau + n_cl, tau)
                    rot = _tile(_decode_lin(tau), rot, (_decode_lin(nxt_tau), more_tiles))
        else:
            if const_expr(sched & SCHED_NO_XDL_ARB_STALL):
                rocdl.disable_xdl_arb_stall()
            _tile(dec, 0)

    # Launch: grid.x runs up to 32 M tiles (a power of two dividing them), grid.y the N tiles, grid.z the M chunks
    # (the m tiles of all experts, at most ceil(M / tile_m) + G; persistent: n_cus workgroups).
    gx = (i32_m + (tile_m - 1)) // tile_m + G
    gx = (gx + (cluster_m - 1)) // cluster_m * cluster_m
    gy = ((i32_n + (tile_n - 1)) // tile_n + (cluster_n - 1)) // cluster_n * cluster_n
    pow2 = gx & -gx
    capped = (pow2 < 32).select(pow2, fx.Int32(32))
    m_run = ((gx > 32) & (pow2 >= 8) & ((capped % cluster_m) == 0)).select(capped, gx)
    grid = (m_run, gy, gx // m_run)
    if const_expr(persist):  # n_cus workgroups in clusters along x
        n_cl = n_cus // (cluster_m * cluster_n)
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
