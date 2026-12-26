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

"""MXFP8 variable-K GEMM mainloop for gfx1250, the routed experts' weight gradient: ``out[g] (+)= (a * sa)[:, T_g] @
(b * sb)[:, T_g]^T`` over expert g's tokens ``T_g = [offs[g], offs[g + 1])``, fp32 accumulation, ``out`` bf16 or fp32,
optionally ``out += result`` (beta = 1, rounded once).

The operand layout is the harness's (``grouped_gemm/_harness/grouped_gemm_mxfp8_blocked_variable_k.py``): E4M3 in 16x16
blocks ``[rows/16][T/16][16][16]`` (each block's 256 bytes contiguous: a K step of 16 rows is one 2 KiB TDM row), one
E8M0 scale byte per 32 tokens packed ``[ceil(rows/32)][T/128][32][4]``; an expert's tokens start at a multiple of 128.
Rows of ``a`` past M in its last block feed only output rows past M, which are not stored. A half last K step (kpair 2, an
odd count of 128 tokens) loads whole block rows of ``a`` and ``b``, 2048 B past their last one (the TDM clamps the data,
not the addressing): ``entry.py`` runs it only where the storage holds that slack, else kpair 1, which has no partial
step.

The mainloop is aiter's gfx1250 tile: 2x2 waves of up to 128x128, ``v_wmma_scale_f32_16x16x128_f8f6f4`` with one
scale VGPR feeding two WMMAs, ``num_buffers`` LDS slots of ``kpair`` 128-wide K steps filled by per-wave TDM
descriptors (wave 0: A, 1: B, 2: A scales, 3: B scales), a split signal / wait barrier per slot, cluster multicast
of the shared tiles. Added here: A in 16x16 blocks like B, mx32 scales, M / N / K tails by TDM out-of-bounds
zero fill (a half last K step loads half rows), an LDS-staged epilogue with 16-byte buffer stores, beta = 1 (the
old C fetched during the last K step where it fits), persistent workgroups and the experts (a tile belongs to one,
whose tokens give its K range; an empty one runs one zero-extent K step). The tuned configurations (``config.py``) add
a 256x384 tile (2x2 waves of 128x192: its K step streams B in three groups past the two A halves; ``SCHED_VK384``), a
per-wave epilogue staging (``epi_priv``) with a slot ring that keeps loading across tiles (``refill_next``), and
scheduling variants (``SCHED_*``), none of which changes what is computed.
"""

from __future__ import annotations

import flydsl.compiler as flyc
import flydsl.expr as fx
from flydsl._mlir import ir
from flydsl._mlir.dialects import arith as _arith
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
    SCHED_A1_IN_Q0,
    SCHED_ASYNC_STORES,
    SCHED_CARRY_DECODE,
    SCHED_CONST_SHAPE,
    SCHED_DRAIN_NO_FENCE,
    SCHED_EPI_DECODE,
    SCHED_FIRST_REV_SETS_C,
    SCHED_FIRST_STEP_SETS_C,
    SCHED_KEEP_STORE_REGS,
    SCHED_MC_STD_TIMEOUT,
    SCHED_MMA_REUSE,
    SCHED_NO_XDL_ARB_STALL,
    SCHED_NT_STORES,
    SCHED_ONE_ORDER,
    SCHED_PIN_LOADS,
    SCHED_PROLOGUE_CLUSTER,
    SCHED_Q1_SIGNAL,
    SCHED_RING_NO_BARRIER,
    SCHED_RING_SEEDS,
    SCHED_RING_SYNC,
    SCHED_SEED_PAIRS,
    SCHED_STAGE_AHEAD,
    SCHED_STATIC_SLOTS,
    SCHED_TDM_COUNT,
    SCHED_TDM_STORES,
    SCHED_VK384,
    SCHED_VK384_LATE,
    SCHED_WG_B0_SETS,
    SCHED_WG_DEFER,
)

WAVE = 32
WMMA_K = 128  # K per WMMA = per scale word (4 E8M0 bytes)
C_PAD_B = 16  # bytes after every row of the epilogue's C staging
LDS_BYTES = 320 * 1024
CLUSTER_SYNC_REVS = 8  # a cluster barrier every this many pipeline revolutions keeps multicast partners close
# 256 x 384 (the B-split step): WMMAs between the last read of a fragment's (a scale VGPR's) registers and the load
# into them; a load right after the WMMA that reads them waits for the whole matrix pipe
B384_DEFER = 3
B384_DEFER_S = 2
# (SCHED_WG_DEFER) the plain 256-wide K step: the same deferral for the operand its last quadrant spans
WG_DEFER = 3
ON_RING = 1 << 8  # (refill_next) a flag above the slot rotation: the tile's first K steps came in on the ring
# (SCHED_VK384) a persistent 256 x 384 workgroup's LDS: per operand (A, B, SA, SB) the offsets of its three slots. Below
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


def _persist_clusters(M, N, G, tile_m, tile_n, cm, cn, n_cus):
    """(SCHED_CONST_SHAPE) the cluster count of a persistent variable-K launch, as ``_launch_gemm_mxfp8``'s grid."""
    m_tiles, n_tiles = -(-M // tile_m), -(-N // tile_n)
    return min(n_cus // (cm * cn), -(-m_tiles // cm) * -(-n_tiles // cn) * G)


def _p384_bases(reach):
    """(SCHED_VK384) per operand: each slot's (LDS base offset, displacement), the slots sharing a base where their reads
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
    beta1: Constexpr[bool],
    c_early: Constexpr[bool],
    persist: Constexpr[bool],
    n_cus: Constexpr[int],
    epi_priv: Constexpr[bool],
    refill_next: Constexpr[bool],
    sched: Constexpr[int],
    device: Constexpr[
        int
    ],  # not read: a compiled launcher runs on one GPU only, so each GPU compiles its own
    # (SCHED_CONST_SHAPE) the call's M, N and ldc
    cs_m: Constexpr[int] = 0,
    cs_n: Constexpr[int] = 0,
    cs_ldc: Constexpr[int] = 0,
    # beta = 1 through the fp32 staging (fp32 out, or bf16 without c_early): the old C of this many store
    # iterations is loaded before their adds and stores. The loads and stores share one buffer, so the compiler
    # keeps them in program order; one at a time, every iteration waits a memory round trip.
    acc_batch: Constexpr[int] = 32,
):
    """``arg_g0``: the token offsets of the experts (int64, G + 1); ``arg_g1``: unused, any valid pointer (it keeps the
    kernel argument layout this kernel was tuned with). ``c_early`` (beta = 1 into bf16, kpair 2, whole N tiles): the old
    C tile comes into the free A + B slot during the last K step. ``persist`` (2 slots of kpair 2, bf16 staging, or
    ``epi_priv``): ``n_cus`` workgroups, each loading its next tile during the stores. ``epi_priv`` (persistent, into
    bf16 without beta = 1, kpair 1): every wave stages its C rows 16 at a time in private blocks past the slots and stores
    whole rows from there, so the next tile's loads go into the slots at the epilogue's start. ``refill_next``
    (epi_priv): where a tile and the next have >= NB K steps each, the refills past the tile's last K step (its last
    revolution and its drain) load the next tile's first NB K steps into the slots they free. ``sched``: the ``SCHED_*``
    bits (scheduling only: the same results)."""
    # tile_m: 2 waves of a multiple of 32 rows (one scale VGPR per 32 rows, quadrants of an even 16-row count);
    # tile_n: the epilogue's 16-byte chunks of a row must tile the 128 lanes (384: in three column blocks)
    assert tile_m % 64 == 0 and 64 <= tile_m <= 384 and tile_n in (128, 256, 384)
    # (SCHED_VK384) the persistent variable-K wgrad on 256 x 384 tiles, with static slots
    VK384 = bool(sched & SCHED_VK384)
    PBASE = VK384  # the 256 x 384 plan: three unevenly spaced slots, the C staging above them
    assert tile_n != 384 or (
        tile_m == 256
        and kpair == 1
        and num_buffers in (2, 3)
        and (not persist or PBASE)
        and not out_f32
        and not beta1
    )
    assert kpair in (1, 2) and num_buffers in (2, 3, 4)
    assert not c_early or (beta1 and not out_f32 and kpair == 2)
    assert (
        not persist or epi_priv or num_buffers == 2 and kpair == 2 and not out_f32 and (c_early or not beta1)
    )
    assert not epi_priv or (persist and not beta1 and not out_f32 and kpair == 1 and (tile_n == 256 or VK384))
    # (SCHED_VK384) static slots, so the protected region and the C staging do not move with the tile's K step
    # count (a runtime value under variable K); the write-back is four TDM stores a wave, so no private blocks
    assert not VK384 or all(
        (
            persist,
            epi_priv,
            not refill_next,
            (tile_m, tile_n, num_buffers, kpair) == (256, 384, 3, 1),
            sched & SCHED_STATIC_SLOTS,
            not sched & (SCHED_ASYNC_STORES | SCHED_TDM_STORES | SCHED_TDM_COUNT),
            not sched & (SCHED_FIRST_STEP_SETS_C | SCHED_FIRST_REV_SETS_C),
            not out_f32,
            not beta1,
        )
    )
    assert not refill_next or epi_priv
    assert not sched & SCHED_ASYNC_STORES or epi_priv
    assert not sched & SCHED_TDM_STORES or sched & SCHED_ASYNC_STORES
    assert not sched & SCHED_TDM_COUNT or (sched & SCHED_TDM_STORES and refill_next and kpair == 1)
    assert not sched & SCHED_RING_NO_BARRIER or refill_next
    # the prologue's barrier fences the ring's loads that a drain without the fence leaves in flight
    assert not (sched & SCHED_DRAIN_NO_FENCE and sched & SCHED_RING_NO_BARRIER)
    # (the plain steady loops of the two wave parities, each with its first revolution peeled; a tile without one
    # runs SCHED_FIRST_STEP_SETS_C's drain, so no path merges the accumulators' zeros)
    assert not sched & SCHED_FIRST_REV_SETS_C or (refill_next and sched & SCHED_FIRST_STEP_SETS_C)
    G, NB, KPAIR = n_groups, num_buffers, kpair
    # (SCHED_TDM_COUNT) the TDM op between a tile's ring loads and its first refill: the previous epilogue's store
    TDM_ADJ = 1 if sched & SCHED_TDM_COUNT else 0
    CSHAPE, RING_SEEDS = bool(sched & SCHED_CONST_SHAPE), bool(sched & SCHED_RING_SEEDS)
    assert not CSHAPE or all((persist, epi_priv, n_groups <= 32, cs_m > 0, cs_n > 0, cs_ldc >= cs_n))
    assert not RING_SEEDS or all((refill_next, sched & SCHED_RING_NO_BARRIER))
    CS_NCL = (
        _persist_clusters(cs_m, cs_n, n_groups, tile_m, tile_n, cluster_m, cluster_n, n_cus)
        if const_expr(CSHAPE)
        else 0
    )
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
    if PBASE:
        assert STAGE == (32768, 49152, 1024, 1536)
        ARENA = LDS_BYTES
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
    # the B-split step (tile_n 384): the B groups (n_rep fragments: 4 / 4 / 4) against the two A halves
    GB = (n_rep // 3,) * 3 if tile_n == 384 else None
    # B0's scale VGPRs in the seeds
    NSB0 = GB[0] // 2 - 1 if GB is not None else None
    # (SCHED_WG_DEFER, with SCHED_WG_B0_SETS and SCHED_A1_IN_Q0; one order for every wave and K step, quadrants of
    # 4 x 4 WMMAs) the plain K step's last quadrant B-slow, the next step's B seed groups read WG_DEFER WMMAs past the
    # last read of the registers they take, B0's last group in a register set of its own per K-step parity, A1 read
    # during the first quadrant; the next step's scale seeds read in pairs, the slot-free signal inside the second
    # quadrant
    WGD = bool(sched & SCHED_WG_DEFER)
    assert WGD == bool(sched & SCHED_WG_B0_SETS) == bool(sched & SCHED_A1_IN_Q0)
    assert not WGD or GB is None and sched & SCHED_ONE_ORDER and UNROLL % 2 == 0
    SEED_PAIRS, Q1_SIG = bool(sched & SCHED_SEED_PAIRS), bool(sched & SCHED_Q1_SIGNAL)
    assert not (WGD or SEED_PAIRS or Q1_SIG) or (WGD and half_m == half_n == 4)
    RU = bool(sched & SCHED_MMA_REUSE)
    EPI_DEC = bool(sched & SCHED_EPI_DECODE)
    assert not EPI_DEC or all((refill_next, CSHAPE, sched & SCHED_CARRY_DECODE, sched & SCHED_TDM_STORES))
    assert VK384 == bool(sched & SCHED_VK384_LATE)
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
        f"gemm_mxfp8_gfx1250_vark{G}_t{tile_m}x{tile_n}_nb{NB}_kp{KPAIR}"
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
        k_m, k_n, k_ldc = i32_m, i32_n, i32_ldc
        if const_expr(CSHAPE):
            k_m, k_n, k_ldc = cs_m, cs_n, cs_ldc

        def _table(arg):  # an offsets table (int64 [G + 1]) as a buffer resource
            return create_buffer_resource_from_addr(fx.Int64(fx.ptrtoint(arg)), num_records_bytes=8 * (G + 1))

        def _addr_words(addr):  # the address words of a TDM descriptor: lo, hi | type
            return [fx.Int32(addr), fx.Int32(addr >> 32) | fx.Int32(-(1 << 31))]

        def _opq(v):
            """(SCHED_VK384) an SGPR copy of ``v`` that LLVM cannot hoist out of the tile loop, nor anything computed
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

        if const_expr(G <= 32):
            # the experts' token offsets, lane e holding offs[e] / offs[e + 1] (read once; a tile then needs no load)
            rs_vk = _table(arg_g0)
            vk_tab = (
                fx.Int32(buffer_load(rs_vk, lane * 2, vec_width=1, dtype=T.i32)),
                fx.Int32(buffer_load(rs_vk, lane * 2 + 2, vec_width=1, dtype=T.i32)),
            )

        def _decode_vk(bx, by, e):
            """Output tile (bx, by) of expert e over its tokens [offs[e], offs[e + 1])."""
            blk_m, blk_n = bx * tile_m, by * tile_n
            if const_expr(G <= 32):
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
            return blk_m, blk_m, k_m - blk_m, blk_n, k_n - blk_n, e, k0, klen, supers

        if const_expr(not persist):
            dec = _decode_vk(fx.Int32(bid_x), fx.Int32(bid_y), fx.Int32(bid_z))
        a_mask = b_mask = 0
        if const_expr(use_cluster):
            lx = fx.Int32(rocdl.cluster_workgroup_id_x())
            ly = fx.Int32(rocdl.cluster_workgroup_id_y())
            # flat id in the cluster = x + y * cluster_m; A is shared along y (same M tile), B along x
            a_mask = fx.Int32(sum(1 << (y * cluster_m) for y in range(cluster_n))) << lx
            b_mask = fx.Int32((1 << cluster_m) - 1) << (ly * cluster_m)
        if const_expr(CSHAPE):  # (wave 0: A, 1: B, 2: A scales, 3: B scales)
            o_ptr = (wave == 1).select(fx.Int64(fx.ptrtoint(arg_b)), fx.Int64(fx.ptrtoint(arg_a)))
            o_ptr = (wave == 2).select(fx.Int64(fx.ptrtoint(arg_sa)), o_ptr)
            o_ptr = (wave == 3).select(fx.Int64(fx.ptrtoint(arg_sb)), o_ptr)
            o_mask = (wave_n == 1).select(fx.Int32(b_mask), fx.Int32(a_mask))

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
            if const_expr(CSHAPE):  # (every row stride is the K argument; this wave's operand)
                ld, mask = i32_k, o_mask
            pad = 0
            eoff = fx.Int64(0)
            if const_expr(w < 2):  # [R/16][K * 16]: one TDM row per 16 rows
                rows, row0, rows_valid = rows // 16, blk // 16, (rows_valid + 15) // 16
                inner = step = SUPER_K * 16
                total, kb, ld = klen * 16, k0 * 16, ld * 16
            else:  # [R/32][K/128][32][4] (variable-K token offsets are multiples of 128)
                rows, inner = rows // 32, SUPER_K
                step, total, row0 = SUPER_K, (klen + 127) // 128 * 128, blk // 32
                rows_valid, kb = (rows_valid + 31) // 32, k0
            ext1 = (rows_valid > zero).select(rows_valid, zero)
            addr = (
                (o_ptr if const_expr(CSHAPE) else fx.Int64(fx.ptrtoint(ptr)))
                + eoff
                + fx.Int64(row0) * fx.Int64(ld)
                + fx.Int64(kb)
            )
            early = not sched & SCHED_MC_STD_TIMEOUT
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
            c_early / persistent: loads past the last K step (re-loads of it) go into the last step's own slot (the
            same bytes), never into the free slot (the old C, or the next tile's first loads, go there).
            ``nxt`` (refill_next): (the next tile's descriptor words, whether its first K steps load on the ring)."""
            t_lo, t_hi, t_lds, t_lds_step, t_step, t_total = d[:6]
            t_g10, t_g12_hi, t_g13, t_g14, t_g15, t_g10h, t_g13h = d[6:13]
            last_delta = (supers - 1) * t_step
            last_slot = (supers - 1) % NB

            def _prepare(slot, delta, drain_past=False):
                if const_expr(PBASE):
                    # (a constant slot of the three. K is the expert's token count, so the last revolution's refills and
                    # the seam's loads for a short next tile can be past the last K step: those are a 16-byte stand-in
                    # into this wave's P384_DUMMY bytes, one row of the last step's address without multicast, not a
                    # re-load of that step into its slot -- the queue keeps its shape and no slot is re-written behind
                    # a later load. ``seam``: the next tile's loads made in this tile's seam, from opaque copies)
                    lds = (t_lds, t_lds_step, d[13])[slot]
                    total = t_total
                    g10, g13, g14 = t_g10, t_g13, t_g14
                    if const_expr(VK384):
                        past = delta > last_delta
                        delta = past.select(last_delta, delta)
                        lds = past.select(lds0 + P384_DUMMY + wave * 16, lds)
                        g10 = past.select(t_g10 & fx.Int32(-65536), t_g10)
                        g13 = past.select((t_g13 & 0xFFFF) | fx.Int32(16 << 16), t_g13)
                        g14 = past.select(fx.Int32(1), t_g14)
                        if const_expr(k_tail):
                            total = t_total - delta
                            total = (total > zero).select(total, zero)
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
                    jn = to_next if const_expr(drain_past) else past & to_next
                    if const_expr(drain_past):
                        slot = to_next.select(fx.Int32(slot), last_slot)
                        delta = to_next.select(delta - supers * t_step, last_delta)
                    else:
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
            """(SCHED_VK384) an LDS address the register allocator keeps live (an asm result cannot be rematerialized)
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
        if const_expr(sched & SCHED_FIRST_STEP_SETS_C):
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
        # (SCHED_WG_B0_SETS) B0's last fragment group, even / odd K steps
        own_b = [fx.make_rmem_tensor(16, fx.Int32) for _ in range_constexpr(2)] if const_expr(WGD) else None
        # (SCHED_WG_DEFER) two sets, the even and the odd K steps': a step's seed reads then write neither a scale
        # VGPR it still reads (which costs a copy) nor one its last WMMAs just read (a whole-pipe wait). UNROLL is
        # even, so the two sets alternate across the loop's back edge too
        seed_sa = [
            [fx.make_rmem_tensor(1, fx.Int32) for _ in range_constexpr(N_SA)]
            for _ in range_constexpr(2 if WGD else 1)
        ]
        seed_sb = [
            [fx.make_rmem_tensor(1, fx.Int32) for _ in range_constexpr(N_SB)]
            for _ in range_constexpr(2 if WGD else 1)
        ]

        def _chain(d, pos, t):
            d.setdefault(pos, []).append(t)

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
            """(m_ext, n_ext, c_addr) of output tile ``dec``: rows / columns past M / N are dropped by the stores
            (and not read by the old-C loads)."""
            _, out_row0, m_valid, blk_n, n_valid, expert, _, _, _ = dec[:9]
            m_ext = (m_valid < tile_m).select(m_valid, fx.Int32(tile_m))
            m_ext = (m_ext > zero).select(m_ext, zero)
            n_ext = (n_valid < tile_n).select(n_valid, fx.Int32(tile_n))
            c_addr = (
                fx.Int64(fx.ptrtoint(arg_c)) + (fx.Int64(out_row0) * fx.Int64(k_ldc) + fx.Int64(blk_n)) * OB
            )
            c_addr = c_addr + fx.Int64(expert) * fx.Int64(k_m) * fx.Int64(k_ldc) * OB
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

        def _dummy_desc():
            """(SCHED_VK384) a 16-byte TDM load into this wave's stand-in LDS: one TENSORcnt op where a tile has none of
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
            """(SCHED_VK384) a seam's TDM descriptor whose constant words (Python ints) are opaque SGPR copies: LLVM does
            not hoist them out of the tile loop as VGPR vectors held across the K loop."""
            g0 = Vec.from_elements([_opq(w) if isinstance(w, int) else w for w in g0], fx.Int32)
            g1 = Vec.from_elements([_opq(w) if isinstance(w, int) else w for w in g1], fx.Int32)
            return tdm_ops.TDMDescriptor2D(as_ir_value(g0), as_ir_value(g1))

        def _c_pre_load(dec):
            """c_pre (wave 3): the first ``c_pre`` rows of tile ``dec``'s old C into their own LDS."""
            m_ext, _, c_addr = _c_geo(dec)
            _load_c(lds0 + PRE_BASE, c_addr, c_pre, m_ext)

        p384_ad = []  # (SCHED_VK384) the B-split step's read addresses, made before the tile loop

        def _tile(dec, rot, nxt=None, ahead=None):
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
            if const_expr(PBASE):  # (the B-split step reads through _split_addrs)
                addr_a, addr_b, addr_sa, addr_sb = (
                    [None] * UNROLL,
                    [None] * UNROLL,
                    [None] * UNROLL,
                    [None] * UNROLL,
                )
            else:
                addr_a, addr_b, addr_sa, addr_sb = _stage_addrs(rot)
            for cf in c_frags:
                cf.store(Vec.filled(8, 0.0, fx.Float32))

            # (the B-split step) per operand and stage: (LDS base, displacement); SCHED_VK384: made once, before the tile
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

                # (the B-split step: the scales of A0 and B0 only, a K step loads the others where they are needed,
                # and B0's last fragment and scale VGPR itself)
                assert not WGD or parity == 0
                sa_s, sb_s = seed_sa[stage % len(seed_sa)], seed_sb[stage % len(seed_sb)]
                head = [_scale(sa_s, ad_sa, i) for i in range_constexpr(N_SA if GB is None else N_SA // 2)]
                head += [_scale(sb_s, ad_sb, i) for i in range_constexpr(N_SB if GB is None else NSB0)]
                a_th = [
                    (lambda i=i: seed_a[i].store(_load_frag(ad_a[stage][0], i, ad_a[stage][1])))
                    for i in range_constexpr(half_m)
                ]
                b_dst = seed_b[: half_n - 1] + [own_b[stage % 2]] if const_expr(WGD) else seed_b
                b_th = [
                    (lambda i=i: b_dst[i].store(_load_frag(ad_b[stage][0], i, ad_b[stage][1])))
                    for i in range_constexpr(GB[0] - 1 if GB is not None else half_n)
                ]
                if const_expr(WGD):
                    # (B0's last group goes into the other parity's registers: with the early seeds)
                    return head + a_th + b_th[-1:], b_th[:-1]
                return (head + a_th, b_th) if parity == 0 else (head + b_th, a_th)

            def _stage(
                stage,
                future_delta,
                fence_out,
                has_next,
                parity=0,
                more=None,
                fence_if=None,
                zero_c=False,
                drain_past=False,
            ):
                """One 128-wide K step: four quadrants of the wave tile, at most three fragment groups live; the
                second-half fragments of this step and the first half of the next are read in between the WMMAs.
                At a slot's last step the slot is refilled with the K offset ``future_delta`` (None: not).
                ``more`` (drain): whether a later step runs, else its slot fence and barrier are skipped.
                ``fence_if`` (refill_next drain, SCHED_DRAIN_NO_FENCE): whether the barrier also fences the loads of the
                next K step (False: never, the next tile's prologue does; None: always). ``zero_c``: the step's WMMAs
                write the accumulators (the tile's first K step, SCHED_FIRST_STEP_SETS_C / SCHED_FIRST_REV_SETS_C).
                ``drain_past`` (SCHED_EPI_DECODE, the drain): the refill is past the tile's last K step."""
                next_stage, future_slot, boundary = (
                    (stage + 1) % UNROLL,
                    stage // KPAIR,
                    stage % KPAIR == KPAIR - 1,
                )
                sa_cur, sb_cur = seed_sa[stage % len(seed_sa)], seed_sb[stage % len(seed_sb)]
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
                if const_expr(WGD):
                    b0 = seed_b[: half_n - 1] + [own_b[stage % 2]]
                rocdl.sched_barrier(0)
                refill = boundary and future_delta is not None
                prepared = _prepare(future_slot, future_delta, drain_past) if const_expr(refill) else None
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
                        if const_expr(pos in produce and sched & SCHED_PIN_LOADS):
                            rocdl.sched_barrier(0)
                            for thunk in produce[pos]:
                                thunk()
                            rocdl.sched_barrier(0)
                        elif const_expr(pos in produce):
                            for thunk in produce[pos]:
                                thunk()
                        if const_expr(pos == last and not sched & SCHED_PIN_LOADS):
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

                def _quad_b(wm0, wn0, act, wt, produce, pre=None):
                    # (the B-split step) a B-slow quadrant whose thunks stay where they are: a load into the
                    # registers of a fragment last read just before it is not hoisted above those reads
                    if const_expr(pre is not None):
                        pre()
                    for pos in range_constexpr(len(act) * len(wt)):
                        i, j = pos % len(act), pos // len(act)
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
                    if const_expr(SEED_PAIRS):
                        # (the 8 scale reads four at a time, A's and B's, so LLVM pairs them into
                        # ds_load_2addr_b32; the 5 fragment groups two at a time after the next WMMAs)
                        p = slack + (i // 4 if i < 8 else 2 + (i - 8) // 2)
                    else:
                        p = slack + i
                    if p < n_slots:
                        _chain(q2, p, t)
                    else:
                        _chain(q3, min(p - n_slots, n_slots - 1), t)
                if const_expr(WGD):
                    # (the last quadrant takes B's groups in turn: group i is last read at its WMMA
                    # half_m * (i + 1) - 1, and its seed read comes WG_DEFER WMMAs on)
                    for i, t in enumerate(tail):
                        _chain(q3, half_m * (i + 1) - 1 + WG_DEFER, t)
                else:
                    for i, t in enumerate(tail):
                        # ... and the last fragment group's reuse slots at the end of Q3
                        _chain(q3, n_slots - len(tail) + i, t)

                def fence():
                    rocdl.sched_barrier(0)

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
                    def _sc(lst, w, i):
                        def load():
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
                    _at(s0, _sc(sb_k, 3, nsb))
                    _at(s0, _fr(1, None, GB[0] - 1, GB[0] - 1))
                    for i in range_constexpr(N_SA // 2, N_SA):
                        _at(s0 + i - N_SA // 2, _sc(sa_k, 2, i))
                    for j in range_constexpr(half_m):
                        _at(s0 + j, _fr(0, "a1", j, half_m + j))
                    for g, (key, o) in enumerate((("b1", b1o), ("b2", b2o))):  # B1 / B2 into B0's / B1's
                        q0 = (1 + 2 * g) * nq
                        for k in range_constexpr(GB[1 + g] // 2):  # (a B scale VGPR serves two fragments)
                            _at(q0 + _end(2 * k + 1) + DS, _sc(sb_k, 3, o // 2 + k))
                        for j in range_constexpr(GB[1 + g]):
                            _at(q0 + _end(j) + DF, _fr(1, key, j, o + j))
                    a0_end = 4 * nq + nq - half_m  # (A0 fragment i is last read at a0_end + i)
                    _at(a0_end + DF - 4, _sig)
                    _at(a0_end + DF, _wait_refill)
                    for i, t in enumerate(a_seed):
                        _at(a0_end + i + DF, t)
                    # (A0's scale VGPR i: its fragments 2 i, 2 i + 1)
                    for i, t in enumerate(head[: N_SA // 2]):
                        _at(max(a0_end + 2 * i + 1 + DS, a0_end + DF), t)
                    for k, t in enumerate(head[N_SA // 2 :]):  # B0 into B2's
                        _at(5 * nq + _end(2 * k + 1) + DS, t)
                    for j, t in enumerate(tail):
                        _at(5 * nq + _end(j) + DF, t)
                    _quad_b(0, 0, a0, b0, qs[0])
                    _quad_b(half_m, 0, nxt["a1"], b0, qs[1], pre=fence)
                    _quad_b(half_m, b1o, nxt["a1"], nxt["b1"], qs[2], pre=fence)
                    _quad_b(0, b1o, a0, nxt["b1"], qs[3], pre=fence)
                    _quad_b(0, b2o, a0, nxt["b2"], qs[4], pre=fence)
                    _quad_b(half_m, b2o, nxt["a1"], nxt["b2"], qs[5], pre=fence)
                elif const_expr(WGD):  # (as below, B0's groups one after the other in Q3)
                    # (SCHED_A1_IN_Q0) A1's reads during Q0 past B1's (A1 does not alias this step's A0), so the
                    # signal ahead of Q2 waits for no read of A1
                    q0 = _mk("b", "b1")
                    for jx, reads in _mk("a", "a1").items():
                        _chain(q0, 8 + 2 * jx, reads[0])
                    _quad(0, 0, a0, b0, q0, False)
                    at_signal = {11: [_sig]} if const_expr(Q1_SIG) else {}
                    _quad(0, half_n, a0, nxt["b1"], at_signal, True, pre=fence)
                    before_q2 = fence if const_expr(Q1_SIG) else _sig
                    _quad(half_m, half_n, nxt["a1"], nxt["b1"], q2, True, pre=before_q2)
                    _quad(half_m, 0, nxt["a1"], b0, q3, False, pre=fence)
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
            elif const_expr(VK384):
                # (through the write-back's round-2 store, see the SCHED_VK384 write-back: the first slot has landed
                # and, past the barrier below, the third slot's LDS is free)
                if wave == 1:
                    tdm_ops.tensor_wait(2)
                else:
                    tdm_ops.tensor_wait(1)
            else:
                tdm_ops.tensor_wait(NB - 1 + TDM_ADJ)
            if const_expr(sched & SCHED_RING_NO_BARRIER):
                if tn_prev == zero:  # (else the last drain stage's barrier came after these loads landed)
                    gpu.barrier()
                    if const_expr(RING_SEEDS):  # (else the last drain step of the tile before read them)
                        for group in _seed_thunks(0):
                            for thunk in group:
                                thunk()
            elif const_expr(sched & SCHED_PROLOGUE_CLUSTER and use_cluster):  # (the partners enter in step)
                cluster.cluster_barrier()
            else:
                gpu.barrier()
            if const_expr(VK384):
                # (the third slot, every tile: ``_prepare`` makes a stand-in past a short tile's last K step)
                tdm_ops.tensor_load_2d(_prepare(2, fx.Int32(2) * t_step))
            if const_expr(not RING_SEEDS):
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

            def _run_steady_peeled(parity):
                # (SCHED_FIRST_REV_SETS_C) _run_steady with its first revolution out of the loop, the first K step
                # writing C (per wave parity: each peel feeds its own loop, which keeps the accumulators' registers)
                # (SCHED_TDM_COUNT) the waits for the ring's loads count the store queued after them
                for g in range_constexpr(UNROLL):
                    adj = TDM_ADJ if const_expr(g < NB - 1) else 0
                    _stage(g, slot_delta[g // KPAIR], NB - 2 + adj, True, parity, zero_c=g == 0)
                for rev in range(1, n_full):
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
            if const_expr(PBASE):
                # (the next tile starts at slot 0 too; its descriptor is made past the steady loop)
                nd, more_tiles = nxt[0], nxt[1]
                rot_n = zero
            elif const_expr(persist):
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
                if const_expr(GB is not None):
                    # (the B-split step: one block order for every wave)
                    _run_steady(0)
                else:
                    if const_expr(sched & SCHED_ONE_ORDER):
                        _run_steady(0)
                    else:
                        if wave_parity == 0:
                            _run_steady(0)
                        else:
                            _run_steady(1)
                rocdl.s_wait_dscnt(0)
                rocdl.sched_barrier(0)

            def _steady_first_rev():  # (SCHED_FIRST_REV_SETS_C, n_full > 0)
                if const_expr(sched & SCHED_ONE_ORDER):  # (one peel and one loop for every wave)
                    _run_steady_peeled(0)
                elif wave_parity == 0:
                    _run_steady_peeled(0)
                else:
                    _run_steady_peeled(1)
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
                def _drain_step(g, zero_c=False, adj=0):
                    fi = None
                    if const_expr(sched & SCHED_DRAIN_NO_FENCE):
                        # (a full drain's last step is the tile's last)
                        fi = False if const_expr(g == UNROLL - 1) else _more(g)
                    _stage(
                        g,
                        (n_full * NB + (g + NB)) * t_step,
                        NB - 2 + adj,
                        True,
                        fence_if=fi,
                        zero_c=zero_c,
                        drain_past=EPI_DEC,
                    )

                if const_expr(sched & SCHED_FIRST_STEP_SETS_C):
                    # a tile without steady revolutions starts with C = 0 in the drain's first step; the two whole
                    # drains merge at the epilogue, on the accumulators alone
                    if n_full > zero:
                        if const_expr(sched & SCHED_FIRST_REV_SETS_C):
                            _steady_first_rev()
                        else:
                            _steady()
                        _in_step()
                        for g in range_constexpr(UNROLL):
                            if g < n_drain:
                                _drain_step(g)
                    else:
                        rocdl.s_wait_dscnt(0)
                        rocdl.sched_barrier(0)
                        _in_step()
                        # (a tile without a steady revolution: its drain waits for the ring's loads)
                        _drain_step(0, True, TDM_ADJ)
                        for g in range_constexpr(1, UNROLL):
                            if g < n_drain:
                                _drain_step(g, adj=TDM_ADJ if const_expr(g < NB - 1) else 0)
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

            def _rounds(ln, policy):
                """(SCHED_VK384) the write-back's rounds, for lane id ``ln``: ``stage(r)`` writes the
                wave's 32-row block r of C into its LDS from P384_TOP, ``store(r)`` sends it out by one TDM store
                (cache policy ``policy``)."""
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
                    tdm_ops.tensor_store_2d(desc, cache_policy=policy)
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

            if const_expr(VK384):
                # (SCHED_VK384) the 256 x 384 write-back. Past the barrier every
                # wave is done reading the slots, so the next tile's first slot and its second slot's A / scales go
                # out at once (their LDS is below P384_TOP, which the C staging never reaches) and C leaves the LDS in
                # four rounds of one 32-row block a wave, its own rows, so a block's staging and its store need no
                # barrier between them, only s_wait_dscnt. Round 0 covers the second slot's B, which wave 1 loads once
                # every wave's round-0 store has read it; rounds 1 and 2 cover the third slot, which the next tile's
                # prologue loads past its barrier (SCHED_VK384_LATE).
                # A wave's TENSORcnt across the seam, in order: wave 0 A0', A1', s0, s1, s2, s3 (the prologue then
                # waits through s2 and loads A2'); wave 1 B0', s0, s1, s2, B1', s3 (through s2, then B2'); waves 2 and
                # 3 as wave 0 (every scale slot is below P384_TOP). The third slot is not loaded
                # inside the K loop: a tile's K step count is a runtime value, so a short tile has no steady
                # revolution to hang it on. Every TDM op this wave issued before the seam finishes first (the drain's
                # last step waits for nothing, and a short tile's K loop leaves its last loads and round-3 store to
                # the seam); the barrier then makes that every wave's before any LDS here is written.
                tdm_ops.tensor_wait(0)
                gpu.barrier()

                def _seam_prep(opaque):
                    """The next tile's loads, their descriptor words made here (past the K loop's registers).
                    ``opaque``: through SGPR copies LLVM cannot merge with the earlier loads' descriptor."""
                    nb = nd
                    if const_expr(opaque):
                        nb = list(nd)
                        for i in (3, 4, 5):  # (blk_n, n_valid, expert)
                            nb[i] = _opq(nb[i])
                        nb = tuple(nb)
                    return _make_prepare(_desc(nb), nd[8], zero, seam=True)

                # the first slot, and the second slot's A and scales (wave 1's B is round 0's LDS)
                if more_tiles:
                    prep_s, t_step_s, _ = _seam_prep(False)
                    tdm_ops.tensor_load_2d(prep_s(0, zero))
                    if wave != 1:
                        tdm_ops.tensor_load_2d(prep_s(1, t_step_s))
                rocdl.sched_barrier(0)
                # (the lane id read here: the staging offsets are not hoisted out of the tile loop across the K loop)
                ln = fx.Int32(
                    _llvm.inline_asm(T.i32, [], "v_mbcnt_lo_u32_b32 $0, -1, 0", "=v", has_side_effects=True)
                )
                _stage_round, _store = _rounds(ln, C_NT)
                for r in range_constexpr(4):
                    _stage_round(r)
                    rocdl.s_wait_dscnt(0)
                    if const_expr(r < 3):
                        _store(r)
                tdm_ops.tensor_wait(2)  # (round 0's store has read the second slot's B)
                rocdl.s_barrier_signal(_WG_BARRIER)
                rocdl.s_barrier_wait(_WG_BARRIER)
                if wave == 1:
                    if more_tiles:
                        prep_b, t_step_b, _ = _seam_prep(True)
                        tdm_ops.tensor_load_2d(prep_b(1, t_step_b))
                    rocdl.sched_barrier(0)
                _store(3)
                return rot_n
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
                own = wave * (N_PRIV * PRIV_BLK)
                n_sync = m_rep - N_PRIV if const_expr(sched & SCHED_ASYNC_STORES) else m_rep
                if const_expr(sched & SCHED_TDM_STORES):
                    # the previous tile's TDM store has read the blocks: TENSORcnt retires in order and at most the NB
                    # refills of this tile's drain went out after it (the last tile: _loads_next waited for all)
                    tdm_ops.tensor_wait(NB)
                elif const_expr(sched & SCHED_ASYNC_STORES):
                    rocdl.s_wait_asynccnt(0)  # the previous tile's asynchronous stores have read the blocks
                held = []
                nn = None
                for wm in range_constexpr(n_sync):
                    if const_expr(EPI_DEC and wm == 3):
                        # (the tile after next, while three blocks' stores retire)
                        nn = _decode_lin(_opq(ahead))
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
                    if const_expr(not sched & SCHED_TDM_STORES):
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

                    if const_expr(sched & SCHED_TDM_STORES):
                        # the N_PRIV blocks are one LDS tile of N_PRIV * 16 rows of PRIV_ROW bytes: one TDM store into
                        # the wave's rows of the C tile, whose dim 0 extent (the wave's tile_n // 2 bf16 columns)
                        # drops each row's pad (a store does not skip LDS padding). The next tile's first TENSORcnt
                        # waits count it too (they wait one step early, never too little)
                        for wm in range_constexpr(n_sync, m_rep):
                            _stage_blk(wm)
                        rocdl.s_wait_dscnt(0)
                        rows_t = N_PRIV * 16
                        dst = c_uni + (fx.Int64(wmb + n_sync * 16) * fx.Int64(k_ldc) + fx.Int64(wnb)) * OB
                        g0 = Vec.from_elements(
                            [fx.Int32(1), lds0 + own + C_BASE, *_addr_words(dst)], fx.Int32
                        )
                        g1 = _tdm_group1(
                            0, PRIV_ROW, rows_t, fx.Int32(WN * OB), fx.Int32(rows_t), k_ldc * OB, 0
                        )
                        g1[0] = g1[0] & fx.Int32(~(1 << 21))  # (no multicast: no early timeout)
                        desc = tdm_ops.TDMDescriptor2D(
                            as_ir_value(g0), as_ir_value(Vec.from_elements(g1, fx.Int32))
                        )
                        tdm_ops.tensor_store_2d(desc, cache_policy=C_NT)
                        # the store may read its descriptor's SGPRs after it issues: they stay allocated, and nothing
                        # rewrites them, until it has (the next tile's decode reuses SGPRs right away)
                        _llvm.inline_asm(
                            None,
                            [as_ir_value(desc.dgroup0), as_ir_value(desc.dgroup1)],
                            "s_wait_xcnt 0x0",
                            "s,s,~{memory}",
                            has_side_effects=True,
                        )
                    elif const_expr(sched & SCHED_STAGE_AHEAD):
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
                if const_expr(EPI_DEC):
                    return rot_n, nn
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
            if const_expr(CB > 1):  # (tile_n 384: bf16, no old C) a row's column blocks one after the other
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
            if const_expr(CSHAPE):  # (the launch grid's: the tile loop's stride and divisors are constants)
                n_cl = CS_NCL
            lxp, lyp = fx.Int32(bid_x) % cluster_m, fx.Int32(bid_y)
            # cluster tiles along M and N (the entry's cluster divides the tile counts)
            mtg = (k_m + (tile_m - 1)) // tile_m // cluster_m
            ntg = (k_n + (tile_n - 1)) // tile_n // cluster_n
            n_tiles = mtg * ntg * G

            def _decode_lin(tau):
                xg, yg = tau % mtg, (tau // mtg) % ntg
                return _decode_vk(xg * cluster_m + lxp, yg * cluster_n + lyp, tau // (mtg * ntg))

            n_iter = (n_tiles - c_id + (n_cl - 1)) // n_cl
            # a cluster with no tile (uniform over it; SCHED_CONST_SHAPE: n_tiles is a Python int)
            _end_unless_lt(c_id, fx.Int32(n_tiles) if const_expr(CSHAPE) else n_tiles)
            # (past the tables' loads: ahead of them, their scalar loads become vector loads)
            if const_expr(sched & SCHED_NO_XDL_ARB_STALL):
                rocdl.disable_xdl_arb_stall()
            if const_expr(use_cluster):
                cluster.cluster_barrier()  # every partner resident before the first multicast
            if const_expr(VK384):
                # (static slots: the B-split step's read addresses are the same every tile)
                p384_ad.append(_split_addrs())
            d0 = _decode_lin(c_id)
            prep0, t_step0, _ = _make_prepare(_desc(d0), d0[8], zero)
            if const_expr(VK384):
                # (SCHED_VK384) the first tile's first two slots in a later tile's TENSORcnt order, the
                # write-back before it standing in as 16-byte loads, so every tile's waits mean the same thing
                if wave == 1:
                    tdm_ops.tensor_load_2d(prep0(0, zero))
                    for _ in range_constexpr(3):
                        tdm_ops.tensor_load_2d(_dummy_desc())
                    tdm_ops.tensor_load_2d(prep0(1, t_step0))
                    tdm_ops.tensor_load_2d(_dummy_desc())
                else:
                    tdm_ops.tensor_load_2d(prep0(0, zero))
                    tdm_ops.tensor_load_2d(prep0(1, t_step0))
                    for _ in range_constexpr(4):
                        tdm_ops.tensor_load_2d(_dummy_desc())
            else:
                for i in range_constexpr(NB):
                    tdm_ops.tensor_load_2d(prep0(i, fx.Int32(i) * t_step0))
            if const_expr(sched & SCHED_TDM_COUNT):
                # the first tile's stand-in for a previous epilogue's store: 16 bytes of a into this wave's (still
                # unused) C blocks, so every tile has one TDM op between its ring loads and its first refill
                a_words = _addr_words(fx.Int64(fx.ptrtoint(arg_a)))
                gd0 = Vec.from_elements(
                    [fx.Int32(1), lds0 + C_BASE + wave * (N_PRIV * PRIV_BLK), *a_words], fx.Int32
                )
                gd1 = _tdm_group1(0, 16, 1, fx.Int32(16), fx.Int32(1), fx.Int32(16), 0)
                gd1[0] = gd1[0] & fx.Int32(~(1 << 21))
                tdm_ops.tensor_load_2d(
                    tdm_ops.TDMDescriptor2D(as_ir_value(gd0), as_ir_value(Vec.from_elements(gd1, fx.Int32)))
                )
            if const_expr(c_pre):
                if wave == 3:
                    _c_pre_load(d0)
            rot = zero
            if const_expr(EPI_DEC):  # (a tile's epilogue decodes the tile after next)
                cur = d0
                nd = _decode_lin((n_iter > 1).select(c_id + n_cl, c_id))
                for it in range(n_iter):
                    more_tiles = it + 1 < n_iter
                    ahead = (it + 2 < n_iter).select(c_id + (it + 2) * n_cl, c_id)
                    rot, nn = _tile(cur, rot, (nd, more_tiles), ahead)
                    cur, nd = nd, nn
            elif const_expr(sched & SCHED_CARRY_DECODE):
                # (the next tile's decode carried into its iteration)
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
            if const_expr(epi_priv and (sched & SCHED_TDM_STORES or VK384)):
                tdm_ops.tensor_wait(0)  # (the TDM stores read this workgroup's LDS)
            elif const_expr(epi_priv and sched & SCHED_ASYNC_STORES):
                rocdl.s_wait_asynccnt(0)  # (the stores read this workgroup's LDS)
        else:
            if const_expr(sched & SCHED_NO_XDL_ARB_STALL):
                rocdl.disable_xdl_arb_stall()
            _tile(dec, 0)

    # Launch: grid.x the M tiles, grid.y the N tiles, grid.z the expert (persistent: n_cus workgroups).
    gx = (i32_m + (tile_m - 1)) // tile_m
    gx = (gx + (cluster_m - 1)) // cluster_m * cluster_m
    gy = ((i32_n + (tile_n - 1)) // tile_n + (cluster_n - 1)) // cluster_n * cluster_n
    grid = (gx, gy, G)
    if const_expr(persist):  # n_cus workgroups in clusters along x, at most one per tile's
        n_cl = n_cus // (cluster_m * cluster_n)
        n_ct = gx // cluster_m * (gy // cluster_n) * G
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
