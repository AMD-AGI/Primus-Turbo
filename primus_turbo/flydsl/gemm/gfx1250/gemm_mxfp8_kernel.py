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
cluster along M whose m tiles straddle two experts (or the end) loads B per workgroup instead of multicasting it
(``SCHED_B_SPANS``: multicasts it within each expert's run of them); its dead workgroups run the K loop (the
cluster barriers) and store nothing. The routed experts' tuned configs
(``gemm_mxfp8_gfx1250_configs``) add tile heights of 64-row multiples up to 384, a 256x384 tile (2x2 waves of
128x192, non-persistent: its K step streams B in three groups past the two A halves), a per-wave epilogue staging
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

from primus_turbo.flydsl.gemm.gfx1250.gemm_mxfp8_heuristic import (
    DENSE,
    GROUPED_M,
    SCHED_ASYNC_STORES,
    SCHED_B_SPANS,
    SCHED_CARRY_DECODE,
    SCHED_DRAIN_NO_FENCE,
    SCHED_EPI_HOLD,
    SCHED_EPI_TDM,
    SCHED_EXPERT_GROUPS,
    SCHED_FIRST_REV_SETS_C,
    SCHED_FIRST_STEP_SETS_C,
    SCHED_GRID_SPANS,
    SCHED_HALF_GRID,
    SCHED_IDLE_DEAD_HALVES,
    SCHED_IDLE_DEAD_WAVES,
    SCHED_KEEP_STORE_REGS,
    SCHED_MC_STD_TIMEOUT,
    SCHED_N_FIRST,
    SCHED_NP_FIRST_SETS_C,
    SCHED_NP_NT_STORES,
    SCHED_NT_STORES,
    SCHED_ONE_ORDER,
    SCHED_OPERAND_REUSE,
    SCHED_P384,
    SCHED_PIN_LOADS,
    SCHED_PROLOGUE_CLUSTER,
    SCHED_RING_NO_BARRIER,
    SCHED_RING_SYNC,
    SCHED_SB1_SEED,
    SCHED_SB_GROUPS,
    SCHED_SPLIT_STEP,
    SCHED_STAGE_AHEAD,
    SCHED_STATIC_SLOTS,
    SCHED_TDM_COUNT,
    SCHED_TDM_STORES,
    SCHED_XDL_LOCK,
    SCHED_XNACK_OFF_CODEGEN,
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
TDM_ROW_B = 128 * 2 + C_PAD_B  # (SCHED_EPI_TDM) a staged row of a 128-column block
LDS_BYTES = 320 * 1024
CLUSTER_SYNC_REVS = 8  # a cluster barrier every this many pipeline revolutions keeps multicast partners close
# 256 x 384 (the B-split step): WMMAs between the last read of a fragment's (a scale VGPR's) registers and the load
# into them; a load right after the WMMA that reads them waits for the whole matrix pipe
B384_DEFER = 3
B384_DEFER_S = 2
# (SCHED_WG_DEFER) the plain 256-wide K step: the same deferral for the operand its four quadrants span. Its last
# quadrant takes that operand's fragment groups one after the other (not round robin), so each group dies this many
# WMMAs before the seed read that overwrites it; the last group, which the next step reads first, is read by that
# step itself this many WMMAs in. (Defined here, not in the configs: older config tables load this kernel too.)
WG_DEFER = 3
SCHED_WG_DEFER = 1 << 56
# (with SCHED_WG_DEFER and SCHED_ONE_ORDER) the spanning operand's last fragment group in two register sets by K-step
# parity: the step before reads it with the other seeds at the end of its last quadrant, instead of the step itself
# WG_DEFER + 1 WMMAs into its first quadrant behind the next quadrant's 16 fragment reads, where the step's first use
# of it waited for every LDS read in flight (s_wait_dscnt 0, ~100 cycles a K step on the 2048-row wgrad)
SCHED_WG_OWN2 = 1 << 62
# (SCHED_EPI_HOLD) the epilogue's stores in blocks of this many: a block's read-backs go out together, then its stores
# (the read-backs and the stores' registers are low VGPRs: two blocks of data and offsets take 120 of them)
EPI_BLK = 12
ON_RING = 1 << 8  # (refill_next) a flag above the slot rotation: the tile's first K steps came in on the ring
REUSE_RUN = 8  # (SCHED_OPERAND_REUSE) at most this many consecutive tiles a cluster takes in a run
# (SCHED_P384) a persistent 256 x 384 workgroup's LDS: per operand (A, B, SA, SB) the offsets of its three slots. Below
# P384_TOP the next tile's first slot, its second slot's A and every scale slot, which stay live through the write-back;
# from P384_TOP the C staging in four rounds of one 32-row block a wave (round 0 over the second slot's B, rounds 1 and 2
# over the third slot's A and B)
P384_OFF = ((49152, 81920, 174080), (0, 122880, 206848), (114688, 115712, 116736), (117760, 119296, 120832))
P384_DUMMY = (
    122368  # the waves' 16-byte stand-in loads where a tile has no write-back before it (the same TENSORcnt)
)
P384_TOP = 122880
P384_ROW = 192 * 2 + 16  # a staged row of a wave's 192 columns
P384_PIECE = 32 * P384_ROW
# PL (bits 726 / 727): SCHED_P384's LDS by 64 KiB read partition. A workgroup's waves 0 / 2 share one LDS read port,
# waves 1 / 3 the other (256 B/clk each); the ports read different 64 KiB partitions in the same cycle but take turns on
# one. Waves are (wave_m, wave_n) = (wave // 2, wave % 2), so one port reads a B slot's first half, the other its second
# half, both read A. PL1: offsets only (P384_TOP and the staging rounds as they are). PL2: every B slot centred on a
# partition boundary, a slot's A in a partition its B does not touch, and the staging's 16 pieces around them:
# PL2_STG[round] = (waves 0..2 at base + wave * P384_PIECE, wave 3's piece).
PL1_OFF = ((0, 90112, 243712), (40960, 122880, 174080), (32768, 33792, 34816), (35840, 37376, 38912))
PL1_DUMMY = 40448
PL2_OFF = ((262144, 294912, 0), (40960, 106496, 172032), (39936, 90112, 91136), (38400, 92160, 157696))
PL2_DUMMY = 261632
PL2_STG = ((106496, 144896), (172032, 210432), (0, 93696), (223232, 159232))
# PL3 / PL4 (bits 728 / 729): every A slot centred on a partition boundary: the halves waves 0 / 1 and waves 2 / 3 read
# are in two partitions (the A bursts at 128 not 64 B/clk a wave). PL3: each B slot in one partition its slot's A does
# not touch. PL4: slot 2's B centred too (it shares partition 3 with its A's first half). Staging: [round][wave].
PL3_OFF = ((114688, 49152, 180224), (0, 212992, 262144), (87040, 88064, 147456), (81920, 83456, 84992))
PL3_DUMMY = 86528
PL3_STG = (
    (212480, 225280, 238080, 250880),
    (263680, 276480, 289280, 302080),
    (161280, 174080, 186880, 199680),
    (89088, 101888, 148480, 314880),
)
PL4_OFF = ((114688, 49152, 245760), (0, 278528, 172032), (87040, 88064, 147456), (81920, 83456, 84992))
PL4_DUMMY = 86528
PL4_STG = (
    (276480, 289280, 302080, 314880),
    (161280, 174080, 186880, 199680),
    (212480, 238080, 250880, 263680),
    (89088, 101888, 148480, 225280),
)


def _pl_pieces(stg):
    """the C staging pieces [round][wave] -> LDS offset (stg None: the stock rounds from P384_TOP)"""
    if stg is None:
        return [[P384_TOP + (4 * r + w) * P384_PIECE for w in range(4)] for r in range(4)]
    if len(stg[0]) == 4:
        return [list(stg[r]) for r in range(4)]
    return [[stg[r][1] if w == 3 else stg[r][0] + w * P384_PIECE for w in range(4)] for r in range(4)]


def _pl_check(off, dummy, stg):
    """the seam's rules for a P384 plan: the next tile's first slot, its second slot's A, every scale slot and the
    stand-in bytes are loaded while C is staged (no piece over them); the second slot's B is loaded once every wave's
    round-0 store has read its LDS (only round 0 over it); slot 2's A and B at the next tile's step 0, behind the
    stores of rounds 0..2 (round 3 not over them)."""
    size = (32768, 49152, 1024, 1536)
    span = lambda o, n: (o, o + n)  # noqa: E731
    live = [span(off[0][0], size[0]), span(off[0][1], size[0]), span(off[1][0], size[1]), span(dummy, 512)]
    live += [span(off[w][j], size[w]) for w in (2, 3) for j in range(3)]
    b1, a2, b2 = span(off[1][1], size[1]), span(off[0][2], size[0]), span(off[1][2], size[1])
    pieces = _pl_pieces(stg)
    flat = [span(p, P384_PIECE) for row in pieces for p in row]
    hit = lambda x, y: x[0] < y[1] and y[0] < x[1]  # noqa: E731
    everything = live + [b1, a2, b2]
    for i, x in enumerate(everything):
        assert 0 <= x[0] and x[1] <= LDS_BYTES and x[0] % 512 == 0, x
        for y in everything[i + 1 :]:
            assert not hit(x, y), (x, y)
    for i, x in enumerate(flat):
        assert 0 <= x[0] and x[1] <= LDS_BYTES and x[0] % 512 == 0, x
        for y in flat[i + 1 :]:
            assert not hit(x, y), (x, y)
        for y in live:
            assert not hit(x, y), (x, y)
    for r in range(1, 4):
        for p in pieces[r]:
            assert not hit(span(p, P384_PIECE), b1), (r, p)
    for p in pieces[3]:
        assert not hit(span(p, P384_PIECE), a2) and not hit(span(p, P384_PIECE), b2), p
    return True


assert _pl_check(P384_OFF, P384_DUMMY, None) and _pl_check(PL1_OFF, PL1_DUMMY, None)
assert _pl_check(PL2_OFF, PL2_DUMMY, PL2_STG)
assert _pl_check(PL3_OFF, PL3_DUMMY, PL3_STG) and _pl_check(PL4_OFF, PL4_DUMMY, PL4_STG)
# RN (bit 735): PL2's plan with round 0 on round 3's pieces (free LDS) and round 3 on the same pieces again, once the
# wave's own round-0 store has read them: no piece over the first two slots, which the last K steps load
RN_STG = (PL2_STG[3], PL2_STG[1], PL2_STG[2], PL2_STG[3])


def _rn_check(off, dummy, stg):
    """bit 735's rules: slots 0 and 1 (A, B, scales), slot 2's scales and the stand-in bytes are live through the
    write-back (no piece over them); rounds 0..2 are disjoint; round 3 is round 0's pieces."""
    size = (32768, 49152, 1024, 1536)
    span = lambda o, n: (o, o + n)  # noqa: E731
    hit = lambda x, y: x[0] < y[1] and y[0] < x[1]  # noqa: E731
    live = [span(off[w][j], size[w]) for w in range(4) for j in (0, 1)]
    live += [span(off[w][2], size[w]) for w in (2, 3)] + [span(dummy, 512)]
    pieces = _pl_pieces(stg)
    assert pieces[3] == pieces[0]
    flat = [span(p, P384_PIECE) for row in pieces[:3] for p in row]
    for i, x in enumerate(flat):
        assert 0 <= x[0] and x[1] <= LDS_BYTES and x[0] % 512 == 0, x
        for y in flat[i + 1 :]:
            assert not hit(x, y), (x, y)
        for y in live:
            assert not hit(x, y), (x, y)
    return True


assert _rn_check(PL2_OFF, PL2_DUMMY, RN_STG)
# (SCHED_WG_OVL) the variable-K 256 x 384 wgrad write-back on SCHED_P384's LDS plan: the whole C tile leaves the LDS
# in four rounds of TDM stores staged over the slots the next tile does not need yet, while that tile's first slot
# and its second slot's A and scales (all below P384_TOP) are already in flight. Static slots, so every tile starts
# at slot 0 whatever its runtime K step count. (Defined here, not in the configs: older config tables
# load this kernel too.)
SCHED_WG_OVL = 1 << 45
# (SCHED_P384) the steady loop's first K step writes A0's first scale VGPR through an empty asm ahead of its first read
# group. LLVM's waitcnt pass (expert scheduling mode) makes any VA_VDST wait in K step 0 a full-pipe one: the zero-init
# VALU moves before the loop and the loop's WMMAs are two event classes it takes as completing out of order. Its first
# pass over the loop sees only the zero-init path, where the first read group needs no wait and the first wait comes
# 20 WMMAs on; it keeps that wait in its later passes. The asm needs one at the first read group in every pass.
# (Defined here, not in the configs: older config tables load this kernel too.)
SCHED_HEAD_TIE = 1 << 54
# (SCHED_P384) the write-back's four rounds pipelined: round r + 1 is staged before round r's TDM store waits for its
# staging (DScnt retires in order: the wait leaves round r + 1's writes in flight), so a round's LDS write latency
# hides behind the next round's conversions instead of stalling the wave.
# (Defined here, not in the configs: older config tables load this kernel too.)
SCHED_SEAM_PIPE = 1 << 60
# (SCHED_P384) the decode two tiles ahead runs inside the write-back, past round 3's staging (its table loads go out at
# the write-back's start), so its scalar chain overlaps round 3's staging and the seam's waits instead of running after
# them with the matrix pipe idle, serially ahead of the next tile's barriers.
SCHED_SEAM_DECODE = 1 << 61
# (SCHED_P384) slot 2's loads go out early: its scale slots (never staged over) with the next tile's first slots at the
# write-back's start; its A / B (staged over by rounds 1 and 2) past an extra barrier after step 0's second quadrant, once
# every wave's own s1 / s2 stores are done, instead of past step 0's own barrier ~1,200 cycles before step 1 waits for
# them; round 2's store goes out ahead of the decode.
SCHED_SLOT3_EARLY = 1 << 34
# (any tile) WMMA operand-reuse hints (CDNA5 ISA 7.12): a WMMA whose quadrant's next WMMA reads the same weight
# (activation) fragment sets matrix_a_reuse (matrix_b_reuse), so the next one takes that operand from the matrix core
# instead of reading its 16 VGPRs again. The hint is for the next matrix instruction whatever it is: never across
# quadrants. (Defined here, not in the configs: older config tables load this kernel too.)
SCHED_MMA_REUSE = 1 << 46
# (persistent variable-K, epi_priv) the tile loop's shape terms as the call's constants: M, N and ldc are constexprs (the
# decode's divisors, the launch grid's cluster count and the C addressing fold), the four operand row strides are the K
# argument they equal, and each wave's operand pointer and multicast mask are picked once ahead of the tile loop. The SGPRs
# this frees were spilled to VGPR lanes and reloaded (~18 cycles each) on the matrix-idle path between two tiles.
# (Defined here, not in the configs: older config tables load this kernel too.)
SCHED_W5_CONST = 1 << 42
# (refill_next, SCHED_RING_NO_BARRIER) the next tile's first seeds stay from the last drain step, which reads them from the
# slot the ring loaded with that tile's first K step; the prologue reads them only for a tile that did not come in on the
# ring. (Defined here, not in the configs: older config tables load this kernel too.)
SCHED_W5_SEEDS = 1 << 43
SCHED_WR_SEED = 1 << 49
SCHED_PB_NEAR = 1 << 35
SCHED_PB_DIMS__PTR = 1 << 50
SCHED_PB_SYNC1 = 1 << 55
SCHED_WA_TINY = 1 << 26
SCHED_WA_QUAD = 1 << 47
# Bits 50 and 55 are split by the compile-time mode: VARIABLE_K never reads a GROUPED_M switch, nor the reverse.
SCHED_WC_LOOK = SCHED_PB_SYNC1
SCHED_WC_LIGHT = 1 << 33
SCHED_WC_FUSED = SCHED_PB_DIMS__PTR
SCHED_WC_ROW = 1 << 53
SCHED_R21F_64 = 1 << 64
SCHED_R21F_68 = 1 << 68
SCHED_R21W_PHASE = 1 << 72
SCHED_R21W_PIN = 1 << 75
SCHED_RV_SPLIT = 1 << 83
SCHED_R22C_M121 = 1 << 121
SCHED_R22C_124 = 1 << 124
SCHED_R22B_132 = 1 << 132
SCHED_R23_137 = 1 << 137
SCHED_R23_170 = 1 << 170
SCHED_R23_176 = 1 << 176
_WG_BARRIER = -1
_E8M0 = (torch.uint8, getattr(torch, "float8_e8m0fnu", torch.uint8))


def _mma_reuse(on, pos, n_act, n_wt, n_fast):
    """(SCHED_MMA_REUSE) the hint of WMMA ``pos`` of a quadrant of ``n_act`` x ``n_wt`` WMMAs issued with the weight
    fragment running fastest (``n_fast``) or the activation fragment: 1 (matrix_a_reuse) when the quadrant's next WMMA
    reads the same weight fragment, 2 (matrix_b_reuse) the same activation fragment, else 0."""
    if not on or pos + 1 >= n_act * n_wt:
        return 0
    ij = [(p // n_wt, p % n_wt) if n_fast else (p % n_act, p // n_act) for p in (pos, pos + 1)]
    return 1 if ij[0][1] == ij[1][1] else 2 if ij[0][0] == ij[1][0] else 0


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


def _w5_clusters(M, N, G, tile_m, tile_n, cm, cn, n_cus):
    """(SCHED_W5_CONST) the persistent variable-K launch's cluster count, as ``_launch_gemm_mxfp8``'s grid makes it."""
    tiles_m, tiles_n = -(-M // tile_m), -(-N // tile_n)
    gx = -(-tiles_m // cm) * cm
    gy = -(-tiles_n // cn) * cn
    return min(n_cus // (cm * cn), gx // cm * (gy // cn) * G)


def _p384_bases(reach, table=None):
    """(SCHED_P384) per operand: each slot's (LDS base offset, displacement), the slots sharing a base where their reads
    (``reach[w]`` bytes past a slot's offset) stay within the 16-bit DS offset from it."""
    out = []
    for w, offs in enumerate(P384_OFF if table is None else table):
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
    # (SCHED_W5_CONST) the call's M, N and ldc
    w5_m: Constexpr[int] = 0,
    w5_n: Constexpr[int] = 0,
    w5_ldc: Constexpr[int] = 0,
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
    # tile_n: the epilogue's 16-byte chunks of a row must tile the 128 lanes (384: in three column blocks)
    assert tile_m % 64 == 0 and 64 <= tile_m <= 384 and tile_n in (128, 256, 384)
    # 256 x 384: the waves' 128 x 192 accumulators take 768 VGPRs, so the K step holds the two A halves and streams
    # B in three groups (the B-split step); 3 slots of kpair 1 fill 247.5 KiB of LDS
    P384 = bool(sched & SCHED_P384)
    # (SCHED_WG_OVL) the variable-K wgrad on the same tile and the same LDS plan, with static slots
    WGO = bool(sched & SCHED_WG_OVL)
    PBASE = P384 or WGO  # the 256 x 384 plan: three unevenly spaced slots, the C staging above them
    assert tile_n != 384 or (
        tile_m == 256
        and kpair == 1
        and num_buffers in (2, 3)
        and (not persist or PBASE)
        and not out_f32
        and not beta1
        and not sched & (SCHED_SPLIT_STEP | SCHED_IDLE_DEAD_WAVES)
    )
    assert kpair in (1, 2) and num_buffers in (2, 3, 4)
    assert not c_early or (beta1 and not out_f32 and kpair == 2)
    assert (
        not persist
        or epi_priv
        or P384
        or (num_buffers == 2 and kpair == 2 and not out_f32 and (c_early or not beta1))
    )
    # (the entry point runs it where K is a multiple of 3 K steps, at least 6: a tile's last three K steps are in slots
    # 0, 1, 2 and the next tile starts at slot 0)
    assert not P384 or (
        persist
        and tile_n == 384
        and mode == GROUPED_M
        and num_buffers == 3
        and not epi_priv
        and not k_tail
        and n_groups <= 32
        and cluster_m > 1
    )
    assert not epi_priv or (
        persist
        and mode in (VARIABLE_K, GROUPED_M)
        and not beta1
        and not out_f32
        and kpair == 1
        and (tile_n == 256 or WGO)
    )
    # (SCHED_WG_OVL) static slots, so the protected region and the C staging do not move with the tile's K step
    # count (a runtime value under variable K); the write-back is four TDM stores a wave, so no private blocks
    assert not WGO or all(
        (  # (a call: FlyDSL's BoolOp rewrite grows an n-operand `and` chain ~4^n)
            persist,
            epi_priv,
            not refill_next,
            not P384,
            mode == VARIABLE_K,
            (tile_m, tile_n, num_buffers, kpair) == (256, 384, 3, 1),
            sched & SCHED_STATIC_SLOTS,
            not sched & (SCHED_HALF_GRID | SCHED_SPLIT_STEP | SCHED_IDLE_DEAD_WAVES),
            not sched & (SCHED_ASYNC_STORES | SCHED_TDM_STORES | SCHED_TDM_COUNT),
            not sched & (SCHED_FIRST_STEP_SETS_C | SCHED_FIRST_REV_SETS_C | SCHED_OPERAND_REUSE),
            not out_f32,
            not beta1,
        )
    )
    assert not refill_next or epi_priv
    assert not sched & SCHED_ASYNC_STORES or (epi_priv and mode == VARIABLE_K)
    assert not sched & SCHED_TDM_STORES or sched & SCHED_ASYNC_STORES
    assert not sched & SCHED_TDM_COUNT or (sched & SCHED_TDM_STORES and refill_next and kpair == 1)
    assert not sched & SCHED_RING_NO_BARRIER or refill_next
    # the prologue's barrier fences the ring's loads that a drain without the fence leaves in flight
    assert not (sched & SCHED_DRAIN_NO_FENCE and sched & SCHED_RING_NO_BARRIER)
    # (the plain steady loops of the two wave parities, each with its first revolution peeled; a tile without one
    # runs SCHED_FIRST_STEP_SETS_C's drain, so no path merges the accumulators' zeros)
    assert not sched & SCHED_FIRST_REV_SETS_C or (
        refill_next
        and sched & SCHED_FIRST_STEP_SETS_C
        and not sched & (SCHED_SPLIT_STEP | SCHED_IDLE_DEAD_WAVES)
    )
    assert not sched & SCHED_OPERAND_REUSE or (refill_next and mode == VARIABLE_K)
    # (the entry point clears both where they do not apply; the remainder groups need the spans)
    assert not sched & (SCHED_B_SPANS | SCHED_EXPERT_GROUPS) or (
        (persist or sched & SCHED_GRID_SPANS)
        and mode == GROUPED_M
        and cluster_m > 1
        and cluster_m & (cluster_m - 1) == 0
    )
    assert not sched & SCHED_EXPERT_GROUPS or sched & SCHED_B_SPANS
    assert not sched & SCHED_GRID_SPANS or (not persist and sched & SCHED_B_SPANS)
    assert not sched & SCHED_N_FIRST or (persist and mode == GROUPED_M)
    # (the plain steady loop only: the dead-wave paths keep their per-parity orders)
    assert not (sched & SCHED_ONE_ORDER and sched & SCHED_IDLE_DEAD_WAVES)
    assert not sched & SCHED_EPI_HOLD or not (persist or out_f32 or beta1)
    assert not sched & SCHED_EPI_TDM or (tile_n == 384 and not (persist or out_f32 or beta1))
    assert not sched & SCHED_NP_FIRST_SETS_C or not (persist or sched & SCHED_IDLE_DEAD_WAVES)
    G, NB, KPAIR = n_groups, num_buffers, kpair
    # (SCHED_TDM_COUNT) the TDM op queued between a tile's ring loads and its first refill: the previous epilogue's store
    # KTS (bit 731): the grouped-M epi_priv ring: a wave's last N_PRIV row blocks leave by one TDM store from its
    # private LDS blocks (clipped to the tile's rows / columns) instead of the staged read-back + VMEM stores; the
    # next tile's TENSORcnt waits count that store as SCHED_TDM_COUNT's
    KTS = bool(sched & (1 << 731))
    assert not KTS or all(
        (
            epi_priv,
            refill_next,
            mode == GROUPED_M,
            kpair == 1,
            not out_f32,
            not beta1,
            tile_n == 256,
            not sched & (SCHED_ASYNC_STORES | SCHED_TDM_STORES | SCHED_TDM_COUNT),
            not sched & (1 << 569),
        )
    )
    TDM_ADJ = 1 if sched & SCHED_TDM_COUNT or KTS else 0
    KQ27_PINW = bool(sched & (1 << 207))
    KQ31_FULL = bool(sched & (1 << 226))
    KQ31_WRAP5 = bool(sched & (1 << 273))
    KQ31_ROW3 = bool(sched & (1 << 323))
    KQ31_C0_376_28 = bool(sched & (1 << 376))
    KQ31_PACK407 = bool(sched & (1 << 407))
    KQ31_19_569 = bool(sched & (1 << 569))
    K24_CONST = bool(sched & (1 << 196))
    W5C, W5S = bool(sched & SCHED_W5_CONST) or K24_CONST, bool(sched & SCHED_W5_SEEDS)
    assert not W5C or all(
        (
            persist,
            epi_priv,
            mode == VARIABLE_K,
            n_groups <= 32 or (K24_CONST and n_groups == 224),
            w5_m > 0,
            w5_n > 0,
            w5_ldc >= w5_n,
        )
    )
    assert not W5S or all((refill_next, sched & SCHED_RING_NO_BARRIER))
    W5_NCL = (
        _w5_clusters(w5_m, w5_n, n_groups, tile_m, tile_n, cluster_m, cluster_n, n_cus)
        if const_expr(W5C)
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
    slot_major = (c_early or persist) and not epi_priv and not P384
    # (slot-major: a slot of A + B also holds a whole staged bf16 C tile)
    PITCH = max(STAGE[0] + STAGE[1], tile_m * C_ROW_B if slot_major else 0)
    BASE = (STAGE[1] if slot_major else NB * STAGE[1], 0, NB * PITCH, NB * (PITCH + STAGE[2]))
    STAGE = (PITCH, PITCH, STAGE[2], STAGE[3]) if slot_major else STAGE
    if sched & SCHED_WA_QUAD:
        # B[0:4], A[0:3], SA[0:3], SB[0:3]; C keeps five blocks.
        assert all(
            (
                W5C,
                W5S,
                W5_NCL == 16,
                NB == 3,
                tile_n == 256,
                tile_m == 256,
                KPAIR == 1,
                sched & SCHED_FIRST_REV_SETS_C,
                not sched & SCHED_TDM_STORES,
            )
        )
        BASE = (BASE[0] + STAGE[1], 0, BASE[2] + STAGE[1], BASE[3] + STAGE[1])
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
    if KTS:  # (the expert table is parked past the blocks: TAB_LDS below)
        _kt_tab = 0
        if persist and mode == GROUPED_M and G > 32 and sched & SCHED_SPLIT_STEP:
            _kt_tw = (G + 31) // 32 * (6 if sched & SCHED_EXPERT_GROUPS else 5) * WAVE * 4
            if sched & (1 << 203):
                _kt_tw = (320 + (128 if cluster_m == 4 else 64)) * 16
            _kt_tab = 4 * _kt_tw + 16
        N_PRIV = min(tile_m // 32, (LDS_BYTES - C_BASE - _kt_tab) // (4 * PRIV_BLK))
    C_NT = 1 if sched & SCHED_NT_STORES else 0  # (epi_priv) the C stores' cache policy: TH_STORE_NT
    NP_NT = 1 if sched & SCHED_NP_NT_STORES else 0  # (not persistent) the same
    assert N_PRIV >= 2
    if epi_priv:
        ARENA = C_BASE + 4 * N_PRIV * PRIV_BLK
    if PBASE:
        assert STAGE == (32768, 49152, 1024, 1536) and P384_TOP + 16 * P384_PIECE == LDS_BYTES
        ARENA = LDS_BYTES
    assert ARENA <= LDS_BYTES, f"t{tile_m}x{tile_n} nb{NB} kp{KPAIR} needs {ARENA} B of LDS"
    # c_pre (persistent c_early): the old C's first c_pre rows, as many as the LDS past the slots holds, come there
    # during the previous tile's epilogue (once its stores have read them); the last K step fetches only the rest
    # into the free slot
    PRE_BASE = (ARENA + 15) // 16 * 16
    c_pre = min((LDS_BYTES - PRE_BASE) // C_ROW_B // 16 * 16, tile_m // 2) if persist and c_early else 0
    if c_pre:
        ARENA = PRE_BASE + c_pre * C_ROW_B
    # persistent grouped-M, G > 32, the split K step (short of registers): the expert table (5 lane values per 32
    # experts, SCHED_EXPERT_GROUPS 6) parked in LDS between the tiles' decodes, a copy per wave, instead of in VGPRs
    # across every K loop
    TAB_LDS = persist and mode == GROUPED_M and G > 32 and sched & SCHED_SPLIT_STEP
    TAB_VALS = 6 if sched & SCHED_EXPERT_GROUPS else 5
    TAB_WAVE = (G + 31) // 32 * TAB_VALS * WAVE * 4
    KQ25_MAP = bool(sched & (1 << 203))
    if KQ25_MAP:
        assert all(
            (
                TAB_LDS,
                G == 224,
                tile_m == 320,
                tile_n == 256,
                (cluster_m == 4) == bool(sched & SCHED_EXPERT_GROUPS),
                (cluster_m == 4) == bool(sched & SCHED_B_SPANS),
            )
        )
        TAB_WAVE = (320 + (128 if cluster_m == 4 else 64)) * 16

    # XW (bits 640..719): a static per-XCD split of the persistent tile loop. The dispatcher puts cluster c on XCD
    # slot c % 8 and the XCDs run at different clocks under the power cap, so with equal shares the fast XCDs idle
    # until the slowest one ends. Per slot s: bits 10s..10s+2 a partner slot, 10s+3..10s+9 a signed weight w in 1/1024
    # of a cluster's share of tiles. A slot with w < 0 leaves the last k = share * |w| / 1024 tiles of each of its
    # clusters to the partner slot's cluster of the same eight (w[partner] = -w), which runs them after its own.
    XW_BITS = (sched >> 640) & ((1 << 80) - 1)
    XW_P = [(XW_BITS >> (10 * s)) & 7 for s in range(8)]
    XW_W = [
        ((XW_BITS >> (10 * s + 3)) & 127) - (128 if (XW_BITS >> (10 * s + 9)) & 1 else 0) for s in range(8)
    ]
    XW = any(XW_W)
    if XW:
        assert persist and (mode == VARIABLE_K or KQ25_MAP) and not P384
        assert not sched & (SCHED_WA_TINY | SCHED_WA_QUAD | SCHED_OPERAND_REUSE | SCHED_CARRY_DECODE)
        assert all(
            XW_W[XW_P[s]] == -XW_W[s] and XW_P[XW_P[s]] == s and XW_P[s] != s for s in range(8) if XW_W[s]
        )
        assert all(XW_P[s] == 0 for s in range(8) if not XW_W[s])
    # XA (bit 720): variable-K tile order by XCD. The plain order hands the tiles of one expert to all clusters, so
    # every XCD reads that expert's A and B (each XCD through its own cache). XA: slot s = cluster % 8 runs the experts
    # e % 8 == s, its clusters taking that list's tiles in turn: an expert's operands are read on one XCD only.
    XA = bool(sched & (1 << 720))
    if XA:
        assert persist and mode == VARIABLE_K and n_groups % 8 == 0
        assert not sched & (SCHED_WA_TINY | SCHED_WA_QUAD | SCHED_OPERAND_REUSE)
    # XA_NF (bit 721, with XA): within an expert the n tile runs fastest (the XCD cycles the expert's B, not its A)
    XA_NF = bool(sched & (1 << 721))
    assert XA or not XA_NF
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
    ROLL_B0 = bool(sched & (1 << 36)) and P384
    assert not ROLL_B0 or (SBG and B384_DEFER == 3)
    # (SCHED_WG_DEFER) the plain K step's last quadrant B-slow (A-slow on the odd waves' order) and the spanning
    # operand's seed reads WG_DEFER WMMAs past the last read of the registers they take
    WGD = bool(sched & SCHED_WG_DEFER)
    assert not WGD or (GA is None and GB is None and not sched & SCHED_IDLE_DEAD_WAVES)
    # (SCHED_WG_OWN2) every step parity 0 (one quadrant order, the drain's too) and the register set chosen by the
    # step's position in an even revolution
    OWN2 = bool(sched & SCHED_WG_OWN2)
    assert not OWN2 or (WGD and sched & SCHED_ONE_ORDER and UNROLL % 2 == 0)
    HEAD_TIE = bool(sched & SCHED_HEAD_TIE)
    RU = bool(sched & SCHED_MMA_REUSE)
    WQG, WQP = bool(sched & 1), bool(sched & 2)
    TURN = bool(sched & (1 << 58)) and P384
    assert not TURN or (RU and half_m == 4 and GB == (4, 4, 4))
    WSD, WSL = bool(sched & 8), bool(sched & 16)
    assert not WQG or (WQP and OWN2 and half_m == half_n == 4)
    assert not WSD or all((refill_next, W5C, sched & SCHED_CARRY_DECODE, sched & SCHED_TDM_STORES))
    assert not WSL or WGO
    WA_QUAD = bool(sched & SCHED_WA_QUAD)
    assert not WA_QUAD or all(
        (
            W5C,
            W5S,
            NB == 3,
            N_PRIV == 5,
            G * w5_m * w5_ldc * OB < 2147483648,
            sched & SCHED_ASYNC_STORES,
            not sched & SCHED_TDM_STORES,
        )
    )
    WA_TINY = bool(sched & SCHED_WA_TINY)
    assert not (WA_TINY and WA_QUAD)
    # XA (bit 720): variable-K tile order by XCD. The plain order hands the tiles of one expert to all clusters, so
    # every XCD reads that expert's A and B (each XCD through its own cache). XA: slot s = cluster % 8 (the XCD the
    # dispatcher puts the cluster on) runs the experts e % 8 == s, its clusters taking that list's tiles in turn: an
    # expert's operands are read on one XCD only. XA_NF (bit 721): within the expert the n tile runs fastest.
    XA = bool(sched & (1 << 720))
    XA_NF = bool(sched & (1 << 721))
    if XA:
        assert persist and mode == VARIABLE_K and n_groups % 8 == 0
        assert not sched & (SCHED_WA_TINY | SCHED_WA_QUAD | SCHED_OPERAND_REUSE)
    assert XA or not XA_NF
    # XQ (bit 722, WA_QUAD): cluster c's run j of six tiles (an n column of an expert) is, of the runs of the experts
    # e % 8 == c % 8 in order, number (c >> 3) + 2 j: an expert's three columns (each reads all of its A) run on the
    # two clusters of one XCD slot, not on three slots
    XQ = bool(sched & (1 << 722))
    assert WA_QUAD or not XQ
    # XG (bit 723, P384 grouped-M with 16 clusters): cluster c's tile it is the cluster tile along M
    # 2 * (8 * (it // ntg) + c % 8) + (c >> 3), n cluster tile it % ntg: where every expert is two cluster tiles along M
    # (the even route at 2048 rows) the two clusters of an XCD slot take the two halves of one expert at the same n
    # cluster tile, so its B is read on one XCD, not on two (any table whose cluster tiles along M are a multiple of
    # 16: a permutation of the tiles; else the order above)
    XG = bool(sched & (1 << 723))
    assert not XG or (P384 and mode == GROUPED_M and cluster_m == 4 and cluster_n == 4)
    R21W_PHASE = bool(sched & SCHED_R21W_PHASE)
    R21W_PIN = bool(sched & SCHED_R21W_PIN)
    assert not R21W_PHASE or WA_TINY
    assert not R21W_PIN or WA_QUAD
    R23_176 = bool(sched & SCHED_R23_176)
    assert not R23_176 or (WA_TINY)
    R23_170 = bool(sched & SCHED_R23_170)
    assert not R23_170 or (WA_QUAD and R21W_PIN)
    assert not WA_TINY or all(
        (
            WSD,
            W5C,
            W5_NCL == 16,
            NB == 4,
            TDM_ADJ,
            KPAIR == 1,
            not sched & (SCHED_OPERAND_REUSE | SCHED_DRAIN_NO_FENCE),
        )
    )
    WR_SEED = bool(sched & SCHED_WR_SEED)
    assert not WR_SEED or all(
        (
            W5C,
            OWN2,
            WQG,
            NB == 4,
            KPAIR == 1,
            TDM_ADJ,
            not W5S,
            WSD or not sched & SCHED_CARRY_DECODE,
            not sched & (SCHED_DRAIN_NO_FENCE | SCHED_OPERAND_REUSE),
        )
    )
    WC_LOOK = bool(mode == VARIABLE_K and sched & SCHED_WC_LOOK)
    assert not WC_LOOK or (WR_SEED and not WSD)
    WSD = WSD or WC_LOOK
    WC_LIGHT = bool(sched & SCHED_WC_LIGHT)
    assert not WC_LIGHT or (WR_SEED and not (sched & SCHED_RING_NO_BARRIER))
    WC_FUSED = bool(mode == VARIABLE_K and sched & SCHED_WC_FUSED)
    assert not WC_FUSED or (WSL and W5C)
    WC_ROW = bool(sched & SCHED_WC_ROW)
    assert not WC_ROW or (WR_SEED and N_PRIV == 3 and WSD and (sched & (1 << 37)))
    RV_SPLIT = bool(sched & SCHED_RV_SPLIT)
    assert not RV_SPLIT or (WC_LIGHT and WSD and use_cluster and sched & SCHED_RING_SYNC)
    # W28 notification; only on the double-buffered WQ schedule.
    WQE = bool(sched & (1 << 37)) and WQP
    REV = bool(sched & ((1 << 38) | (1 << 57))) and P384
    PAIRREV = bool(sched & (1 << 38))
    assert not REV or all(
        (CLUSTER_SYNC_REVS == 8, use_cluster, NB == 3, KPAIR == 1, sched & SCHED_SLOT3_EARLY)
    )
    NOTIFY = bool(sched & ((1 << 39) | SCHED_R21F_68)) and P384
    assert not NOTIFY or (B384_DEFER == 3 and half_m == 4 and GB == (4, 4, 4))
    assert not HEAD_TIE or P384
    S3E = bool(sched & SCHED_SLOT3_EARLY)
    assert not S3E or P384
    # PL (bits 726 / 727, P384 grouped-M): the LDS plan by 64 KiB read partition (see PL1_OFF / PL2_OFF)
    PL = (
        1
        if sched & (1 << 726)
        else (2 if sched & (1 << 727) else (3 if sched & (1 << 728) else (4 if sched & (1 << 729) else 0)))
    )
    assert not PL or (P384 and S3E and not WGO and mode == GROUPED_M and NB == 3 and KPAIR == 1)
    p384_off = (P384_OFF, PL1_OFF, PL2_OFF, PL3_OFF, PL4_OFF)[PL]
    p384_dummy = (P384_DUMMY, PL1_DUMMY, PL2_DUMMY, PL3_DUMMY, PL4_DUMMY)[PL]
    pl_stg = (None, None, PL2_STG, PL3_STG, PL4_STG)[PL]
    # B1L (bit 730): the next tile's second B slot is loaded in that tile's prologue, past its seed reads (the
    # seam ends with the round-3 stores: its wait for the round-0 stores overlaps the prologue's scalar work and seeds)
    B1L = bool(sched & (1 << 730))
    assert not B1L or (
        P384 and S3E and sched & SCHED_SEAM_PIPE and not WGO and mode == GROUPED_M and NB == 3 and KPAIR == 1
    )
    R21F_68 = bool(sched & SCHED_R21F_68)
    assert not R21F_68 or all(
        (
            P384,
            S3E,
            REV,
            sched & SCHED_SEAM_PIPE,
            sched & SCHED_SEAM_DECODE,
            mode == GROUPED_M,
            use_cluster,
            SBG,
            NB == 3,
        )
    )
    # RN (bit 735): the tile's last K steps load the next tile's first two slots (as refills, behind their barriers);
    # the seam is the stores alone, round 3 staged on the wave's own round-0 piece once that store has read it
    RN = bool(sched & (1 << 735))
    assert not RN or (
        P384
        and PL == 2
        and S3E
        and sched & SCHED_SEAM_PIPE
        and sched & SCHED_SEAM_DECODE
        and not WGO
        and not B1L
        and not R21F_68
        and mode == GROUPED_M
        and NB == 3
        and KPAIR == 1
    )
    pl_stg = RN_STG if RN else pl_stg
    R21F_64 = bool(sched & SCHED_R21F_64)
    assert not R21F_64 or all(
        (not persist, sched & SCHED_EPI_TDM, mode == GROUPED_M, use_cluster, SBG, NB == 3)
    )
    PB_SYNC = bool(mode == GROUPED_M and sched & SCHED_PB_SYNC1)
    assert not PB_SYNC or all((REV, not PAIRREV, P384, S3E, sched & SCHED_PROLOGUE_CLUSTER, use_cluster, SBG))
    PB_NEAR = bool(sched & (SCHED_PB_NEAR))
    R22B_132 = bool(sched & SCHED_R22B_132)
    assert not R22B_132 or (RV_SPLIT and WC_ROW and WQE and NB == 4)
    assert not PB_NEAR or all((P384, S3E, sched & SCHED_PROLOGUE_CLUSTER, use_cluster, SBG))
    PB_DIMS = bool(mode == GROUPED_M and sched & SCHED_PB_DIMS__PTR)
    assert not PB_DIMS or all((P384, S3E, sched & SCHED_PROLOGUE_CLUSTER, use_cluster, SBG))
    R22C_124 = bool(sched & SCHED_R22C_124)
    MM31_RING4 = bool(sched & (1 << 242))
    assert not MM31_RING4 or (R22C_124 and not WA_TINY and not WA_QUAD and WR_SEED)
    assert not R22C_124 or all((use_cluster, RV_SPLIT, WC_LIGHT, WSD, W5C, WR_SEED, NB == 4, N_PRIV == 3))
    R22C_M121 = bool(sched & SCHED_R22C_M121)
    assert not R22C_M121 or all(
        (
            use_cluster,
            P384,
            S3E,
            SBG,
            NB == 3,
            mode == GROUPED_M,
            sched & SCHED_SEAM_PIPE,
            sched & SCHED_PROLOGUE_CLUSTER,
        )
    )
    R23_137 = bool(sched & SCHED_R23_137)
    assert not R23_137 or (
        PB_NEAR and S3E and P384 and SBG and NB == 3 and mode == GROUPED_M and sched & SCHED_SEAM_PIPE
    )
    NSB0 = (
        GB[0] // 2 if SB1S else (GB[0] // 2 - 1 if GB is not None else None)
    )  # B0's scale VGPRs in the seeds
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
        _p384_bases((m_rep * GEO[0], n_rep * GEO[0], N_SA * SUPER_K, N_SB * SUPER_K), p384_off)
        if PBASE
        else None
    )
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
        if const_expr(sched & (63 << 236)):
            # All four contiguous operand strides are K (including scale rows).
            i32_k = fx.Int32(3072 if const_expr(sched & ((1 << 237) | (1 << 240))) else 6144)
            i32_lda, i32_ldb, i32_ldsa, i32_ldsb = i32_k, i32_k, i32_k, i32_k
            if const_expr(sched & (7 << 236)):
                i32_n = fx.Int32(3072 if const_expr(sched & (1 << 238)) else 6144)
                i32_ldc = i32_n
        tid = fx.Int32(fx.thread_idx.x)
        bid_x, bid_y, bid_z = fx.block_idx
        wave = rocdl.readfirstlane(T.i32, tid // WAVE)
        lane = tid % WAVE
        lane16, kgrp = lane % 16, lane // 16
        wave_m, wave_n = wave // 2, wave % 2
        zero = fx.Int32(0)
        k_m, k_n, k_ldc = i32_m, i32_n, i32_ldc
        if const_expr(W5C):
            k_m, k_n, k_ldc = w5_m, w5_n, w5_ldc
        if const_expr(R21F_64):
            k_n, k_ldc = fx.Int32(w5_n), fx.Int32(w5_ldc)
        if const_expr(PB_DIMS):
            k_n, k_ldc = w5_n, w5_ldc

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

        vk_tab = None
        if const_expr(mode == VARIABLE_K and G <= 32):
            # the experts' token offsets, lane e holding offs[e] / offs[e + 1] (read once; a tile then needs no load)
            rs_vk = _table(arg_g0)
            vk_tab = (
                fx.Int32(buffer_load(rs_vk, lane * 2, vec_width=1, dtype=T.i32)),
                fx.Int32(buffer_load(rs_vk, lane * 2 + 2, vec_width=1, dtype=T.i32)),
            )

        if const_expr(WA_TINY):
            wa_k = (vk_tab[1] - vk_tab[0] + 127) >> 7
            wa_short = fx.Int32(rocdl.ballot(T.i32, wa_k != 4)) == zero

        if const_expr(WA_QUAD):
            wa_k = (vk_tab[1] - vk_tab[0] + 127) >> 7
            wa_four = fx.Int32(rocdl.ballot(T.i32, wa_k != 4)) == zero
            wa_bc = wa_four & (wave == 1)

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
            return blk_m, blk_m, k_m - blk_m, blk_n, k_n - blk_n, e, k0, klen, supers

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

            def _tab_t(
                arg,
            ):  # (the resource from an opaque address: rebuilt every tile, not held across the K loop)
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
            n_valid = (t < acc).select(
                (k_n if const_expr(R21F_64) else (fx.Int32(w5_n) if const_expr(PB_DIMS) else i32_n)) - blk_n,
                zero,
            )
            # (a dead tile of a live cluster runs the K steps too: the cluster barriers)
            supers = (i32_k + (SUPER_K - 1)) // SUPER_K
            dec = (in0 + local, out0 + local, m_valid, blk_n, n_valid, expert, zero, i32_k, supers)
            if const_expr(pair):
                t0 = t // cluster_m * cluster_m
                return dec, (t0 >= first) & ((t0 + (cluster_m - 1) - first) * tile_m < len_g)
            return dec

        def _decode_gm_run(tab, xg, lx, blk_n):
            """grouped-M, persistent clusters along M (SCHED_B_SPANS): ``_decode_gm``'s tuple of the m tile that
            the workgroup at x position ``lx`` takes in cluster row ``xg``, and the x positions of the cluster's
            m tiles of the same expert as bits (they multicast B; 0: B alone). The rows take the m tiles
            cluster_m at a time in order; SCHED_EXPERT_GROUPS: the first rows take every expert's whole groups
            of cluster_m m tiles, the others the experts' remaining m tiles, packed in order."""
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
            n_valid = live.select(
                (k_n if const_expr(R21F_64) else (fx.Int32(w5_n) if const_expr(PB_DIMS) else i32_n)) - blk_n,
                zero,
            )
            supers = (i32_k + (SUPER_K - 1)) // SUPER_K
            dec = (in0 + local, out0 + local, m_valid, blk_n, n_valid, expert, zero, i32_k, supers)
            bits = ((fx.Int32(1) << run) - 1) << lo
            return dec, (live & (run > fx.Int32(1))).select(bits, zero)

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
        elif const_expr(mode == VARIABLE_K and not persist):
            dec = _decode_vk(fx.Int32(bid_x), fx.Int32(bid_y), fx.Int32(bid_z))
        a_mask = b_mask = 0
        if const_expr(use_cluster):
            lx = fx.Int32(rocdl.cluster_workgroup_id_x())
            ly = fx.Int32(rocdl.cluster_workgroup_id_y())
            # flat id in the cluster = x + y * cluster_m; A is shared along y (same M tile), B along x
            a_mask = fx.Int32(sum(1 << (y * cluster_m) for y in range(cluster_n))) << lx
            b_mask = fx.Int32((1 << cluster_m) - 1) << (ly * cluster_m)
            # m tiles of two experts: B per workgroup (persistent, SCHED_GRID_SPANS: per tile, from the decode)
            if const_expr(
                mode == GROUPED_M and cluster_m > 1 and not persist and not sched & SCHED_GRID_SPANS
            ):
                b_mask = gm_same.select(b_mask, zero)
        if const_expr(
            KQ31_19_569 or W5C or PB_DIMS or R22C_M121 or R23_137
        ):  # (wave 0: A, 1: B, 2: A scales, 3: B scales)
            o_ptr = (wave == 1).select(fx.Int64(fx.ptrtoint(arg_b)), fx.Int64(fx.ptrtoint(arg_a)))
            o_ptr = (wave == 2).select(fx.Int64(fx.ptrtoint(arg_sa)), o_ptr)
            o_ptr = (wave == 3).select(fx.Int64(fx.ptrtoint(arg_sb)), o_ptr)
            o_mask = (wave_n == 1).select(fx.Int32(b_mask), fx.Int32(a_mask))
        if const_expr(KQ31_19_569):
            # One input kind per wave: the two paths must not each hold four pointers and four row strides.
            ld31 = (wave == 1).select(i32_ldb, i32_lda)
            ld31 = (wave == 2).select(i32_ldsa, ld31)
            ld31 = (wave == 3).select(i32_ldsb, ld31)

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
            if const_expr(KQ31_19_569):
                ld = ld31
            if const_expr(W5C):  # (every row stride is the K argument; this wave's operand)
                ld, mask = i32_k, o_mask
            elif const_expr(PB_DIMS):
                ld = i32_k
            # persistent grouped-M cluster: B multicast only where the cluster's m tiles share an expert
            if const_expr(len(dec) > 9 and w % 2 == 1):
                if const_expr(sched & SCHED_B_SPANS):  # (the decode's bits: x positions in this y row)
                    mask = dec[9] << (ly * cluster_m)
                else:
                    mask = dec[9].select(mask, zero)
            pad = 0
            eoff = fx.Int64(0)
            if const_expr(mode == GROUPED_M and w % 2 == 1):  # b [G, N, K], its scales [G, N / 32, ...]
                eoff = (
                    fx.Int64(expert)
                    * fx.Int64(
                        (k_n if const_expr(R21F_64) else (w5_n if const_expr(PB_DIMS) else i32_n))
                        // (32 if w == 3 else 1)
                    )
                    * fx.Int64(ld)
                )
            if const_expr(w < 2):  # [R/16][K * 16]: one TDM row per 16 rows
                rows, row0, rows_valid = rows // 16, blk // 16, (rows_valid + 15) // 16
                inner = step = SUPER_K * 16
                total, kb, ld = klen * 16, k0 * 16, ld * 16
            else:  # [R/32][K/128][32][4] (variable-K token offsets are multiples of 128)
                rows, inner = rows // 32, SUPER_K
                step, total, row0 = SUPER_K, (klen + 127) // 128 * 128, blk // 32
                if const_expr(KQ31_19_569 and w == 2):
                    # An odd 304-row block starts mid-way through a 32-row scale panel, still within 10 panels.
                    rows_valid = rows_valid + (blk & 16)
                rows_valid, kb = (rows_valid + 31) // 32, k0
            ext1 = (rows_valid > zero).select(rows_valid, zero)
            if const_expr(WA_TINY or KQ31_ROW3):
                ext1 = fx.Int32(rows)  # both output dimensions are multiples of 256
            addr = (
                (o_ptr if const_expr(KQ31_19_569 or W5C or PB_DIMS) else fx.Int64(fx.ptrtoint(ptr)))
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
            if const_expr(
                PBASE
            ):  # (slots 0 and 1 in words 2 and 3, slot 2 last: the slots are not evenly spaced)
                words = [
                    *_addr_words(addr),
                    lds0 + p384_off[w][0],
                    lds0 + p384_off[w][1],
                    fx.Int32(step),
                    total,
                ]
                tail = [lds0 + p384_off[w][2]]
            else:
                words = [*_addr_words(addr), lds0 + BASE[w], fx.Int32(STAGE[w]), fx.Int32(step), total]
                tail = []
            return words + [g1[0], g1[2] & fx.Int32(-65536), g1[3], g1[4], g1[5], g1h[0], g1h[3]] + tail

        def _desc(dec, owner_fast=True):
            if const_expr((R22C_M121 or R23_137) and owner_fast):
                iw = _opq(wave)
                raw = iw < 2
                is_b = (iw & 1) == 1
                row = is_b.select(dec[3] + dec[5] * i32_n, dec[0])
                valid = is_b.select(dec[4], dec[2])
                valid = (valid > zero).select(valid, zero)
                ext = raw.select((valid + 15) >> 4, (valid + 31) >> 5)
                step = raw.select(fx.Int32(2048), fx.Int32(128))
                nr = is_b.select(fx.Int32(24), fx.Int32(16))
                outer = raw.select(nr, nr >> 1)
                total = raw.select(i32_k << 4, i32_k)
                ld = i32_k
                # The raw data is grouped by 16 rows; both start rows sit on a 32-row boundary.
                ix = raw.select(row, row >> 5)
                addr = o_ptr + fx.Int64(ix) * fx.Int64(ld)
                stride = raw.select(ld << 4, ld)
                if const_expr(sched & SCHED_B_SPANS):
                    bm = dec[9] << (ly * cluster_m)
                else:
                    bm = dec[9].select(b_mask, zero)
                mask = (is_b.select(bm, a_mask) & 65535) | fx.Int32(
                    0 if sched & SCHED_MC_STD_TIMEOUT else 1 << 21
                )
                loc = []
                for j in range_constexpr(3):
                    mslot = raw.select(fx.Int32(p384_off[0][j]), fx.Int32(p384_off[2][j]))
                    nslot = raw.select(fx.Int32(p384_off[1][j]), fx.Int32(p384_off[3][j]))
                    loc.append(lds0 + is_b.select(nslot, mslot))
                # K is a multiple of 128 and starts at 0, so P384 does not read the half-step fields.
                return [
                    *_addr_words(addr),
                    loc[0],
                    loc[1],
                    step,
                    total,
                    mask,
                    ext << 16,
                    step << 16,
                    outer,
                    stride,
                    mask,
                    step << 16,
                    loc[2],
                ]
            if const_expr(R22C_124):
                # Four physical slots, full 256 rows; K tail, empty experts and rotation stay with _prepare.
                raw = wave < 2
                row = (wave_n == 0).select(dec[0], dec[3])
                ix = raw.select(row, row >> 5)
                kb = raw.select(dec[6] << 4, dec[6])
                addr = o_ptr + fx.Int64(ix) * fx.Int64(i32_k) + fx.Int64(kb)
                total = raw.select(dec[7] << 4, ((dec[7] + 127) >> 7) << 7)
                step = raw.select(fx.Int32(2048), fx.Int32(128))
                rows = raw.select(fx.Int32(16), fx.Int32(8))
                ld = raw.select(i32_k << 4, i32_k)
                loc_ab = (wave_n == 0).select(fx.Int32(BASE[0]), fx.Int32(BASE[1]))
                loc_sc = (wave_n == 0).select(fx.Int32(BASE[2]), fx.Int32(BASE[3]))
                loc = lds0 + raw.select(loc_ab, loc_sc)
                dist = raw.select(fx.Int32(32768), fx.Int32(1024))
                mask = (o_mask & 65535) | fx.Int32(0 if sched & SCHED_MC_STD_TIMEOUT else 1 << 21)
                return [
                    *_addr_words(addr),
                    loc,
                    dist,
                    step,
                    total,
                    mask,
                    rows << 16,
                    step << 16,
                    rows,
                    ld,
                    mask,
                    step << 16,
                ]
            if const_expr(WA_QUAD):
                # Whole 256 x 256 tiles; A / B panels are 16 rows each, scale panels 8 rows each.
                # A wave's slots and strides are fixed for the call: only the global offset and valid K range change.
                raw = wave < 2
                row = (wave_n == 0).select(dec[0], dec[3])
                idx = raw.select(row, row >> 5) * i32_k + raw.select(dec[6] << 4, dec[6])
                total = raw.select(dec[7] << 4, ((dec[7] + 127) >> 7) << 7)
                step = raw.select(fx.Int32(2048), fx.Int32(128))
                rows = raw.select(fx.Int32(16), fx.Int32(8))
                ld = raw.select(i32_k << 4, i32_k)
                loc_ab = (wave_n == 0).select(fx.Int32(BASE[0]), fx.Int32(BASE[1]))
                loc_sc = (wave_n == 0).select(fx.Int32(BASE[2]), fx.Int32(BASE[3]))
                loc = lds0 + raw.select(loc_ab, loc_sc)
                dist = raw.select(fx.Int32(32768), fx.Int32(1024))
                return [
                    *_addr_words(o_ptr + fx.Int64(idx)),
                    loc,
                    dist,
                    step,
                    total,
                    o_mask,
                    rows << 16,
                    step << 16,
                    rows,
                    ld,
                    o_mask,
                    step << 16,
                ]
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
            if const_expr(WA_QUAD and nxt is not None):
                t_g13 = nxt[2].select(fx.Int32(16 << 16), t_g13)
                t_g14 = nxt[2].select(fx.Int32(1), t_g14)
            last_slot = (supers - 1) % NB

            def _prepare(slot, delta, drain_past=False):
                if const_expr(PBASE):
                    # (a constant slot of the three. SCHED_P384: never past the last K step, since the tile has a
                    # multiple of 3, at least 6. SCHED_WG_OVL: K is the expert's token count, so the last revolution's
                    # refills and the seam's loads for a short next tile can be past it: those are a 16-byte stand-in
                    # into this wave's P384_DUMMY bytes, one row of the last step's address without multicast, not a
                    # re-load of that step into its slot -- the queue keeps its shape and no slot is re-written behind
                    # a later load. ``seam``: the next tile's loads made in this tile's seam, from opaque copies)
                    lds = (t_lds, t_lds_step, d[13])[slot]
                    total = t_total
                    g10, g13, g14 = t_g10, t_g13, t_g14
                    if const_expr(WGO):
                        past = delta > last_delta
                        delta = past.select(last_delta, delta)
                        lds = past.select(lds0 + p384_dummy + wave * 16, lds)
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
                if const_expr(MM31_RING4 and nxt is not None):
                    # Slot consumed by this step. A non-ring trailing replay is never read:
                    # _loads_next retires all inputs before new prologue loads. No skip path.
                    d_n, follow = nxt[:2]
                    if const_expr(drain_past or slot != 0):
                        use = follow if const_expr(drain_past) else past & follow
                        fallback = last_delta if const_expr(drain_past) else past.select(last_delta, delta)
                        delta = use.select((delta - t_step) - last_delta, fallback)
                        a_lo, a_hi = use.select(d_n[0], t_lo), use.select(d_n[1], t_hi)
                        total = use.select(d_n[5], t_total)
                    w2 = w4 << 16
                elif const_expr(KQ31_ROW3 and nxt is not None):
                    # Per-wave rows, masks, row strides fixed; K bound, A / B bases, total width from the expert table.
                    # Off the ring, _loads_next overwrites slot 0 after its wait for 0; the refilled copy is unused.
                    if const_expr(True):
                        d_n, follow31 = nxt[:2]
                        if const_expr(drain_past):
                            use31 = follow31
                            delta = use31.select((delta - t_step) - last_delta, last_delta)
                        else:
                            use31 = past & follow31
                            delta = use31.select(
                                (delta - t_step) - last_delta, past.select(last_delta, delta)
                            )
                        a_lo = use31.select(d_n[0], t_lo)
                        a_hi = use31.select(d_n[1], t_hi)
                        total = use31.select(d_n[5], t_total)
                elif const_expr(KQ31_WRAP5 and nxt is not None):
                    # to_next unchanged: the last tile keeps _loads_next's final drain, the cluster the old mask.
                    # Each step refills its slot past the read-done barrier; the last three no longer hit one slot.
                    if const_expr(True):
                        d_n = nxt[0]
                        cross31 = delta >= fx.Int32(28) * t_step
                        delta = cross31.select(fx.Int32((slot + 2) % 3) * t_step, delta)
                        a_lo, a_hi = cross31.select(d_n[0], t_lo), cross31.select(d_n[1], t_hi)
                        w0, w2 = cross31.select(d_n[6], w0), cross31.select(d_n[7], w2)
                elif const_expr(KQ31_FULL and nxt is not None and not drain_past):
                    # Steady state only; the drain keeps the original next / last branches.
                    past = None
                elif const_expr(R22C_124 and nxt is not None):
                    d_n, to_next = nxt[:2]
                    if const_expr(drain_past):
                        slot = to_next.select(fx.Int32(slot), last_slot)
                        delta = to_next.select(delta - supers * t_step, last_delta)
                        a_lo, a_hi = to_next.select(d_n[0], t_lo), to_next.select(d_n[1], t_hi)
                        total = to_next.select(d_n[5], t_total)
                    elif const_expr(slot != 0):
                        # A refill's slot 0 outside the drain stays within the current expert; other slots may cross it.
                        jn = past & to_next
                        a_lo, a_hi = jn.select(d_n[0], t_lo), jn.select(d_n[1], t_hi)
                        total = jn.select(d_n[5], t_total)
                        slot = (past & ~to_next).select(last_slot, fx.Int32(slot))
                        delta = jn.select(delta - supers * t_step, past.select(last_delta, delta))
                    w2 = w4 << 16
                elif const_expr(nxt is not None):
                    # refill_next: past the last K step, the next tile's K step (delta - supers steps) into this slot
                    d_n, to_next = nxt[:2]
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
                    if const_expr(WA_TINY and drain_past):
                        # Off the ring, the drain's last step reloads the same bytes; only the first 16 B are rewritten;
                        # the real next-tile loads stay with _loads_next after the drain and the cluster barrier.
                        w3 = jn.select(d_n[8], fx.Int32(16 << 16))
                        w4 = jn.select(d_n[9], fx.Int32(1))
                else:
                    delta = past.select(last_delta, delta)
                    if const_expr(c_early or persist):
                        slot = past.select(last_slot, fx.Int32(slot))
                if const_expr(persist):
                    slot = _phys(slot, rot)
                if const_expr(WA_QUAD and nxt is not None):
                    # B waves on full-depth rounds only; delta is already reduced to 0..3 (B is 2048 bytes a step).
                    slot = wa_bc.select(delta >> 11, slot)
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
                        if const_expr(KQ31_C0_376_28 and (w == 1)):
                            addrs[w].append(
                                _pin(_planar(BASE[w] + par * po, lb + _phys(slot, rot) * STAGE[w]))
                            )
                        else:
                            addrs[w].append(_planar(BASE[w] + par * po, lb + _phys(slot, rot) * STAGE[w]))
                    else:
                        addrs[w].append(_planar(BASE[w] + slot * STAGE[w] + par * po, lb))
            return addrs

        def _split_addrs():
            """(the B-split step: kpair 1, non-persistent) per operand and stage: (LDS base, displacement). A base
            serves the stages whose loads stay within the 16-bit DS offset from it (A: 2, B: 1, the scales: all),
            so the K loop holds 7 base VGPRs, not one per stage and operand"""
            out = []
            for w, (lb, _) in enumerate(READS):
                if const_expr(
                    PBASE
                ):  # (the slots' own offsets, P384_BASES; pinned: not rebuilt from the lane offsets)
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

        def _rmem(n, v):
            t = fx.make_rmem_tensor(n, fx.Int32)
            t.store(v)
            return t

        def _wmma(
            sel_n, sel_m, ru=0
        ):  # opsel: which half of its scale VGPR (ROW0 / ROW1) an operand's 16 rows use
            f8 = fx.Float8E4M3FN
            if const_expr(ru):  # (SCHED_MMA_REUSE) 1: matrix_a_reuse, 2: matrix_b_reuse
                op = fx.rocdl.WMMAScale(
                    16,
                    16,
                    WMMA_K,
                    f8,
                    f8,
                    fx.Float32,
                    opsel_a=sel_n,
                    opsel_b=sel_m,
                    reuse_a=ru == 1,
                    reuse_b=ru == 2,
                )
            else:
                op = fx.rocdl.WMMAScale(16, 16, WMMA_K, f8, f8, fx.Float32, opsel_a=sel_n, opsel_b=sel_m)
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
        if const_expr(KQ31_C0_376_28 or REV or sched & (SCHED_FIRST_STEP_SETS_C | SCHED_NP_FIRST_SETS_C)):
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
        # (SCHED_WG_OWN2) B0's last fragment group, even / odd K steps
        own_b = [fx.make_rmem_tensor(16, fx.Int32) for _ in range_constexpr(2)] if const_expr(OWN2) else None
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
                fx.Int64(fx.ptrtoint(arg_c)) + (fx.Int64(out_row0) * fx.Int64(k_ldc) + fx.Int64(blk_n)) * OB
            )
            if const_expr(mode == VARIABLE_K):  # out [G, M, ldc]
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
            """(SCHED_P384) a 16-byte TDM load into this wave's stand-in LDS: one TENSORcnt op where a tile has none of
            the schedule's (the first tile's write-back before it, the last tile's next tile)."""
            a = fx.Int64(fx.ptrtoint(arg_a))
            g0 = [
                1,
                _opq(lds0) + p384_dummy + _opq(wave) * 16,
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

        def _c_pre_load(dec):
            """c_pre (wave 3): the first ``c_pre`` rows of tile ``dec``'s old C into their own LDS."""
            m_ext, _, c_addr = _c_geo(dec)
            _load_c(lds0 + PRE_BASE, c_addr, c_pre, m_ext)

        p384_ad = []  # (SCHED_P384) the B-split step's read addresses, made before the tile loop

        def _wr_seed(rot):
            ad = _stage_addrs(rot)
            for i in range_constexpr(N_SA):
                seed_sa[0][i].store(Vec.from_elements([lds_load_b32(ad[2][0], i * SUPER_K)[0]], fx.Int32))
            for i in range_constexpr(N_SB):
                seed_sb[0][i].store(Vec.from_elements([lds_load_b32(ad[3][0], i * SUPER_K)[0]], fx.Int32))
            for i in range_constexpr(half_m):
                seed_a[i].store(_load_frag(ad[0][0], i))
            own_b[0].store(_load_frag(ad[1][0], half_n - 1))
            for i in range_constexpr(half_n - 1):
                seed_b[i].store(_load_frag(ad[1][0], i))

        def _rv_put(rv_dst, wait):
            rows_t = N_PRIV * 16
            own = wave * (N_PRIV * PRIV_BLK)
            dst = rocdl.readfirstlane(T.i64, rv_dst)
            g0 = Vec.from_elements([fx.Int32(1), lds0 + own + C_BASE, *_addr_words(dst)], fx.Int32)
            g1 = _tdm_group1(0, PRIV_ROW, rows_t, fx.Int32(WN * OB), fx.Int32(rows_t), k_ldc * OB, 0)
            g1[0] = g1[0] & fx.Int32(~(1 << 21))
            desc = tdm_ops.TDMDescriptor2D(as_ir_value(g0), as_ir_value(Vec.from_elements(g1, fx.Int32)))
            rocdl.s_wait_dscnt(wait)
            tdm_ops.tensor_store_2d(desc, cache_policy=C_NT)
            _llvm.inline_asm(
                None,
                [as_ir_value(desc.dgroup0), as_ir_value(desc.dgroup1)],
                "s_wait_xcnt 0x0",
                "s,s,~{memory}",
                has_side_effects=True,
            )

        def _tile(dec, rot, nxt=None, ahead=None, short31=False):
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
                if const_expr(WA_TINY):
                    # At four steps rot_n == rot; the data and scale slots of the unchanged side are all in place.
                    # Only each slot's first 16 B are refetched; queue counts, addresses and multicast masks stay.
                    fixed_side = (nd[3] == dec[3]).select(fx.Int32(1), zero)
                    # At 1..3 steps both tiles reload from physical slot 0; valid B / SB slots of the same column stay.
                    keep = more_tiles & (supers <= 4) & (nd[5] == dec[5]) & (wave_n == fixed_side)
                    d_next[8] = keep.select(fx.Int32(16 << 16), d_next[8])
                    d_next[9] = keep.select(fx.Int32(1), d_next[9])
                if const_expr(WA_QUAD):
                    # This tile's first three slots load in the last tile's last three steps; slot 4 in its first step.
                    # So the reuse tests ask whether the next tile is in the same row and whether this one continues.
                    keep3 = wa_bc & (dec[0] >= 1024)
                    keep0 = wa_bc & (dec[0] < 5120) & more_tiles
                    d_next[8] = keep0.select(fx.Int32(16 << 16), d_next[8])
                    d_next[9] = keep0.select(fx.Int32(1), d_next[9])
                    pnxt = (d_next, to_next, keep3, keep0)
                else:
                    pnxt = (d_next, to_next)
            skip = None
            if const_expr(R23_176):
                # Kept apart from the 1..3-step tiles off the ring on both sides, which keep the short-step behaviour.
                skip = keep & (supers == 4)
            if const_expr(sched & SCHED_OPERAND_REUSE):
                # a tile of <= NB K steps whose next one is the same expert's on this wave's operand rows (A: the
                # same m tile, B: the same n tile) leaves them in the slots, where the next tile reads them (its
                # K step j in this one's slot of step j: the ring's rotation carries over, or both start at 0):
                # the wave issues no load past this tile's
                own_rows = (wave_n == 0).select(nd[0] - dec[0], nd[3] - dec[3]) == zero
                skip = more_tiles & (supers <= NB) & (nd[5] == dec[5]) & own_rows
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
                if const_expr(short31):
                    # A0..8: 144 rows private to a wave pair; A9 is shared by four waves, each doing 64 columns.
                    # The lower waves swap B's halves, so shared rows need only Q4; every wave drops the last 4 of Q5.
                    _half31 = fx.index_cast(T.index, wave_m * 4 * GEO[0])
                    _scale31 = fx.index_cast(T.index, wave_m * 2 * SUPER_K)
                    last31 = fx.index_cast(T.index, wave_m * 10 * GEO[0])
                    odd31 = fx.index_cast(T.index, (fx.Int32(bid_x) & 1) * 64)
                    _back31 = fx.index_cast(T.index, (wave_m * kgrp) * 5 * SUPER_K)
                    raw31_0 = [
                        _planar(BASE[1], (b_byte | (((tid >> 6) ^ 0) << 13)) + _phys(slot31, rot) * STAGE[1])
                        for slot31 in range_constexpr(3)
                    ]
                    raw31_1 = [
                        _planar(BASE[1], (b_byte | (((tid >> 6) ^ 1) << 13)) + _phys(slot31, rot) * STAGE[1])
                        for slot31 in range_constexpr(3)
                    ]
                    sc31_0 = [
                        _planar(BASE[3], (sb_byte | (((tid >> 6) ^ 0) << 8)) + _phys(slot31, rot) * STAGE[3])
                        for slot31 in range_constexpr(3)
                    ]
                    sc31_1 = [
                        _planar(BASE[3], (sb_byte | (((tid >> 6) ^ 1) << 8)) + _phys(slot31, rot) * STAGE[3])
                        for slot31 in range_constexpr(3)
                    ]
                    midscale31 = [
                        _planar(
                            BASE[2],
                            (
                                ((tid >> 6) * (1 - kgrp) * 5 + 4) * SUPER_K
                                + lane * 4
                                + (fx.Int32(bid_x) & 1) * 64
                            )
                            + _phys(slot31, rot) * STAGE[2],
                        )
                        for slot31 in range_constexpr(3)
                    ]

            if const_expr(not (KQ31_C0_376_28 or REV or sched & SCHED_NP_FIRST_SETS_C)):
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

            r21_bases = []
            if const_expr(R21W_PIN):
                for index in range_constexpr(4):
                    bs = wa_four.select(fx.Int32(index), _phys(index % 3, rot))
                    ptr_b = _planar(BASE[1], b_byte + bs * STAGE[1])
                    r21_bases.append(ptr_b)

            def _wa_b_addr(st, actual):
                if const_expr(R21W_PIN and actual % 3 == st):
                    return r21_bases[actual]
                # At full depth B's physical slot is the K index; otherwise the three-slot ring.
                slot = wa_four.select(fx.Int32(actual), _phys(st, rot))
                return _planar(BASE[1], b_byte + slot * STAGE[1])

            def _seed_thunks(stage, parity=0, full=False, wa_end=False):
                """Producers of the next stage's scales and first-half fragments: (early, tail). ``full``
                (SCHED_WG_DEFER, the prologue): the tail's last fragment too, which a steady step reads itself."""

                def _scale(
                    seed, ad, i, is_a=False
                ):  # one scale VGPR: the E8M0 bytes of 32 rows x 128 K, 4 per lane
                    def load():
                        addr, disp = ad[stage]
                        if const_expr(short31):
                            if const_expr(is_a):
                                addr = addr + odd31
                                if const_expr(i == 4):
                                    addr, disp = midscale31[stage], disp - 4 * SUPER_K
                            elif const_expr(i < 2):
                                addr = sc31_0[stage]
                            else:
                                addr, disp = sc31_1[stage], disp - 2 * SUPER_K
                        seed[i].store(
                            Vec.from_elements([lds_load_b32(addr, disp + i * SUPER_K)[0]], fx.Int32)
                        )

                    return load

                # (the B-split step: the scales of A0 and B0 only, a K step loads the others where they are needed,
                # and B0's last fragment and scale VGPR itself)
                cut = 1 if const_expr(WGD and not full and not OWN2) else 0
                assert not OWN2 or parity == 0
                sa_s, sb_s = seed_sa[stage % len(seed_sa)], seed_sb[stage % len(seed_sb)]
                head = [
                    _scale(sa_s, ad_sa, i, True) for i in range_constexpr(N_SA if GB is None else N_SA // 2)
                ]
                head += [_scale(sb_s, ad_sb, i) for i in range_constexpr(N_SB if GB is None else NSB0)]
                a_th = [
                    (lambda i=i: seed_a[i].store(_load_frag(ad_a[stage][0], i, ad_a[stage][1])))
                    for i in range_constexpr(
                        GA[0] if const_expr(GA is not None) else half_m - (cut if parity else 0)
                    )
                ]
                b_dst = seed_b[: half_n - 1] + [own_b[stage % 2]] if const_expr(OWN2) else seed_b
                b_base = ad_b[stage][0]
                if const_expr(short31):
                    b_base = raw31_0[stage]
                if const_expr(WA_QUAD):
                    # The prologue and the last step issue the next tile's B0; the other three steps B1, B2, B3.
                    actual = 0 if full or wa_end else (3 if stage == 0 else stage)
                    b_base = _wa_b_addr(stage, actual)
                b_th = [
                    (lambda i=i: b_dst[i].store(_load_frag(b_base, i, ad_b[stage][1])))
                    for i in range_constexpr(GB[0] - 1 if GB is not None else half_n - (0 if parity else cut))
                ]
                if const_expr(
                    OWN2
                ):  # (the last B group's other-parity registers are free: with the early seeds)
                    return head + a_th + b_th[-1:], b_th[:-1]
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
                skip=None,
                extra=None,
                tie=False,
                s3e=None,
                wa_end=False,
                drain_past=False,
                wc_row=False,
                r23_late=False,
                rn=None,
            ):
                """One 128-wide K step: four quadrants of the wave tile, at most three fragment groups live; the
                second-half fragments of this step and the first half of the next are read in between the WMMAs.
                At a slot's last step the slot is refilled with the K offset ``future_delta`` (None: not).
                ``more`` (drain): whether a later step runs, else its slot fence and barrier are skipped.
                ``half``: only the wave's first m half (SCHED_IDLE_DEAD_HALVES). ``fence_if`` (refill_next drain,
                SCHED_DRAIN_NO_FENCE): whether the barrier also fences the loads of the next K step (False: never,
                the next tile's prologue does; None: always). ``zero_c``: the step's WMMAs write the accumulators
                (the tile's first K step, SCHED_FIRST_STEP_SETS_C / SCHED_FIRST_REV_SETS_C). ``skip`` (drain,
                SCHED_OPERAND_REUSE): whether the wave leaves its operand in the slots (no refill). ``extra``
                (SCHED_P384): loads issued past the barrier ahead of the refill. ``tie`` (SCHED_HEAD_TIE, the B-split
                step): A0's first scale VGPR goes through ``_head_tie`` ahead of the step's first read group."""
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
                if const_expr(OWN2):
                    assert parity == 0
                    b0 = seed_b[: half_n - 1] + [own_b[stage % 2]]
                rocdl.sched_barrier(0)
                refill = boundary and future_delta is not None
                prepared = _prepare(future_slot, future_delta, drain_past) if const_expr(refill) else None
                # (bit 735, the drain's steps 0 and 1) the next tile's load into this step's slot, made here as a refill's
                rn_desc = rn() if const_expr(rn is not None) else None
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
                    if const_expr(short31 and kind == "b"):
                        addr = raw31_1[stage]
                    if const_expr(WA_QUAD and kind == "b"):
                        addr = _wa_b_addr(stage, 3 if wa_end else stage)
                    nxt[key] = [None] * n

                    def _go(i):
                        nxt[key][i] = _rmem(16, _load_frag(addr, i if short31 and kind == "b" else n + i))

                    return {i: [lambda i=i: _go(i)] for i in range_constexpr(n)}

                def _mk_rows(key, first, n):  # (the split step) A fragments first .. first + n into nxt[key]
                    nxt[key] = [None] * n

                    def _go(i):
                        if const_expr(short31 and first + i == 9):
                            nxt[key][i] = _rmem(16, _load_frag(addr_a[stage] - last31, 9))
                        else:
                            nxt[key][i] = _rmem(16, _load_frag(addr_a[stage], first + i))

                    return {i: [lambda i=i: _go(i)] for i in range_constexpr(n)}

                def _quad_b(wm0, wn0, act, wt, produce, pre=None):
                    # (the B-split step) a B-slow quadrant whose thunks stay where they are: a load into the
                    # registers of a fragment last read just before it is not hoisted above those reads
                    if const_expr(pre is not None):
                        pre()
                    for pos in range_constexpr(len(act) * len(wt)):
                        i, j = pos % len(act), pos // len(act)
                        if const_expr(TURN):
                            # j varies slowest; A reuse within a column, B reuse across a column seam on one row.
                            # Q4 / Q5's last column not reversed: keeps A0's cross-step read, no extra drain at W95.
                            straight_end = wn0 == 8
                            if const_expr(j == 1 or (j == 3 and not straight_end)):
                                i = 3 - i
                            ru_turn = (
                                1 if pos % 4 != 3 else (2 if j < 2 or (j == 2 and not straight_end) else 0)
                            )
                            _mma(wm0 + i, wn0 + j, act[i], wt[j], sa_k, sb_k, zero_c, ru_turn)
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
                    # (s3e, SCHED_SLOT3_EARLY: whether this is the tile's step 0) slot 1 landed at the extra barrier or
                    # waits here, slot 2's A / B load went out behind this wave's s3 store, which the wait leaves in flight
                    if const_expr(rn is not None and stage == 1):
                        # (bit 735) the next tile's first slot went out behind this tile's last K step: it stays in flight
                        if more_tiles:
                            tdm_ops.tensor_wait(fence_out + 1)
                        else:
                            tdm_ops.tensor_wait(fence_out)
                    elif const_expr(s3e is not None and B1L):
                        # (bit 730) wave 1's queue at the tile's step 0 ends s3, B1', B2': B1' landed leaves one in flight
                        if s3e & (wave != 1):
                            tdm_ops.tensor_wait(fence_out + 1)
                        else:
                            tdm_ops.tensor_wait(fence_out)
                    elif const_expr(s3e is not None):
                        if s3e:
                            tdm_ops.tensor_wait(fence_out + 1)
                        else:
                            tdm_ops.tensor_wait(fence_out)
                    elif const_expr(skip is None or R23_176):
                        tdm_ops.tensor_wait(fence_out)
                    else:
                        # a wave that refilled nothing since this tile's loads has only its later K steps in flight
                        if skip:
                            tdm_ops.tensor_wait(max(0, fence_out - stage))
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
                        if const_expr(RV_SPLIT and drain_past and stage == 0):
                            # Meet before the round's first multicast; WG barrier and single cluster notify unchanged.
                            cluster.cluster_wait()
                        rocdl.s_barrier_signal(_WG_BARRIER)
                    elif const_expr(boundary and has_next):
                        if more:
                            if const_expr(WC_FUSED and stage == 1):
                                # The third step needs only X2; the X0 after the current tile may stay in flight.
                                if more_tiles:
                                    tdm_ops.tensor_wait(1)
                                else:
                                    tdm_ops.tensor_wait(0)
                            else:
                                tdm_ops.tensor_wait(fence_out)
                            rocdl.s_barrier_signal(_WG_BARRIER)
                    rocdl.sched_barrier(0)

                def _wait_refill():
                    if const_expr(boundary and has_next and more is None):
                        # (LLVM hoists the wait above the slack WMMAs)
                        if const_expr(KQ27_PINW):
                            rocdl.sched_barrier(0)
                        rocdl.s_barrier_wait(_WG_BARRIER)
                        if const_expr(rn_desc is not None):
                            # (bit 735) every wave is past this slot: the next tile's K step `stage` into it
                            if more_tiles:
                                tdm_ops.tensor_load_2d(rn_desc)
                        if const_expr(extra is not None):
                            for thunk in extra:
                                thunk()
                        if const_expr(refill and skip is None):
                            tdm_ops.tensor_load_2d(prepared)
                        elif const_expr(R23_176 and refill and stage == 0):
                            # Wait only for this wave's old inputs or C; a WG barrier precedes the next cross-wave use.
                            if skip:
                                tdm_ops.tensor_wait(1)
                            else:
                                tdm_ops.tensor_load_2d(prepared)
                        elif const_expr(R23_176 and refill and stage == 3):
                            # Wait only for this wave's old inputs or C; a WG barrier precedes the next cross-wave use.
                            if skip:
                                tdm_ops.tensor_wait(0)
                            else:
                                tdm_ops.tensor_load_2d(prepared)
                        elif const_expr(refill):
                            if skip.select(zero, fx.Int32(1)) != zero:
                                tdm_ops.tensor_load_2d(prepared)
                    elif const_expr(boundary and has_next):
                        if more:
                            rocdl.s_barrier_wait(_WG_BARRIER)
                    rocdl.sched_barrier(0)

                slack = max(1, n_slots // 4) + (12 if r23_late else 0)
                early, tail = (
                    _seed_thunks(next_stage, 0 if const_expr(GA is not None) else parity, wa_end=wa_end)
                    if const_expr(has_next)
                    else ([], [])
                )
                q2, q3 = {slack - 1: [_wait_refill]}, {}
                if const_expr(r23_late):
                    q2[11] = [_sig]
                for i, t in enumerate(early):  # Q2 after the slack, then the front of Q3 ...
                    if const_expr(WQG):
                        # The 8 b32 reads were one per WMMA 37..44; four per side as a group pair up as 2addr.
                        # The 4 A0 and double-buffered B3 move behind 39, 39, 40, 40, 41; B0..2 stay behind WAR.
                        p = slack + (i // 4 if i < 8 else 2 + (i - 8) // 2)
                    else:
                        p = slack + i
                    if p < n_slots:
                        _chain(q2, p, t)
                    else:
                        _chain(q3, min(p - n_slots, n_slots - 1), t)
                if const_expr(WGD):
                    # (the last quadrant takes the spanning operand's groups in turn: group i is last read at
                    # WMMA grp * (i + 1) - 1 of it, and its seed read comes WG_DEFER WMMAs on; the last group is
                    # the step's own, WG_DEFER - 1 WMMAs into Q0, where it is read in its last group of WMMAs)
                    grp = half_m if const_expr(parity == 0) else half_n
                    for i, t in enumerate(tail):
                        _chain(q3, grp * (i + 1) - 1 + WG_DEFER, t)
                else:
                    for i, t in enumerate(
                        tail
                    ):  # ... and the last fragment group's reuse slots at the end of Q3
                        _chain(q3, n_slots - len(tail) + i, t)

                def _own():  # (SCHED_WG_DEFER) this step's own last group of the operand its quadrants span
                    if const_expr(parity == 0):
                        seed_b[half_n - 1].store(_load_frag(ad_b[stage][0], half_n - 1, ad_b[stage][1]))
                    else:
                        seed_a[half_m - 1].store(_load_frag(ad_a[stage][0], half_m - 1, ad_a[stage][1]))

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
                                nxt[key][j] = _rmem(16, frag)

                        return load

                    def _sc(
                        lst, w, i, sep=False
                    ):  # scale VGPR i of this K step (operand w: 2 A, 3 B) into lst[i]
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
                    # Last B2 load: W67. Finish all LDS reads and check the TDM fence
                    # before notification; W73..80 consume only register fragments.
                    # The first access to the new slot stays after the W80 wait.
                    _at(a0_end + DF - (8 if NOTIFY else 4), _sig)
                    _at(a0_end + DF, _wait_refill)
                    # In steady steps 0 and 1, the first WMMA of the next step can run as soon as
                    # its B0f0 and SB0 return. Issue these at W83; A0f3 (first needed at W3 of the next
                    # step) takes their old W87 slot. Keep the backedge and the drain in the old order.
                    roll = ROLL_B0 and refill and next_stage != 0
                    for i, t in enumerate(a_seed):
                        if const_expr(roll and i == 3):
                            _at(a0_end + i + DF, head[N_SA // 2])
                            _at(a0_end + i + DF, tail[0])
                            _at(5 * nq + _end(0) + DF, t)
                        else:
                            _at(a0_end + i + DF, t)
                    for i, t in enumerate(
                        head[: N_SA // 2]
                    ):  # (A0's scale VGPR i: its fragments 2 i, 2 i + 1)
                        _at(max(a0_end + 2 * i + 1 + DS, a0_end + DF), t)
                    for k, t in enumerate(head[N_SA // 2 :]):  # B0 into B2's
                        if const_expr(roll):
                            if const_expr(k > 0):
                                _at(5 * nq + _end(0) + DF, t)
                        elif const_expr(SBG):  # (with B0's seed group, ahead of its fragments)
                            if const_expr(k > 0):
                                _at(5 * nq + _end(0) + DF, _mem_fence)
                            _at(5 * nq + _end(0) + DF, t)
                        else:
                            _at(5 * nq + _end(2 * k + 1) + DS, t)
                    for j, t in enumerate(tail):
                        if const_expr(not roll or j > 0):
                            _at(5 * nq + _end(j) + DF, t)
                    if const_expr(
                        s3e is not None
                    ):  # (SCHED_SLOT3_EARLY) the tile's step 0, past its second quadrant

                        def _slot3():
                            # every wave's own s1 / s2 (the stores of the LDS slot 2's A / B take) done, then the barrier;
                            # wave 1's queue is B0', s0, s1, s2, B1', s3 (B1' may stay in flight), the others' end in s3
                            if s3e:
                                if const_expr(RN):  # (bit 735: every wave's queue ends s1, s2, s3)
                                    tdm_ops.tensor_wait(1)
                                elif wave == 1:
                                    tdm_ops.tensor_wait(2)
                                else:
                                    tdm_ops.tensor_wait(1)
                                rocdl.s_barrier_signal(_WG_BARRIER)
                                rocdl.s_barrier_wait(_WG_BARRIER)
                                if (
                                    wave < 2
                                ):  # (A2' / B2'; waves 2 and 3 loaded slot 2's scales with the first slots)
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
                    if const_expr(short31):
                        prev31_0 = nxt["a2"][0].load()
                    _quad(a2o, 0, nxt["a2"], b0, q4x, True, pre=_sig)
                    if const_expr(short31):
                        assert GA == (3, 3, 4) and NB == 3 and n_rep == 8 and N_SA == 5 and N_SB == 4
                        assert not q5x or max(q5x) < 12
                        _quad(a2o, half_n, nxt["a2"][:3], nxt["b1"], q5x, True, pre=fence)
                        _llvm.call_intrinsic(None, "llvm.fake.use", [_raw(prev31_0)], [], [])
                    else:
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
                elif const_expr(parity == 0 and WGD):  # (as below, B0's groups one after the other in Q3)
                    q0 = _mk("b", "b1")
                    if const_expr(not OWN2):
                        _chain(q0, WG_DEFER + 1, _own)
                    if const_expr(WQP):
                        # _sig waits for an empty LDS at Q1's end; A1 (no alias with A0) moves to Q0, B1 still first.
                        for jx, reads in _mk("a", "a1").items():
                            _chain(q0, (4 + jx if const_expr(R22B_132) else 8 + 2 * jx), reads[0])
                        _quad(0, 0, a0, b0, q0, False)
                        at_signal = {11: [_sig]} if const_expr(WQE) else {}
                        _quad(0, half_n, a0, nxt["b1"], at_signal, True, pre=fence)
                    else:
                        _quad(0, 0, a0, b0, q0, False)
                        _quad(0, half_n, a0, nxt["b1"], _mk("a", "a1"), True, pre=fence)
                    if const_expr(wc_row):
                        stage0 = [None] * n_rep
                        row_base = [None]

                        def _half_row(start):
                            def make():
                                if const_expr(start == 0):
                                    own_row = _opq(wave * (N_PRIV * PRIV_BLK) + C_BASE)
                                    row_base[0] = base_ptr + own_row + lane16 * PRIV_ROW + kgrp * 16
                                    at0 = fx.Int32(fx.ptrtoint(row_base[0]))
                                    _llvm.call_intrinsic(None, "llvm.fake.use", [_raw(at0)], [], [])
                                for j in range_constexpr(start, start + 4):
                                    stage0[j] = c_frags[j].load().to(fx.BFloat16)

                            return make

                        def _put_row():
                            for j in range_constexpr(n_rep):
                                fx.ptr_store(stage0[j].bitcast(fx.Int8), row_base[0] + j * 32)

                        _chain(q2, 7, _half_row(0))
                        _chain(q2, 11, _half_row(4))
                        _chain(q3, 3, _put_row)
                    before_q2 = fence if const_expr(WQE) else _sig
                    _quad(half_m, half_n, nxt["a1"], nxt["b1"], q2, True, pre=before_q2)
                    _quad(half_m, 0, nxt["a1"], b0, q3, False, pre=fence)
                elif const_expr(WGD):  # (as below, A0's groups one after the other in Q3)
                    q0 = _mk("a", "a1")
                    _chain(q0, WG_DEFER + 1, _own)
                    _quad(0, 0, a0, b0, q0, True)
                    _quad(half_m, 0, nxt["a1"], b0, _mk("b", "b1"), False, pre=fence)
                    _quad(half_m, half_n, nxt["a1"], nxt["b1"], q2, False, pre=_sig)
                    _quad(0, half_n, a0, nxt["b1"], q3, True, pre=fence)
                elif const_expr(parity == 0):  # (A0,B0) -> (A0,B1) -> (A1,B1) -> (A1,B0)
                    _quad(0, 0, a0, b0, _mk("b", "b1"), False)
                    _quad(0, half_n, a0, nxt["b1"], _mk("a", "a1"), True, pre=fence)
                    _quad(
                        half_m,
                        half_n,
                        nxt["a1"],
                        nxt["b1"],
                        q2,
                        True,
                        pre=None if const_expr(r23_late) else _sig,
                    )
                    _quad(half_m, 0, nxt["a1"], b0, q3, True, pre=fence)
                else:  # (A0,B0) -> (A1,B0) -> (A1,B1) -> (A0,B1)
                    _quad(0, 0, a0, b0, _mk("a", "a1"), True)
                    _quad(half_m, 0, nxt["a1"], b0, _mk("b", "b1"), False, pre=fence)
                    _quad(
                        half_m,
                        half_n,
                        nxt["a1"],
                        nxt["b1"],
                        q2,
                        False,
                        pre=None if const_expr(r23_late) else _sig,
                    )
                    _quad(0, half_n, a0, nxt["b1"], q3, False, pre=fence)

            # the output tile: rows / columns past M / N dropped by the stores (and not read by the old-C load)
            m_ext, n_ext, c_addr = _c_geo(dec)
            free_slot = (last_slot + (NB - 1)) % NB  # c_early: the previous K step's slot (logical)
            if const_expr(persist and not P384):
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
            elif const_expr(
                P384 and B1L
            ):  # (bit 730: wave 1's queue is B0', s0, s1, s2, s3 -- four behind its first slot)
                if wave == 1:
                    tdm_ops.tensor_wait(4)
                else:
                    tdm_ops.tensor_wait(5)
            elif const_expr(
                P384
            ):  # (behind the first slot: five of this wave's TDM ops, see the P384 epilogue)
                tdm_ops.tensor_wait(5)
            elif const_expr(WGO):  # (behind it: six of this wave's seven, see the SCHED_WG_OVL epilogue)
                if const_expr(WSL):
                    # B wave: B0 s0 s1 s2 B1 s3; others: X0 X1 s0 s1 s2 s3.
                    # Wait through s2; slot 2 is then released by every wave at the prologue barrier.
                    if wave == 1:
                        tdm_ops.tensor_wait(2)
                    else:
                        tdm_ops.tensor_wait(1)
                else:
                    tdm_ops.tensor_wait(6)
            elif const_expr(not WR_SEED):
                tdm_ops.tensor_wait(NB - 1 + TDM_ADJ)
            seeds0 = [t for grp in _seed_thunks(0, full=True) for t in grp] if const_expr(W5S) else None
            if const_expr(WR_SEED):
                # The first reads and their wait / barrier went out together before the outer loop's decode.
                rocdl.sched_barrier(0)
            elif const_expr(sched & SCHED_RING_NO_BARRIER):
                if tn_prev == zero:  # (else the last drain stage's barrier came after these loads landed)
                    gpu.barrier()
                    if const_expr(
                        W5S
                    ):  # (else the last drain step of the tile before read them, from this slot)
                        for i in range_constexpr(len(seeds0)):
                            seeds0[i]()
            elif const_expr(PB_NEAR):
                gpu.barrier()
                cluster.cluster_signal_once_per_wg()
            elif const_expr(sched & SCHED_PROLOGUE_CLUSTER and use_cluster):  # (the partners enter in step)
                cluster.cluster_barrier()
            else:
                gpu.barrier()
            if const_expr(WSL):
                # Always issued, even for 1..3 steps without a steady loop; _prepare makes the tiny-K dummy.
                tdm_ops.tensor_load_2d(_prepare(2, fx.Int32(2) * t_step))
            if const_expr(not HALF_GRID):
                if const_expr(not W5S and not WR_SEED):
                    for group in _seed_thunks(0, full=True):
                        for thunk in group:
                            thunk()

            if const_expr(B1L):
                # (bit 730) the tile's second B slot is round 0's staging of the write-back before it: every wave's s0
                # has read its LDS (three of the wave's TDM ops behind it: s1, s2, s3), then the barrier, then wave 1's
                # load -- past the seed reads, so the prologue up to here overlaps the stores
                rocdl.sched_barrier(0)
                tdm_ops.tensor_wait(3)
                rocdl.s_barrier_signal(_WG_BARRIER)
                rocdl.s_barrier_wait(_WG_BARRIER)
                if wave == 1:
                    tdm_ops.tensor_load_2d(_prepare(1, t_step))
                rocdl.sched_barrier(0)

            if const_expr(PB_NEAR):
                # Reads only slot 0, already in this WG; all waves still wait for the cluster before the next multicast.
                rocdl.sched_barrier(0)
                cluster.cluster_wait()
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
                # (SCHED_FIRST_REV_SETS_C) _run_steady with its first revolution out of the loop, the first K step
                # writing C (per wave parity: each peel feeds its own loop, which keeps the accumulators' registers)
                # (SCHED_TDM_COUNT) the waits for the ring's loads count the store queued after them
                for g in range_constexpr(UNROLL):
                    adj = TDM_ADJ if const_expr(g < NB - 1) else 0
                    _stage(
                        g,
                        slot_delta[g // KPAIR],
                        NB - 2 + adj,
                        True,
                        parity,
                        zero_c=g == 0,
                        r23_late=R23_170 and g == 2,
                    )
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

            def _c_load():
                """c_early: the old C tile (bf16 rows padded to C_ROW_B) into the free slot (the previous K
                step's, never refilled: see ``_prepare``); waited for by the epilogue's tensor_wait(0)."""
                src, ext = c_addr, m_ext
                if const_expr(c_pre):  # (the early rows are in their own LDS)
                    src = c_addr + fx.Int64(c_pre) * fx.Int64(i32_ldc) * 2
                    ext = (m_ext > c_pre).select(m_ext - c_pre, zero)
                _load_c(lds0 + free_slot * PITCH + c_pre * C_ROW_B, src, tile_m - c_pre, ext)

            rot_n = rot
            if const_expr(
                PBASE
            ):  # (the next tile starts at slot 0 too; its descriptor is made past the steady loop)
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
                if const_expr(
                    GA is not None or GB is not None
                ):  # (the split steps: one block order for every wave)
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

            def _steady_peeled_np():  # (SCHED_NP_FIRST_SETS_C, n_full > 0) _steady's orders, the first revolution peeled
                if const_expr(GA is not None or GB is not None or sched & SCHED_ONE_ORDER):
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
                # load (its LDS held the write-back before) ahead of the first slot's refill. (A peeled first
                # revolution, as SCHED_NP_FIRST_SETS_C's, spills an accumulator in the tile loop.)
                for rev in range(n_full):
                    rev_delta = rev * NB * t_step

                    def _k2():
                        if rev == zero:  # noqa: B023  (called within this iteration)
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

            def _steady_rev():
                # Only K=3072 or K=6144, plus the P384 eligibility checks.
                # All paths run at least one full revolution before the drain.
                def _start():
                    if const_expr(not S3E):
                        tdm_ops.tensor_load_2d(_prepare(2, fx.Int32(2) * t_step))

                for g in range_constexpr(UNROLL):
                    _stage(
                        g,
                        slot_delta[g],
                        NB - 2,
                        True,
                        0,
                        zero_c=g == 0,
                        extra=[_start] if g == 0 and not S3E else None,
                        s3e=(zero == zero) if S3E and g == 0 else None,
                    )
                if const_expr(PAIRREV):
                    for i in range((n_full - 1) // 2):
                        for g in range_constexpr(UNROLL):
                            _stage(
                                g,
                                (i * 2 + 1) * NB * t_step + slot_delta[g],
                                NB - 2,
                                True,
                                0,
                                tie=HEAD_TIE and g == 0,
                            )
                        if i % 4 == 3:
                            cluster.cluster_barrier()
                        for g in range_constexpr(UNROLL):
                            _stage(g, (i * 2 + 2) * NB * t_step + slot_delta[g], NB - 2, True, 0)
                else:
                    for i in range(n_full - 1):
                        for g in range_constexpr(UNROLL):
                            _stage(
                                g,
                                (i + 1) * NB * t_step + slot_delta[g],
                                NB - 2,
                                True,
                                0,
                                tie=HEAD_TIE and g == 0,
                            )
                            if const_expr(PB_SYNC and g == 1):
                                if i % CLUSTER_SYNC_REVS == (CLUSTER_SYNC_REVS - 2):
                                    cluster.cluster_signal_once_per_wg()
                        if i % CLUSTER_SYNC_REVS == (CLUSTER_SYNC_REVS - 2):
                            if const_expr(PB_SYNC):
                                cluster.cluster_wait()
                            else:
                                cluster.cluster_barrier()
                rocdl.s_wait_dscnt(0)
                rocdl.sched_barrier(0)

            def _full_steady():
                if const_expr(KQ31_C0_376_28):
                    assert UNROLL == NB == 3 and CLUSTER_SYNC_REVS == 8 and GA == (3, 3, 4)
                    _steady_peeled_np()
                elif const_expr(REV):
                    _steady_rev()
                elif const_expr(P384):
                    _steady_p384()
                elif const_expr(sched & SCHED_NP_FIRST_SETS_C):
                    # (a tile without steady revolutions: zeroed accumulators into the drain)
                    if n_full > zero:
                        _steady_peeled_np()
                    else:
                        for cf in c_frags:
                            cf.store(Vec.filled(8, 0.0, fx.Float32))
                elif const_expr(not (refill_next and sched & SCHED_FIRST_STEP_SETS_C)):
                    _steady()

            if const_expr(not HALF_GRID):
                _full_steady()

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
                        if const_expr(WC_FUSED and g == 1):
                            if more_tiles:
                                tdm_ops.tensor_load_2d(prep_x(0, zero))
                                rocdl.sched_barrier(0)
                        _stage(g, None, NB - 2 - g // KPAIR, g < UNROLL - 1, more=_more(g))

            if const_expr(P384 and RN):
                # (bit 735) the drain's steps 0 and 1 load the next tile's slots 0 and 1 behind their barriers, as a
                # steady step refills its slot (this wave's operand: A, B or the scales); slot 2's scales follow in the
                # seam (waves 2 and 3), its A and B at the next tile's step 0 (SCHED_SLOT3_EARLY)
                dn_rn = _desc(nd)
                prep_rn, t_step_rn, _ = _make_prepare(dn_rn, nd[8], zero)
                for g in range_constexpr(UNROLL):
                    _stage(
                        g,
                        None,
                        NB - 2 - g,
                        g < UNROLL - 1,
                        rn=(lambda g=g: prep_rn(g, fx.Int32(g) * t_step_rn)) if g < 2 else None,
                    )
            elif const_expr(P384):  # (the last three K steps, in slots 0, 1, 2: the non-persistent drain)
                for g in range_constexpr(UNROLL):
                    _stage(g, None, NB - 2 - g, g < UNROLL - 1)
            elif const_expr(refill_next):

                def _in_step():
                    if const_expr(sched & SCHED_RING_SYNC and use_cluster):
                        if const_expr(RV_SPLIT):
                            gpu.barrier()
                            cluster.cluster_signal_once_per_wg()
                        else:
                            cluster.cluster_barrier()  # the partners in step before the next tile's multicast loads

                # the drain refills too, NB - 1 loads in flight throughout: past the last K step the next tile's
                # (to_next), else a re-load of the last K step into its slot (the same bytes, landed before the
                # epilogue's loads go out)
                def _drain_step(g, zero_c=False, adj=0, short_path=False):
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
                        wa_end=WA_QUAD,
                        skip=None if const_expr(R23_176 and not short_path) else skip,
                        drain_past=WSD or KQ31_ROW3 or KQ31_WRAP5 or KQ31_FULL,
                        wc_row=WC_ROW and g == 3,
                    )

                if const_expr(KQ31_C0_376_28):
                    _in_step()
                    for g in range_constexpr(1):
                        _drain_step(g)
                elif const_expr(sched & SCHED_FIRST_STEP_SETS_C):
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
                        _drain_step(0, True, TDM_ADJ, True)
                        for g in range_constexpr(1, UNROLL):
                            if g < n_drain:
                                _drain_step(g, adj=TDM_ADJ if const_expr(g < NB - 1) else 0, short_path=True)
                else:
                    _in_step()
                    for g in range_constexpr(UNROLL):
                        if g < n_drain:
                            _drain_step(g)
            elif const_expr(not HALF_GRID):
                if const_expr(WC_FUSED):
                    prep_x, step_x, _ = _make_prepare(_desc(nd), nd[8], zero, seam=True)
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

                h_ads = {}  # (stage) -> the 4 operands' LDS bases (made once, before the K loop: the displacements
                # of a step's reads stay 16-bit DS offsets, so no address VALU between the WMMAs)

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
                    af = {i: _rmem(16, h_a[i].load()) for i in range_constexpr(2)}
                    bt = [_rmem(16, v) for v in bf]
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
                                af[i + 2] = _rmem(16, _load_frag(a_ad, i + 2))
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
                    if const_expr(
                        sched & SCHED_NP_FIRST_SETS_C
                    ):  # (the prologue left the accumulators unset)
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

            # ---- epilogue: accumulators -> rows in LDS (bf16, or fp32 for fp32 out / beta = 1 without c_early)
            # -> 16-byte buffer stores; beta = 1: + the old C (c_early: from the free slot, added in registers and
            # staged in place; else read at the store's offset), rounded once; rows / columns past M / N dropped
            accs = [] if const_expr(HALF_GRID) else [c_frags[i].load() for i in range_constexpr(n_acc)]
            if const_expr(not HALF_GRID):
                rocdl.s_wait_dscnt(0)
            if const_expr(P384):
                # every wave is past its reads of the slots: the next tile's first slot and its second slot's A / scales
                # load (their LDS is below P384_TOP) and C stages over the rest in four rounds of one 32-row block a
                # wave (its own rows, so no barrier between a block's staging and its TDM store) while the next tile's
                # expert table comes in; wave 1 loads the next tile's second B slot (round 0's LDS) once every wave's
                # round-0 store has read it. A wave's TENSORcnt across the seam, in order: wave 0 A0', A1', s0, s1, s2,
                # s3 (the next tile's waits: its start 5, its first K step 1); wave 1 B0', s0, s1, s2, B1', s3; waves
                # 2 and 3 as wave 0 (the next tile's descriptor is made here, past the K loop's registers)
                # (SCHED_SLOT3_EARLY: waves 2 and 3 S0', S1', S2', s0, s1, s2, s3 -- the same waits hold; wave 0 / 1 load
                # slot 2's A / B at the next tile's step 0, see _stage)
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

                if const_expr(RN):
                    # (bit 735) the next tile's first two slots went out in the last K steps. Waves 2 and 3: slot 2's
                    # scales (their LDS is never staged over; the last K step read them until the barrier above)
                    if more_tiles:
                        if wave >= 2:
                            tdm_ops.tensor_load_2d(prep_rn(2, fx.Int32(2) * t_step_rn))
                elif more_tiles:
                    _k01()
                rocdl.sched_barrier(0)
                # (the lane id read here: the staging offsets are not hoisted out of the tile loop across the K loop)
                ln = fx.Int32(
                    _llvm.inline_asm(T.i32, [], "v_mbcnt_lo_u32_b32 $0, -1, 0", "=v", has_side_effects=True)
                )
                raw = _gm_table_loads(ln)
                l_off = (ln & 15) * P384_ROW + (ln >> 4) * 16
                n_cols = n_ext - wave_n * WN
                n_cols = (n_cols < WN).select(n_cols, fx.Int32(WN))
                n_cols = (n_cols > zero).select(n_cols, zero) * 2
                # (the stores' tile-invariant words and the staging addresses from opaque copies: made here, not held
                # across the K loop; a round's staging is one VGPR base plus DS offsets)
                blk0, ldc_t = (
                    (None if const_expr(PL >= 2) else _opq(lds0 + P384_TOP + wave * P384_PIECE)),
                    (fx.Int32(w5_ldc) if const_expr(PB_DIMS) else _opq(i32_ldc)),
                )
                v_blk0 = None if const_expr(PL >= 2) else l_off + _opq(P384_TOP + wave * P384_PIECE)

                def _pl_piece(
                    r,
                ):  # (PL2+) the LDS offset of this wave's round-r staging piece, from an opaque copy
                    w_ = _opq(wave)
                    tab = _pl_pieces(pl_stg)[r]
                    exc = [w for w in range(1, 4) if tab[w] != tab[0] + w * P384_PIECE]
                    if const_expr(not exc):
                        return fx.Int32(tab[0]) + w_ * P384_PIECE
                    if const_expr(exc == [3]):  # (PL2's form: the same IR order as before the table)
                        return (w_ == 3).select(fx.Int32(tab[3]), fx.Int32(tab[0]) + w_ * P384_PIECE)
                    v = fx.Int32(tab[0]) + w_ * P384_PIECE
                    for w in range_constexpr(1, 4):
                        if const_expr(w in exc):
                            v = (w_ == w).select(fx.Int32(tab[w]), v)
                    return v

                def _store(r):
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
                    desc = _p384_desc(
                        [
                            1,
                            (lds0 + _pl_piece(r)) if const_expr(PL >= 2) else blk0 + 4 * r * P384_PIECE,
                            *_addr_words(g_at),
                        ],
                        g1,
                    )
                    tdm_ops.tensor_store_2d(desc, cache_policy=NP_NT)
                    # (the op reads its descriptor's SGPRs after it issues: none is rewritten before it has)
                    _llvm.inline_asm(
                        None,
                        [as_ir_value(desc.dgroup0), as_ir_value(desc.dgroup1)],
                        "s_wait_xcnt 0x0",
                        "s,s,~{memory}",
                        has_side_effects=True,
                    )
                    rocdl.sched_barrier(0)  # (one store's descriptor made at a time)

                def _b1():  # (wave 1) the next tile's second B slot, its descriptor made here from opaque copies
                    nb = list(nd)
                    for i in (
                        3,
                        4,
                        5,
                    ):  # (blk_n, n_valid, expert: not merged with the first loads' descriptor)
                        nb[i] = _opq(nb[i])
                    d1w = _owner(1, tuple(nb))
                    prep_b, t_step_b, _ = _make_prepare(d1w, nd[8], zero, seam=True)
                    tdm_ops.tensor_load_2d(prep_b(1, t_step_b))

                def _stage(r):
                    v_blk = (l_off + _pl_piece(r)) if const_expr(PL >= 2) else v_blk0 + 4 * r * P384_PIECE
                    for wm in range_constexpr(2 * r, 2 * r + 2):
                        for wn in range_constexpr(n_rep):
                            h = accs[wm * n_rep + wn].to(fx.BFloat16)
                            at = v_blk + ((wm % 2) * 16 * P384_ROW + wn * 32)
                            fx.ptr_store(h.bitcast(fx.Int8), base_ptr + at)

                def _seam_dec():  # (SCHED_SEAM_DECODE) the decode two tiles ahead, from the table loads issued above
                    return _decode_p384(_gm_table_finish(ln, raw), nxt[2])

                seam_dec = None
                if const_expr(len(nxt) > 2):
                    seam_dec = _seam_dec
                nn = None
                if const_expr(RN):
                    # (bit 735) rounds 0..2 as SCHED_SEAM_PIPE's; the decode two tiles ahead overlaps s0; round 3 goes
                    # onto this wave's round-0 piece once s0 has read it (the queue then ends s0, s1, s2: two in flight)
                    _stage(0)
                    _stage(1)
                    rocdl.s_wait_dscnt(2 * n_rep)
                    _store(0)
                    _stage(2)
                    rocdl.s_wait_dscnt(2 * n_rep)
                    _store(1)
                    rocdl.s_wait_dscnt(0)
                    _store(2)
                    nn = seam_dec()
                    rocdl.sched_barrier(0)
                    tdm_ops.tensor_wait(2)
                    _stage(3)
                    rocdl.s_wait_dscnt(0)
                    _store(3)
                elif const_expr(sched & SCHED_SEAM_PIPE):
                    # (each round's staging is 2 * n_rep DS writes: the wait leaves the next round's in flight)
                    _stage(0)
                    for r in range_constexpr(1, 4):
                        _stage(r)
                        if const_expr(r == 3 and seam_dec is not None and not S3E):
                            nn = seam_dec()
                        rocdl.s_wait_dscnt(2 * n_rep)
                        _store(r - 1)
                        if const_expr(R21F_68 and r == 3 and not B1L):
                            tdm_ops.tensor_wait(2)
                            rocdl.s_barrier_signal(_WG_BARRIER)

                        elif const_expr(r == 3 and seam_dec is not None and S3E and not R21F_68):
                            nn = seam_dec()
                    rocdl.s_wait_dscnt(0)
                else:
                    for r in range_constexpr(4):
                        _stage(r)
                        if const_expr(r == 3 and seam_dec is not None):
                            nn = seam_dec()
                        rocdl.s_wait_dscnt(0)
                        if const_expr(r < 3):
                            _store(r)
                if const_expr(RN):  # (bit 735: the seam ends with the round-3 store above, no barrier)
                    rocdl.sched_barrier(0)
                elif const_expr(B1L):
                    # (bit 730) every wave's round-3 store goes out here. The round-0 stores are waited for in the next
                    # tile's prologue, past its seed reads, where wave 1 then loads that tile's second B slot
                    _store(3)
                    if const_expr(R21F_68):
                        nn = seam_dec()
                elif const_expr(R21F_68):
                    if wave == 1:
                        rocdl.s_barrier_wait(_WG_BARRIER)
                        if more_tiles:
                            _b1()
                        rocdl.sched_barrier(0)
                        _store(3)
                    else:
                        _store(3)
                        rocdl.s_barrier_wait(_WG_BARRIER)
                    nn = seam_dec()
                elif wave == 1:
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
            if const_expr(WGO):
                # (SCHED_WG_OVL) the variable-K 256 x 384 write-back on SCHED_P384's LDS plan. Past the barrier every
                # wave is done reading the slots, so the next tile's first slot and its second slot's A / scales go out
                # at once (their LDS is below P384_TOP, which the C staging never reaches) and C leaves the LDS in four
                # rounds of one 32-row block a wave -- its own rows, so a block's staging and its store need no barrier
                # between them, only s_wait_dscnt. Round 0 covers the second slot's B and rounds 1 and 2 the third slot,
                # so those two loads wait for the rounds that free them: one tensor_wait(0) (this wave's first three
                # stores have read their LDS; TENSORcnt retires in order, so the seam's first loads have landed too) and
                # one workgroup barrier (every wave's have).
                # A wave's TENSORcnt across the seam, in order: wave 0 A0', A1', s0, s1, s2, s3, A2'; wave 1 B0', s0, s1,
                # s2, B1', s3, B2'; waves 2 and 3 as wave 0 (every scale slot is below P384_TOP). Seven ops every tile,
                # so the next tile's start waits 6 (its first slot) and its first K step's 1 leaves only the third
                # slot's load, which its second K step reads.
                # Two deliberate differences from SCHED_P384: the third slot goes out here and not inside the K loop
                # (a tile's K step count is a runtime value, so a short tile has no steady revolution to hang it on),
                # and the wait before the late loads is tensor_wait(0) for every wave instead of its own minimum.
                # Every TDM op this wave issued before the seam finishes first (the drain's last step waits for nothing,
                # and a short tile's K loop leaves the seam before it its last loads and round-3 store); the barrier
                # then makes that every wave's before any LDS here is written.
                if const_expr(WC_FUSED):
                    early_x = more_tiles & (n_drain > 1)
                    if early_x:
                        # All of the current tile's TDM has drained; only the next round's X0 may remain.
                        tdm_ops.tensor_wait(1)
                    else:
                        tdm_ops.tensor_wait(0)
                else:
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

                if (
                    more_tiles
                ):  # the first slot, and the second slot's A and scales (wave 1's B is round 0's LDS)
                    if const_expr(WC_FUSED):
                        prep_s, t_step_s = prep_x, step_x
                    else:
                        prep_s, t_step_s, _ = _seam_prep(False)
                    if const_expr(WC_FUSED):
                        if n_drain == 1:
                            tdm_ops.tensor_load_2d(prep_s(0, zero))
                    else:
                        tdm_ops.tensor_load_2d(prep_s(0, zero))
                    if wave != 1:
                        tdm_ops.tensor_load_2d(prep_s(1, t_step_s))
                rocdl.sched_barrier(0)
                # (the lane id read here: the staging offsets are not hoisted out of the tile loop across the K loop)
                ln = fx.Int32(
                    _llvm.inline_asm(T.i32, [], "v_mbcnt_lo_u32_b32 $0, -1, 0", "=v", has_side_effects=True)
                )
                l_off = (ln & 15) * P384_ROW + (ln >> 4) * 16
                n_cols = n_ext - wave_n * WN
                n_cols = (n_cols < WN).select(n_cols, fx.Int32(WN))
                n_cols = (n_cols > zero).select(n_cols, zero) * 2
                # (the stores' tile-invariant words and the staging addresses from opaque copies: made here, not held
                # across the K loop; a round's staging is one VGPR base plus DS offsets)
                blk0, ldc_t = _opq(lds0 + P384_TOP + wave * P384_PIECE), _opq(i32_ldc)
                v_blk0 = l_off + _opq(P384_TOP + wave * P384_PIECE)

                def _store(r):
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
                    tdm_ops.tensor_store_2d(desc, cache_policy=C_NT)
                    # (the op reads its descriptor's SGPRs after it issues: none is rewritten before it has)
                    _llvm.inline_asm(
                        None,
                        [as_ir_value(desc.dgroup0), as_ir_value(desc.dgroup1)],
                        "s_wait_xcnt 0x0",
                        "s,s,~{memory}",
                        has_side_effects=True,
                    )
                    rocdl.sched_barrier(0)  # (one store's descriptor made at a time)

                for r in range_constexpr(4):
                    v_blk = v_blk0 + 4 * r * P384_PIECE
                    for wm in range_constexpr(2 * r, 2 * r + 2):
                        for wn in range_constexpr(n_rep):
                            h = accs[wm * n_rep + wn].to(fx.BFloat16)
                            at = v_blk + ((wm % 2) * 16 * P384_ROW + wn * 32)
                            fx.ptr_store(h.bitcast(fx.Int8), base_ptr + at)
                    rocdl.s_wait_dscnt(0)
                    if const_expr(r < 3):
                        _store(r)
                # WSL: retire s0 only (B1); s1/s2 must retire before loading slot 2 in the prologue.
                tdm_ops.tensor_wait(2 if const_expr(WSL) else 0)
                rocdl.s_barrier_signal(_WG_BARRIER)
                rocdl.s_barrier_wait(_WG_BARRIER)
                if wave == 1:
                    if more_tiles:
                        prep_b, t_step_b, _ = _seam_prep(True)
                        tdm_ops.tensor_load_2d(prep_b(1, t_step_b))
                    rocdl.sched_barrier(0)
                _store(3)
                if const_expr(not WSL):
                    if more_tiles:
                        prep_t, t_step_t, _ = _seam_prep(True)
                        tdm_ops.tensor_load_2d(prep_t(2, fx.Int32(2) * t_step_t))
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
                    if const_expr(skip is None):
                        if more_tiles:
                            for i in range_constexpr(NB):
                                tdm_ops.tensor_load_2d(prep_n(i, fx.Int32(i) * t_step_n))
                            if const_expr(WC_LIGHT):
                                # Off the ring: wait for the new X0 before C's TDM stores.
                                tdm_ops.tensor_wait(NB - 1)
                                gpu.barrier()
                    else:
                        if more_tiles & (skip.select(zero, fx.Int32(1)) != zero):
                            for i in range_constexpr(NB):
                                tdm_ops.tensor_load_2d(prep_n(i, fx.Int32(i) * t_step_n))

                if const_expr(refill_next):  # (the next tile's loads are in flight already where to_next)
                    if to_next.select(zero, fx.Int32(1)) != zero:
                        _loads_next()
                else:
                    _loads_next()
                ldc_b = (_opq(k_ldc) if const_expr(KQ31_19_569) else k_ldc) * OB
                if const_expr(WA_TINY):
                    c_addr = rocdl.readfirstlane(T.i64, c_addr)
                    m_ext = fx.Int32(tile_m)
                if const_expr(WA_QUAD):
                    # Both stores always address from C's base: whole tiles, no mask, every offset below 2^31.
                    c_all = fx.Int64(fx.ptrtoint(arg_c))
                    wa_b = fx.Int32(c_addr - c_all)
                    c_res = create_buffer_resource_from_addr(c_all, num_records_bytes=G * w5_m * w5_ldc * OB)
                else:
                    c_res = create_buffer_resource_from_addr(c_addr, num_records_bytes=m_ext * ldc_b)
                rr, cc = lane // 16, lane % 16  # read-back: chunk cc of the block's rows rr + 2 i
                col = wnb + cc * EPC
                if const_expr(short31):
                    col = wnb + (cc ^ (wave_m * 8)) * EPC
                lane_b = (col < n_ext).select((wmb + rr) * ldc_b + col * OB, m_ext * ldc_b)
                if const_expr(WA_QUAD):
                    lane_b = wa_b + (wmb + rr) * ldc_b + col * OB
                own = wave * (N_PRIV * PRIV_BLK)
                n_sync = m_rep - N_PRIV if const_expr(sched & SCHED_ASYNC_STORES or KTS) else m_rep
                if const_expr(sched & SCHED_TDM_STORES or KTS):
                    # the previous tile's TDM store has read the blocks: TENSORcnt retires in order and at most the NB
                    # refills of this tile's drain went out after it (the last tile: _loads_next waited for all)
                    tdm_ops.tensor_wait(NB)
                elif const_expr(sched & SCHED_ASYNC_STORES):
                    rocdl.s_wait_asynccnt(0)  # the previous tile's asynchronous stores have read the blocks
                held = []
                nn = None
                for wm in range_constexpr(9 if short31 else n_sync):
                    if const_expr(WSD and wm == 3):
                        # Pick up tile i+2 while the first three blocks' read-backs retire.
                        nn = _decode_lin(_opq(ahead))
                    blk = C_BASE + (wm % 2) * PRIV_BLK
                    if const_expr(WC_ROW and wm == 0):
                        if n_drain < NB:
                            for wn in range_constexpr(n_rep):
                                h = accs[wn].to(fx.BFloat16)
                                at = blk + lane16 * PRIV_ROW + (wn * 16 + kgrp * 8) * 2
                                fx.ptr_store(h.bitcast(fx.Int8), base_ptr + own + at)
                    else:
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
                if const_expr(short31):
                    # The shared piece's 4 x 16 16-B blocks: four rows a read, four reads cover 16 rows x 64 columns.
                    mid31 = C_BASE + PRIV_BLK
                    for wn31 in range_constexpr(4):
                        h31 = accs[9 * n_rep + wn31].to(fx.BFloat16)
                        pos31 = mid31 + lane16 * PRIV_ROW + (wn31 * 16 + kgrp * 8) * 2
                        fx.ptr_store(h31.bitcast(fx.Int8), base_ptr + own + pos31)
                    rr31, cc31 = lane // 8, lane % 8
                    rd31 = _planar(mid31, own + rr31 * PRIV_ROW + cc31 * 16)
                    off31 = (144 + rr31) * ldc_b + (wnb + wave_m * 64 + cc31 * EPC) * OB
                    for i31 in range_constexpr(4):
                        val31 = lds_load_b128(rd31, i31 * 4 * PRIV_ROW)
                        buffer_store(
                            val31, c_res, off31 + i31 * 4 * ldc_b, offset_is_bytes=True, cache_modifier=C_NT
                        )
                if const_expr(KTS):
                    # (bit 731, grouped-M) the wave's last N_PRIV row blocks: staged in its private blocks (after the
                    # sync blocks' read-backs: in order within the wave), then one TDM store of N_PRIV * 16 rows of
                    # PRIV_ROW bytes into the wave's rows of the C tile, its extents clipped to the tile's rows and
                    # columns (the dim 0 extent also drops each row's pad). The constant words are made here
                    # from opaque copies: nothing of it is held across the K loop
                    for wm in range_constexpr(n_sync, m_rep):
                        for wn in range_constexpr(n_rep):
                            h = accs[wm * n_rep + wn].to(fx.BFloat16)
                            at = (
                                C_BASE
                                + (wm - n_sync) * PRIV_BLK
                                + lane16 * PRIV_ROW
                                + (wn * 16 + kgrp * 8) * 2
                            )
                            fx.ptr_store(h.bitcast(fx.Int8), base_ptr + own + at)
                    rocdl.s_wait_dscnt(0)
                    rocdl.sched_barrier(0)
                    kt_rows_t = N_PRIV * 16
                    kt_wave = _opq(wave)
                    kt_r0 = (kt_wave // 2) * WM + n_sync * 16
                    kt_c0 = (kt_wave % 2) * WN
                    kt_rows = m_ext - kt_r0
                    kt_rows = (kt_rows < kt_rows_t).select(kt_rows, fx.Int32(kt_rows_t))
                    kt_rows = (kt_rows > zero).select(kt_rows, zero)
                    kt_cols = n_ext - kt_c0
                    kt_cols = (kt_cols < WN).select(kt_cols, fx.Int32(WN))
                    kt_cols = (kt_cols > zero).select(kt_cols, zero) * OB
                    kt_dst = c_addr + (fx.Int64(kt_r0) * fx.Int64(k_ldc) + fx.Int64(kt_c0)) * OB
                    # (_tdm_group1(0, PRIV_ROW, kt_rows_t, kt_cols, kt_rows, ldc * OB, 0) without the early timeout)
                    kt_g1 = [
                        0,
                        (kt_cols & 0xFFFF) << 16,
                        ((kt_cols >> 16) & 0xFFFF) | ((kt_rows & 0xFFFF) << 16),
                        ((kt_rows >> 16) & 0xFFFF) | fx.Int32(PRIV_ROW << 16),
                        kt_rows_t,
                        k_ldc * OB,
                        0,
                        0,
                    ]
                    kt_desc = _p384_desc(
                        [1, lds0 + kt_wave * (N_PRIV * PRIV_BLK) + C_BASE, *_addr_words(kt_dst)], kt_g1
                    )
                    tdm_ops.tensor_store_2d(kt_desc, cache_policy=C_NT)
                    # (the store may read its descriptor's SGPRs after it issues: none is rewritten before it has)
                    _llvm.inline_asm(
                        None,
                        [as_ir_value(kt_desc.dgroup0), as_ir_value(kt_desc.dgroup1)],
                        "s_wait_xcnt 0x0",
                        "s,s,~{memory}",
                        has_side_effects=True,
                    )
                    rocdl.sched_barrier(0)
                if const_expr(sched & SCHED_ASYNC_STORES):
                    # the last row blocks, one block each (after the sync ones' reads: in order within the wave),
                    # written straight from the LDS (whole tiles: no row / column mask) by asynchronous stores,
                    # a wave-uniform base plus the lane's 32-bit offset; ASYNCcnt retires out of order, so the
                    # next epilogue drains them all before it stages again
                    if const_expr(WA_QUAD):
                        c_uni = c_all
                    else:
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

                    def _pack31(wm):
                        # The original 32-bit row offsets and 64-bit c_uni; no async instruction gets a nonzero shift.
                        addrs = []
                        for i in range_constexpr(8):
                            x = _head_tie(lane_b + (wm * 16 + 2 * i) * ldc_b)
                            y = _head_tie(l_lane + (C_BASE + (wm - n_sync) * PRIV_BLK + i * 2 * PRIV_ROW))
                            addrs.append((x, y))
                        rocdl.sched_barrier(0)
                        return addrs

                    def _write31(wm, addrs):
                        for i in range_constexpr(8):
                            if const_expr(i < 8):
                                x, y = addrs[i]
                            else:
                                x = lane_b + (wm * 16 + 2 * i) * ldc_b
                                y = l_lane + (C_BASE + (wm - n_sync) * PRIV_BLK + i * 2 * PRIV_ROW)
                            gp = _llvm.inttoptr(ptr1, _arith.addi(_raw(c_uni), _arith.extui(T.i64, _raw(x))))
                            lp = _llvm.inttoptr(ptr3, _raw(y))
                            nt = {"aux": ir.IntegerAttr.get(T.i32, C_NT)} if const_expr(C_NT) else {}
                            _rocdl.global_store_async_from_lds_b128(gp, lp, 0, **nt)
                        rocdl.sched_barrier(0)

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
                        if const_expr(R22B_132):
                            # The private staging goes ahead of the next round's 32 b128 and scale reads.
                            rocdl.sched_barrier(0)
                            rv_dst = (
                                c_uni + (fx.Int64(wmb + n_sync * 16) * fx.Int64(k_ldc) + fx.Int64(wnb)) * OB
                            )
                            for x in held:
                                _llvm.call_intrinsic(None, "llvm.fake.use", [_raw(x)], [], [])
                            return rot_n, nn, rv_dst
                        rocdl.s_wait_dscnt(0)
                        rows_t = N_PRIV * 16
                        if const_expr(WA_TINY):
                            # Constant descriptor words need not live across the K loop; the write-back rebuilds them.
                            wa_wave = _opq(wave)
                            wa_row = (wa_wave // 2) * WM + n_sync * 16
                            wa_col = (wa_wave % 2) * WN
                            wa_dst = c_uni + (fx.Int64(wa_row) * fx.Int64(k_ldc) + fx.Int64(wa_col)) * OB
                            wa_lds = lds0 + wa_wave * (N_PRIV * PRIV_BLK) + C_BASE
                            desc = _p384_desc(
                                [1, wa_lds, *_addr_words(wa_dst)],
                                [0, WN * OB << 16, rows_t << 16, PRIV_ROW << 16, rows_t, w5_ldc * OB, 0, 0],
                            )
                        else:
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
                    elif const_expr(KQ31_PACK407):
                        assert n_sync == 1 and m_rep == n_rep == 8 and N_PRIV == 7
                        _stage_blk(n_sync)
                        for wm in range_constexpr(n_sync + 1, m_rep):
                            ptr31 = _pack31(wm - 1)
                            _stage_blk(wm)
                            rocdl.s_wait_dscnt(n_rep)
                            _write31(wm - 1, ptr31)
                        last31 = _pack31(m_rep - 1)
                        rocdl.s_wait_dscnt(0)
                        _write31(m_rep - 1, last31)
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
                if const_expr(WSD):
                    return rot_n, nn
                return rot_n
            if const_expr(not HALF_GRID):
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

            def _stage_half(acc_v):
                # (SCHED_HALF_GRID, a tile of <= tile_m / 2 rows: bf16, not c_early) the 1 x 4 wave row's fragments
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
                    sel = pre_sel if const_expr(wm * 16 < c_pre) else zero
                    for wn in range_constexpr(n_rep):
                        h = acc_v[wm * n_rep + wn]
                        row, col = wmb + wm * 16 + lane16, wnb + wn * 16 + kgrp * 8
                        if const_expr(c_early):
                            at = lds0 + stg_off + sel + (wmb + lane16) * C_ROW_B + (wnb + kgrp * 8) * 2
                            old = Vec(lds_load_b128(at, wm * 16 * C_ROW_B + wn * 32))
                            h = h + old.bitcast(fx.BFloat16).to(fx.Float32)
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
                            fx.ptr_store(
                                h.bitcast(fx.Int8), base_ptr + stg_off + sel + row * C_ROW_B + col * STG
                            )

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
                    for group in _seed_thunks(0, full=True):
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
                    if const_expr(R21F_64):
                        ext0 = fx.Int32(256)
                    ext1 = m_ext - wave * rw
                    ext1 = (ext1 < rw).select(ext1, fx.Int32(rw))
                    ext1 = (ext1 > zero).select(ext1, zero)
                    g_at = (
                        c_addr
                        + (
                            fx.Int64(wave * rw) * fx.Int64(k_ldc if const_expr(R21F_64) else i32_ldc)
                            + fx.Int64(cb * 128)
                        )
                        * 2
                    )
                    lds_at = lds0 + cb * (tile_m * TDM_ROW_B) + wave * (rw * TDM_ROW_B)
                    g0 = Vec.from_elements([fx.Int32(1), lds_at, *_addr_words(g_at)], fx.Int32)
                    g1 = Vec.from_elements(
                        _tdm_group1(
                            0, TDM_ROW_B, rw, ext0, ext1, (k_ldc if const_expr(R21F_64) else i32_ldc) * 2, 0
                        ),
                        fx.Int32,
                    )
                    desc = tdm_ops.TDMDescriptor2D(as_ir_value(g0), as_ir_value(g1))
                    tdm_ops.tensor_store_2d(desc, cache_policy=NP_NT)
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
            NPRE = c_pre // RPI  # store iterations of the early rows (read from their own LDS)
            N_IT = tile_m // RPI
            AB = acc_batch if const_expr(beta1 and STG == 4) else 1
            olds = {}
            if const_expr(sched & SCHED_EPI_HOLD):
                # (bf16, no old C) a block's read-backs, then its stores; the block's registers stay allocated until
                # the next block's stores are out, so a read-back takes the registers of the block before that one
                # and does not wait (s_wait_xcnt) for a store still to read them
                lane_c = (
                    [
                        ((cb * CH + c16) * EPC < n_ext).select(
                            r0 * ldc_b + (cb * CH + c16) * 16, m_ext * ldc_b
                        )
                        for cb in range_constexpr(CB)
                    ]
                    if const_expr(CB > 1)
                    else [lane_b]
                )
                rds = [
                    _planar(g * GRP * RPI * C_ROW_B, stg_off + r0 * C_ROW_B + c16 * 16)
                    for g in range_constexpr((N_IT + GRP - 1) // GRP)
                ]
                items = [(i, cb) for i in range_constexpr(N_IT) for cb in range_constexpr(CB)]
                prev = []
                for b0 in range_constexpr(0, len(items), EPI_BLK):
                    blk = items[b0 : b0 + EPI_BLK]
                    vs = [
                        lds_load_b128(rds[i // GRP], (i % GRP) * RPI * C_ROW_B + cb * CH * 16)
                        for i, cb in blk
                    ]
                    rocdl.sched_barrier(0)
                    offs = [lane_c[cb] + step_b * i for i, cb in blk]
                    for v, off in zip(vs, offs):
                        buffer_store(v, c_res, off, offset_is_bytes=True, cache_modifier=NP_NT)
                    for x in prev:
                        _llvm.call_intrinsic(None, "llvm.fake.use", [_raw(x)], [], [])
                    prev = vs + offs
            elif const_expr(CB > 1):  # (tile_n 384: bf16, no old C) a row's column blocks one after the other
                lane_c = [
                    ((cb * CH + c16) * EPC < n_ext).select(r0 * ldc_b + (cb * CH + c16) * 16, m_ext * ldc_b)
                    for cb in range_constexpr(CB)
                ]
                for i in range_constexpr(N_IT):
                    if const_expr(i % GRP == 0):
                        rd = _planar(i * RPI * C_ROW_B, stg_off + r0 * C_ROW_B + c16 * 16)
                    for cb in range_constexpr(CB):
                        v = lds_load_b128(rd, (i % GRP) * RPI * C_ROW_B + cb * CH * 16)
                        buffer_store(
                            v, c_res, lane_c[cb] + step_b * i, offset_is_bytes=True, cache_modifier=NP_NT
                        )
            for i in range_constexpr(N_IT if CB == 1 and not sched & SCHED_EPI_HOLD else 0):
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
                buffer_store(v, c_res, off, offset_is_bytes=True, cache_modifier=NP_NT)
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
            if const_expr(W5C):  # (the launch grid's: the tile loop's stride and divisors are constants)
                n_cl = W5_NCL
            lxp, lyp = fx.Int32(bid_x) % cluster_m, fx.Int32(bid_y)

            def _xw_setup(n_t, cap=0):
                # (XW) this cluster's change of tile count k (0 without XW's conditions) and, for a taker (k > 0), the
                # index shift of its extra iterations: iteration share + e runs the partner cluster's tile of
                # iteration share - k + e, which that cluster leaves out. Only where every cluster has the same
                # share of tiles and the clusters fill the eight dispatch slots evenly.
                n_t, n_c = fx.Int32(n_t), fx.Int32(n_cl)
                slot = c_id & 7
                wabs, sgn, dp = zero, zero, zero
                for s in range_constexpr(8):
                    if const_expr(XW_W[s] != 0):
                        wabs = (slot == s).select(fx.Int32(abs(XW_W[s])), wabs)
                        sgn = (slot == s).select(fx.Int32(1 if XW_W[s] > 0 else -1), sgn)
                        dp = (slot == s).select(fx.Int32(XW_P[s] - s), dp)
                share = n_t // n_c
                k = (share * wabs + 512) >> 10
                ok = (share * n_c == n_t) & ((n_c & 7) == zero) & (share >= 16)
                if const_expr(cap):
                    ok = ok & (share + k <= cap)
                k = ok.select(k * sgn, zero)
                return k, (k > zero).select(dp - k * n_c, zero)

            # cluster tiles along M and N (the entry's cluster divides the tile counts)
            mtg = (k_m + (tile_m - 1)) // tile_m // cluster_m
            ntg = (k_n + (tile_n - 1)) // tile_n // cluster_n
            if const_expr(mode == VARIABLE_K):  # m tile fastest, then n tile, then expert
                n_tiles = mtg * ntg * G
                if const_expr(XW):
                    xw_k, xw_shift = _xw_setup(n_tiles)
                if const_expr(XA):  # (every cluster the same share, the clusters evenly on the eight slots)
                    xa_ok = (fx.Int32(n_tiles) % fx.Int32(n_cl) == zero) & ((fx.Int32(n_cl) & 7) == zero)

                def _decode_lin(tau):
                    if const_expr(WA_TINY):
                        xg, yg, wa_expert = zero, zero, zero
                        if wa_short:
                            # Full depth: sweep columns along M, keeping A at a turn and B otherwise; 6 columns a strip.
                            it = tau >> 4
                            run = (it // 36) * 16 + (tau & 15)
                            if const_expr(R21W_PHASE):
                                # Each cluster shifts two tiles along the closed loop; the expert still comes from it.
                                it = it + (tau & 15) * 2
                            local_y = (it % 36) // 6
                            xg = ((local_y & 1) == 0).select(it % 6, 5 - it % 6)
                            yg = (run % 1) * 6 + local_y
                            wa_expert = run // 1
                        else:
                            # An expert's 36 cluster tiles split by q % 16 into four runs of three and twelve of two.
                            # If q and q + 16 of adjacent iterations are in one expert, B / SB stay and A / SA change.
                            q = tau % 36
                            r = q & 15
                            v = (r < 4).select(zero, r - 4)
                            xg = (r < 4).select((r & 1) * 3, v % 3 * 2) + (q >> 4)
                            yg = (r < 4).select(r >> 1, v // 3 + 2)
                            xg, yg = _opq(xg), _opq(yg)
                            wa_expert = tau // 36
                        return _decode_vk(xg * cluster_m + lxp, yg * cluster_n + lyp, wa_expert)
                    if const_expr(WA_QUAD):
                        it = tau >> 4
                        if const_expr(XQ):  # (an expert's three runs on one XCD slot)
                            xq_l = ((tau >> 3) & 1) + (it // 6) * 2
                            xq_run = ((xq_l // 3) * 8 + (tau & 7)) * 3 + xq_l % 3
                        else:
                            xq_run = (it // 6) * 16 + (tau & 15)
                        tau = wa_four.select(xq_run * 6 + it % 6, tau)
                    if const_expr(XW):  # (a taker's extra iterations: its partner's last tiles)
                        tau = tau + (tau >= n_tiles).select(xw_shift, zero)
                    if const_expr(XA):  # (XCD-affine order: slot s runs the experts e % 8 == s)
                        xa_c = tau % n_cl
                        xa_l = (xa_c >> 3) + tau // n_cl * (fx.Int32(n_cl) >> 3)
                        xa_e = xa_l // (mtg * ntg)
                        tau = xa_ok.select(
                            ((xa_e << 3) + (xa_c & 7)) * (mtg * ntg) + (xa_l - xa_e * (mtg * ntg)), tau
                        )
                    if const_expr(XA_NF):  # (n tile fastest within the expert)
                        return _decode_vk(
                            ((tau // ntg) % mtg) * cluster_m + lxp,
                            (tau % ntg) * cluster_n + lyp,
                            tau // (mtg * ntg),
                        )
                    xg, yg = tau % mtg, (tau // mtg) % ntg
                    return _decode_vk(xg * cluster_m + lxp, yg * cluster_n + lyp, tau // (mtg * ntg))

                if const_expr(sched & SCHED_OPERAND_REUSE):
                    # where every expert has the same K steps and the clusters' shares of tiles are equal, cluster c
                    # takes runs c, c + NC, ... of R consecutive tiles (R: the largest <= REUSE_RUN dividing the
                    # share), each expert's in a snake (odd n columns run m backwards): a run's next tile shares B
                    # (along m) or A (the turn); else R = 1, the order above
                    def _klen_steps(klen):
                        s = (klen + (SUPER_K - 1)) // SUPER_K
                        return (s > zero).select(s, fx.Int32(1))

                    if const_expr(vk_tab is not None):
                        s_e = _klen_steps(vk_tab[1] - vk_tab[0])
                        s_0 = fx.Int32(rocdl.readfirstlane(T.i32, s_e))
                        odd = fx.Int32(rocdl.ballot(T.i32, (lane < G) & (s_e != s_0)))
                    else:
                        rs_k = _table(arg_g0)
                        odd, s_0 = zero, zero
                        for ch in range_constexpr((G + 31) // 32):
                            g = lane + ch * 32
                            o0 = fx.Int32(buffer_load(rs_k, g * 2, vec_width=1, dtype=T.i32))
                            o1 = fx.Int32(buffer_load(rs_k, g * 2 + 2, vec_width=1, dtype=T.i32))
                            s_e = _klen_steps(o1 - o0)
                            if const_expr(ch == 0):
                                s_0 = fx.Int32(rocdl.readfirstlane(T.i32, s_e))
                            odd = odd | fx.Int32(rocdl.ballot(T.i32, (g < G) & (s_e != s_0)))
                    share = n_tiles // n_cl
                    even = (odd == zero) & (share * n_cl == n_tiles)
                    R = fx.Int32(1)
                    for r in range_constexpr(2, REUSE_RUN + 1):
                        R = (even & (share % r == zero)).select(fx.Int32(r), R)
                    n_runs = n_tiles // R

                    def _tau(it):
                        return (c_id + it // R * n_cl) * R + it % R

                    def _decode_lin(tau):
                        e = tau // (mtg * ntg)
                        q = tau - e * (mtg * ntg)
                        yg = q // mtg
                        xr = q - yg * mtg
                        xg = ((R > fx.Int32(1)) & ((yg & 1) == 1)).select(mtg - 1 - xr, xr)
                        return _decode_vk(xg * cluster_m + lxp, yg * cluster_n + lyp, e)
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
                def _expand25(tab):
                    if const_expr(KQ31_19_569):
                        bad31 = zero
                        for ch31 in range_constexpr(7):
                            v31 = tab[0][ch31]
                            # Whole groups of 4 so j and lxp share parity; 304 adds no blocks and keeps the task order.
                            skip31 = ((v31[1] & 3) != 0) | (v31[2] > v31[1] * 304) | ((v31[3] & 31) != 0)
                            bad31 = bad31 | fx.Int32(rocdl.ballot(T.i32, skip31))
                        ok31 = fx.Int32(rocdl.readfirstlane(T.i32, bad31)) == zero
                        pitch31 = ok31.select(fx.Int32(304), fx.Int32(320))

                    def _put25(row, j, share, vals, expert):
                        if const_expr(KQ31_19_569):
                            off = j * pitch31
                            left = vals[2] - off
                            valid = (left < pitch31).select(left, pitch31)
                        else:
                            off = j * tile_m
                            left = vals[2] - off
                            valid = (left < tile_m).select(left, fx.Int32(tile_m))
                        payload = Vec.from_elements(
                            [vals[3] + off, vals[4] + off, valid, expert | (share << 8)], fx.Int32
                        )
                        dst = TAB_BASE + wave * TAB_WAVE + row * 16
                        fx.ptr_store(payload.bitcast(fx.Int8), base_ptr + dst)

                    for ch in range_constexpr(7):
                        vals = tab[0][ch]
                        expert = lane + ch * WAVE
                        first, count = vals[:2]
                        if const_expr(sched & SCHED_EXPERT_GROUPS):
                            # First place the whole-cluster positions of the current lxp, one per whole cluster per WG.
                            for j in range(count >> 2):
                                _put25(vals[5] + j, j * 4 + lxp, fx.Int32(15), vals, expert)
                            # An expert has at most 3 left over, at most one congruent with this workgroup.
                            r0 = first - vals[5] * 4
                            rem = count & 3
                            delta = (lxp - r0) & 3
                            if delta < rem:
                                q0 = r0 + delta - lxp
                                lo, hi = r0 - q0, r0 + rem - q0
                                lo = (lo > zero).select(lo, zero)
                                hi = (hi < 4).select(hi, fx.Int32(4))
                                size = hi - lo
                                bits = ((fx.Int32(1) << size) - 1) << lo
                                bits = (size > 1).select(bits, zero)
                                _put25(tab[2] + (q0 >> 2), count - rem + delta, bits, vals, expert)
                        else:
                            delta = (lxp - first) & 1
                            for j in range((count + 1 - delta) >> 1):
                                local = j * 2 + delta
                                together = (local >= lxp) & (local - lxp + 2 <= count)
                                share = together.select(fx.Int32(1), zero)
                                _put25(((first + delta) >> 1) + j, local, share, vals, expert)
                    # All lanes have met again; drain the scattered writes before the first cross-lane read in a wave.
                    rocdl.s_wait_dscnt(0)
                    if const_expr(KQ31_19_569):
                        return (None, tab[1], ok31)
                    return (None, tab[1])

                gm_tab = _expand25(_gm_table()) if const_expr(KQ25_MAP) else _tab_park(_gm_table())
                n_mg = (gm_tab[1] + (cluster_m - 1)) // cluster_m
                n_tiles = n_mg * ntg
                if const_expr(XW):
                    xw_k, xw_shift = _xw_setup(n_tiles, (4 if cluster_m == 4 else 2) * WAVE)
                RX = max(1, 32 // cluster_m)
                full = n_mg // RX * RX
                rem = n_mg - full
                rem = (rem > zero).select(rem, fx.Int32(1))

                # The wave's task list for all persistent rounds: lanes compute it at entry, then load by it.
                if const_expr(KQ25_MAP):
                    for batch25 in range_constexpr(4 if cluster_m == 4 else 2):
                        iter25 = lane + batch25 * WAVE
                        index25 = c_id + iter25 * n_cl
                        if const_expr(XW):  # (a taker's extra iterations: its partner's last tiles)
                            index25 = index25 + (index25 >= n_tiles).select(xw_shift, zero)
                        tau25 = (index25 < n_tiles).select(index25, zero)
                        if const_expr(sched & SCHED_N_FIRST):
                            gx25, gy25 = tau25 // ntg, tau25 % ntg
                        else:
                            main25 = tau25 < full * ntg
                            last25 = tau25 - full * ntg
                            gx25 = main25.select(tau25 // (RX * ntg) * RX + tau25 % RX, full + last25 % rem)
                            gy25 = main25.select((tau25 // RX) % ntg, last25 // rem)
                        alive25 = gx25 * cluster_m + lxp < gm_tab[1]
                        at25 = _planar(TAB_BASE, wave * TAB_WAVE + alive25.select(gx25, zero) * 16)
                        part25 = Vec(lds_load_b128(at25, 0))
                        data25 = [alive25.select(fx.Int32(part25[k]), zero) for k in range_constexpr(4)]
                        col25 = gy25 * cluster_n + lyp
                        packed25 = Vec.from_elements([*data25[:3], data25[3] | (col25 << 12)], fx.Int32)
                        where25 = TAB_BASE + wave * TAB_WAVE + (320 + iter25) * 16
                        fx.ptr_store(packed25.bitcast(fx.Int8), base_ptr + where25)
                    rocdl.s_wait_dscnt(0)

                def _task25(it):
                    at = _planar(TAB_BASE + 320 * 16, wave * TAB_WAVE + fx.Int32(it) * 16)
                    rec = Vec(lds_load_b128(at, 0))
                    v = [fx.Int32(rocdl.readfirstlane(T.i32, rec[i])) for i in range_constexpr(4)]
                    blk = (v[3] >> 12) * tile_n
                    mask = (v[3] >> 8) & 15
                    same = mask if const_expr(sched & SCHED_B_SPANS) else (mask != zero)
                    valid = (v[2] > zero).select(i32_n - blk, zero)
                    return (
                        v[0],
                        v[1],
                        v[2],
                        blk,
                        valid,
                        v[3] & 255,
                        zero,
                        i32_k,
                        (i32_k + (SUPER_K - 1)) // SUPER_K,
                        same,
                    )

                def _decode_lin(tau, tab=None):  # (tab: SCHED_P384's table of this tile, else the parked one)
                    if const_expr(KQ25_MAP):
                        return _task25(tau)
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

            runs = mode == VARIABLE_K and sched & SCHED_OPERAND_REUSE
            if const_expr(P384):

                def _decode_p384(tab, tau):
                    # (_decode_lin's order, B_SPANS or not, from this tile's table and opaque copies of the shape:
                    # none of it held across the K loop) the decode without its constants k0 = 0, klen, supers
                    n_mg_t = (tab[1] + (cluster_m - 1)) // cluster_m
                    if const_expr(PB_DIMS):
                        ntg_t = (w5_n + tile_n - 1) // tile_n // cluster_n
                    else:
                        ntg_t = (_opq(i32_n) + (tile_n - 1)) // tile_n // cluster_n
                    full_t = n_mg_t // RX * RX
                    rem_t = n_mg_t - full_t
                    rem_t = (rem_t > zero).select(rem_t, fx.Int32(1))
                    head = tau < full_t * ntg_t
                    tail = tau - full_t * ntg_t
                    xg = head.select(tau // (RX * ntg_t) * RX + tau % RX, full_t + tail % rem_t)
                    yg = head.select((tau // RX) % ntg_t, tail // rem_t)
                    if const_expr(XG):  # (an expert's two cluster tiles along M on one XCD slot)
                        xg_i = tau >> 4
                        xg_ok = (fx.Int32(n_cl) == 16) & ((n_mg_t & 15) == zero)
                        xg = xg_ok.select((((xg_i // ntg_t) << 3) + (tau & 7)) * 2 + ((tau >> 3) & 1), xg)
                        yg = xg_ok.select(xg_i % ntg_t, yg)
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
                if const_expr(sched & SCHED_XDL_LOCK):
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
                if const_expr(RN):  # (bit 735: one order for every wave -- X0, X1, (S2), four stand-ins)
                    tdm_ops.tensor_load_2d(prep0(0, zero))
                    tdm_ops.tensor_load_2d(prep0(1, t_step0))
                    if wave >= 2:
                        tdm_ops.tensor_load_2d(prep0(2, fx.Int32(2) * t_step0))
                    for _ in range_constexpr(4):
                        tdm_ops.tensor_load_2d(_dummy_desc())
                elif wave == 1:
                    tdm_ops.tensor_load_2d(prep0(0, zero))
                    for _ in range_constexpr(4 if B1L else 3):
                        tdm_ops.tensor_load_2d(_dummy_desc())
                    if const_expr(
                        not B1L
                    ):  # (bit 730: the first tile's prologue loads its second B slot itself)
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
                if const_expr(runs):
                    n_iter = (n_runs - c_id + (n_cl - 1)) // n_cl * R
                    _end_unless_lt(c_id, n_runs)
                else:
                    n_iter = (n_tiles - c_id + (n_cl - 1)) // n_cl
                    if const_expr(XW):
                        n_iter = n_iter + xw_k
                    _end_unless_lt(
                        c_id, fx.Int32(n_tiles) if const_expr(W5C) else n_tiles
                    )  # a cluster with no tile (uniform over it)
                # (past the tables' loads: ahead of them, their scalar loads become vector loads)
                if const_expr(sched & SCHED_XDL_LOCK):
                    rocdl.disable_xdl_arb_stall()
                if const_expr(use_cluster):
                    cluster.cluster_barrier()  # every partner resident before the first multicast
                if const_expr(
                    WGO
                ):  # (static slots: the B-split step's read addresses are the same every tile)
                    p384_ad.append(_split_addrs())
                if const_expr(runs):
                    d0 = _decode_lin(c_id * R)
                else:
                    d0 = _decode_lin(zero if const_expr(KQ25_MAP) else c_id)
                prep0, t_step0, _ = _make_prepare(_desc(d0), d0[8], zero)
                if const_expr(WGO):
                    # (SCHED_WG_OVL) the first tile's three slots in a later tile's TENSORcnt order, the write-back
                    # before it standing in as 16-byte loads, so every tile's waits mean the same thing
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
                    if const_expr(not WSL):
                        tdm_ops.tensor_load_2d(prep0(2, fx.Int32(2) * t_step0))
                else:
                    for i in range_constexpr(NB):
                        tdm_ops.tensor_load_2d(prep0(i, fx.Int32(i) * t_step0))
                if const_expr(sched & SCHED_TDM_COUNT or KTS):
                    # the first tile's stand-in for a previous epilogue's store: 16 bytes of a into this wave's (still
                    # unused) C blocks, so every tile has one TDM op between its ring loads and its first refill
                    a_words = _addr_words(fx.Int64(fx.ptrtoint(arg_a)))
                    gd0 = Vec.from_elements(
                        [fx.Int32(1), lds0 + C_BASE + wave * (N_PRIV * PRIV_BLK), *a_words], fx.Int32
                    )
                    gd1 = _tdm_group1(0, 16, 1, fx.Int32(16), fx.Int32(1), fx.Int32(16), 0)
                    gd1[0] = gd1[0] & fx.Int32(~(1 << 21))
                    tdm_ops.tensor_load_2d(
                        tdm_ops.TDMDescriptor2D(
                            as_ir_value(gd0), as_ir_value(Vec.from_elements(gd1, fx.Int32))
                        )
                    )
                if const_expr(c_pre):
                    if wave == 3:
                        _c_pre_load(d0)
                if const_expr(WC_LIGHT):
                    # One 16-B stand-in after the first preload; the original wait stays.
                    tdm_ops.tensor_wait(NB - 1 + TDM_ADJ)
                    gpu.barrier()
                rot = zero
                if const_expr(R22B_132):
                    cur = d0
                    nd = _decode_lin((n_iter > 1).select(c_id + n_cl, c_id))
                    rv_dst = fx.Int64(0)
                    for it in range(n_iter):
                        more_tiles = it + 1 < n_iter
                        _wr_seed(rot & (NB - 1))
                        rocdl.sched_barrier(0)
                        if it != zero:
                            # First reads: 32 b128 + scales; with the last 32 in flight, the prior staging can commit.
                            _rv_put(rv_dst, 32)
                        ahead = (it + 2 < n_iter).select(c_id + (it + 2) * n_cl, c_id)
                        rot, nn, rv_dst = _tile(cur, rot, (nd, more_tiles), ahead)
                        cur, nd = nd, nn
                    # The last round has no following first reads; a live WG always has at least one round.
                    _rv_put(rv_dst, 0)
                elif const_expr(WSD):
                    cur = d0
                    nd = _decode_lin((n_iter > 1).select(c_id + n_cl, c_id))
                    for it in range(n_iter):
                        more_tiles = it + 1 < n_iter
                        if const_expr(WR_SEED):
                            # Past the ring: the next round's first reads, then its descriptor decode and branches.
                            if const_expr(not WC_LIGHT):
                                tdm_ops.tensor_wait(NB - 1 + TDM_ADJ)
                                if const_expr(sched & SCHED_RING_NO_BARRIER):
                                    if (rot >> 8) == zero:
                                        gpu.barrier()
                                else:
                                    gpu.barrier()
                            # X0 was awaited before the ring tail's W28 notify, and W36's cross-wave sync is done.
                            _wr_seed(rot & (NB - 1))
                            rocdl.sched_barrier(0)
                        ahead = (it + 2 < n_iter).select(c_id + (it + 2) * n_cl, c_id)
                        rot, nn = _tile(cur, rot, (nd, more_tiles), ahead)
                        cur, nd = nd, nn
                elif const_expr(
                    sched & SCHED_CARRY_DECODE
                ):  # (the next tile's decode carried into its iteration)
                    cur = d0
                    for it in range(n_iter):
                        if const_expr(runs):  # (past the last tile: any valid one, its decode unused)
                            more_tiles = it + 1 < n_iter
                            nd = _decode_lin(more_tiles.select(_tau(it + 1), c_id * R))
                        else:
                            tau = c_id + it * n_cl
                            more_tiles = it + 1 < n_iter
                            nd = _decode_lin(more_tiles.select(tau + n_cl, tau))
                        rot = _tile(cur, rot, (nd, more_tiles))
                        cur = nd
                elif const_expr(KQ31_19_569):
                    if gm_tab[2]:
                        for it in range(n_iter):
                            more31 = it + 1 < n_iter
                            tau31 = fx.Int32(it)
                            next31 = more31.select(tau31 + 1, tau31)
                            rot = _tile(_decode_lin(tau31), rot, (_decode_lin(next31), more31), short31=True)
                    else:
                        for it in range(n_iter):
                            more31 = it + 1 < n_iter
                            tau31 = fx.Int32(it)
                            next31 = more31.select(tau31 + 1, tau31)
                            rot = _tile(_decode_lin(tau31), rot, (_decode_lin(next31), more31), short31=False)
                else:
                    for it in range(n_iter):
                        if const_expr(runs):
                            tau = _tau(it)
                            more_tiles = it + 1 < n_iter
                            nxt_tau = more_tiles.select(_tau(it + 1), tau)
                        else:
                            tau = c_id + it * n_cl
                            more_tiles = it + 1 < n_iter
                            nxt_tau = more_tiles.select(tau + n_cl, tau)
                        if const_expr(WR_SEED):
                            # Past the ring: the next round's first reads, then its descriptor decode and branches.
                            if const_expr(not WC_LIGHT):
                                tdm_ops.tensor_wait(NB - 1 + TDM_ADJ)
                                if const_expr(sched & SCHED_RING_NO_BARRIER):
                                    if (rot >> 8) == zero:
                                        gpu.barrier()
                                else:
                                    gpu.barrier()
                            # X0 was awaited before the ring tail's W28 notify, and W36's cross-wave sync is done.
                            _wr_seed(rot & (NB - 1))
                            rocdl.sched_barrier(0)
                        if const_expr(KQ25_MAP):
                            tau = fx.Int32(it)
                            nxt_tau = more_tiles.select(tau + 1, tau)
                        rot = _tile(_decode_lin(tau), rot, (_decode_lin(nxt_tau), more_tiles))
                if const_expr(epi_priv and (sched & SCHED_TDM_STORES or WGO or KTS)):
                    tdm_ops.tensor_wait(0)  # (the TDM stores read this workgroup's LDS)
                elif const_expr(epi_priv and sched & SCHED_ASYNC_STORES):
                    rocdl.s_wait_asynccnt(0)  # (the stores read this workgroup's LDS)
        else:
            if const_expr(sched & SCHED_XDL_LOCK):
                rocdl.disable_xdl_arb_stall()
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


def constexprs(mode, cfg, M, N, G, k_tail, out_f32, beta1, ldc=0) -> tuple:
    """The constexpr tail of ``_launch_gemm_mxfp8`` (the compiled-kernel key) of a call. A dense cluster shrinks to
    what the tile counts divide (a workgroup wholly past M or N must not sit in a multicast group); a grouped-M one
    keeps cluster_m (the kernel multicasts B where the m tiles share an expert; past the last m tile, persistent or
    not, its workgroups run the K steps and store nothing). beta = 1 into bf16 fetches the old C early
    (``c_early``) with kpair 2 and whole N tiles: the last K step leaves one A + B slot free, and it holds a C tile.
    A persistent config runs persistent for a bf16 out (beta = 1: with c_early); ``epi_priv`` (grouped-M /
    variable-K into bf16 without beta = 1) also allows 2 to 4 slots of kpair 1, else run non-persistent."""
    ok = ((2, 2), (2, 1), (3, 1), (4, 1)) if cfg.epi_priv else ((2, 2),)
    # (SCHED_P384: persistent 256 x 384 in 3 slots of kpair 1, grouped-M into bf16 without beta = 1, <= 32 experts,
    # clusters along M; the entry point also checks K)
    p384 = bool(
        cfg.persist
        and cfg.sched & SCHED_P384
        and (cfg.tile_m, cfg.tile_n, cfg.num_buffers, cfg.kpair) == (256, 384, 3, 1)
        and not cfg.epi_priv
        and mode == GROUPED_M
        and not out_f32
        and not beta1
        and not k_tail
        and G <= 32
        and cfg.cluster_m > 1
    )
    if cfg.persist and (cfg.num_buffers, cfg.kpair) not in ok and not p384:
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
    # (SCHED_WG_OVL: the persistent variable-K 256 x 384 wgrad on static slots, write-back by TDM stores)
    wgo = bool(
        cfg.sched & SCHED_WG_OVL
        and cfg.persist
        and cfg.epi_priv
        and not cfg.refill_next
        and (cfg.tile_m, cfg.tile_n, cfg.num_buffers, cfg.kpair) == (256, 384, 3, 1)
        and cfg.sched & SCHED_STATIC_SLOTS
        and mode == VARIABLE_K
        and not out_f32
        and not beta1
    )
    ep = bool(
        cfg.epi_priv
        and mode in (VARIABLE_K, GROUPED_M)
        and persist
        and not beta1
        and cfg.kpair == 1
        and (cfg.tile_n == 256 or wgo)
    )
    if (
        persist and (cfg.kpair == 1 or cfg.num_buffers != 2) and not ep and not p384
    ):  # (else the staging is a slot)
        persist = False
    n_cus = get_num_cus() if persist else 0  # one workgroup per CU
    rn = bool(ep and cfg.refill_next)
    sched = int(cfg.sched) & ~SCHED_XNACK_OFF_CODEGEN  # (host side only: _gemm reads it)
    if mode not in (VARIABLE_K, GROUPED_M):
        sched &= ~(SCHED_WC_LOOK | SCHED_WC_FUSED)
    if sched & SCHED_ASYNC_STORES and not (
        ep and mode == VARIABLE_K and M % cfg.tile_m == 0 and N % cfg.tile_n == 0
    ):
        sched &= ~(SCHED_ASYNC_STORES | SCHED_TDM_STORES | SCHED_TDM_COUNT)  # (no row / column mask)
    grid_spans = not persist and sched & SCHED_GRID_SPANS and sched & SCHED_B_SPANS
    if not ((persist or grid_spans) and mode == GROUPED_M and cm > 1 and cm & (cm - 1) == 0):
        sched &= ~(SCHED_B_SPANS | SCHED_EXPERT_GROUPS)  # (grouped-M clusters along M only)
    if persist or not sched & SCHED_B_SPANS:
        sched &= ~SCHED_GRID_SPANS
    if not (persist and mode == GROUPED_M):
        sched &= ~SCHED_N_FIRST
    if not (rn and sched & SCHED_FIRST_STEP_SETS_C) or sched & (SCHED_SPLIT_STEP | SCHED_IDLE_DEAD_WAVES):
        sched &= ~SCHED_FIRST_REV_SETS_C
    if not (rn and mode == VARIABLE_K):
        sched &= ~SCHED_OPERAND_REUSE  # (the persistent variable-K slot ring only)
    if persist or out_f32 or beta1:
        sched &= ~SCHED_EPI_HOLD  # (the non-persistent bf16 staging only)
    if persist or sched & SCHED_IDLE_DEAD_WAVES:
        sched &= ~SCHED_NP_FIRST_SETS_C  # (the non-persistent plain steady loops only)
    if persist:
        sched &= ~SCHED_NP_NT_STORES  # (epi_priv: SCHED_NT_STORES)
    if persist or out_f32 or beta1 or cfg.tile_n != 384:
        sched &= ~SCHED_EPI_TDM  # (the non-persistent 256 x 384 bf16 staging only)
    if persist or cfg.tile_n != 384:
        sched &= ~SCHED_HALF_GRID  # (the non-persistent 256 x 384 B-split step only)
    if persist and not p384 or cfg.tile_n != 384:
        sched &= ~SCHED_SB_GROUPS  # (the 256 x 384 B-split step: non-persistent or SCHED_P384)
    if not sched & SCHED_SB_GROUPS:
        sched &= ~SCHED_SB1_SEED  # (with SCHED_SB_GROUPS only)
    if cfg.tile_n != 256 or sched & (SCHED_SPLIT_STEP | SCHED_IDLE_DEAD_WAVES) or not sched & SCHED_ONE_ORDER:
        sched &= (
            ~SCHED_WG_DEFER
        )  # (the plain 256-wide K step only; without ONE_ORDER the odd waves' drain reads the wrong parity)
    if not (sched & SCHED_WG_DEFER and sched & SCHED_ONE_ORDER):
        sched &= ~SCHED_WG_OWN2
    if not (p384 and persist):
        sched &= ~(SCHED_P384 | SCHED_HEAD_TIE | SCHED_SEAM_PIPE | SCHED_SEAM_DECODE | SCHED_SLOT3_EARLY)
    if not (wgo and persist and ep):
        sched &= ~SCHED_WG_OVL
    if not (sched & SCHED_P384 and sched & SCHED_PROLOGUE_CLUSTER):
        sched &= ~SCHED_PB_NEAR
    if mode == GROUPED_M and not (sched & SCHED_P384 and sched & SCHED_PROLOGUE_CLUSTER and ldc >= N):
        sched &= ~SCHED_PB_DIMS__PTR
    if mode == GROUPED_M and not (sched & SCHED_P384 and sched & SCHED_PROLOGUE_CLUSTER):
        sched &= ~SCHED_PB_SYNC1
    if not (
        not persist
        and sched & SCHED_EPI_TDM
        and mode == GROUPED_M
        and cm * cn > 1
        and cfg.num_buffers == 3
        and sched & SCHED_SB_GROUPS
        and ldc >= N
        and N % cfg.tile_n == 0
    ):
        sched &= ~SCHED_R21F_64
    if not (
        sched & SCHED_P384
        and mode == GROUPED_M
        and cm * cn > 1
        and cfg.num_buffers == 3
        and sched & SCHED_SB_GROUPS
        and ldc >= N
        and N % cfg.tile_n == 0
    ):
        sched &= ~SCHED_R21F_68
    if not sched & SCHED_P384:
        sched &= ~((1 << 38) | (1 << 57))
    if not (ep and mode in (GROUPED_M, VARIABLE_K)):
        sched &= ~(1 << 207)
    w5 = ()
    if sched & (1 << 196):
        if (
            ep
            and rn
            and mode == VARIABLE_K
            and G == 224
            and ldc >= N
            and (M, N) in ((6144, 3584), (3584, 3072))
            and cfg.tile_m == cfg.tile_n == 256
        ):
            w5 = (M, N, ldc)
        else:
            sched &= ~(1 << 196)
    if sched & SCHED_W5_CONST and ep and mode == VARIABLE_K and G <= 32 and ldc >= N:
        w5 = (M, N, ldc)
    else:
        sched &= ~SCHED_W5_CONST
    if mode == GROUPED_M and sched & SCHED_PB_DIMS__PTR:
        w5 = (0, N, ldc)
    if sched & SCHED_R21F_64:
        w5 = (0, N, ldc)
    if not (rn and sched & SCHED_RING_NO_BARRIER):
        sched &= ~SCHED_W5_SEEDS
    if sched & SCHED_WG_OVL:  # (its write-back replaces the private blocks and their asynchronous stores)
        sched &= ~(
            SCHED_ASYNC_STORES
            | SCHED_TDM_STORES
            | SCHED_TDM_COUNT
            | SCHED_KEEP_STORE_REGS
            | SCHED_STAGE_AHEAD
            | SCHED_FIRST_STEP_SETS_C
            | SCHED_FIRST_REV_SETS_C
            | SCHED_OPERAND_REUSE
            | SCHED_RING_SYNC
            | SCHED_RING_NO_BARRIER
            | SCHED_DRAIN_NO_FENCE
        )
    if not sched & SCHED_WG_OWN2:
        sched &= ~3
    if not (rn and sched & SCHED_W5_CONST and sched & SCHED_TDM_STORES):
        sched &= ~8
    if not wgo:
        sched &= ~16
    if not (
        rn
        and sched & SCHED_W5_CONST
        and sched & SCHED_TDM_COUNT
        and sched & SCHED_WG_OWN2
        and (sched & 8 or not sched & SCHED_CARRY_DECODE)
    ):
        sched &= ~SCHED_WR_SEED
    if not (sched & SCHED_WR_SEED and sched & SCHED_TDM_STORES):
        sched &= ~SCHED_WC_ROW
    if mode == VARIABLE_K and not (sched & 16 and sched & SCHED_W5_CONST):
        sched &= ~SCHED_WC_FUSED
    if not (sched & SCHED_WR_SEED):
        sched &= ~SCHED_WC_LIGHT
    if mode == VARIABLE_K and not (sched & SCHED_WR_SEED and sched & SCHED_TDM_STORES):
        sched &= ~SCHED_WC_LOOK
    if not (
        rn
        and sched & SCHED_W5_CONST
        and sched & SCHED_W5_SEEDS
        and sched & SCHED_ASYNC_STORES
        and G == 32
        and n_cus == 256
        and (M, N, cm, cn) == (6144, 3072, 4, 4)
    ):
        sched &= ~SCHED_WA_QUAD
    if not (
        rn
        and sched & SCHED_W5_CONST
        and sched & SCHED_W5_SEEDS
        and sched & SCHED_ASYNC_STORES
        and G * M * ldc * 2 < 2147483648
        and (M, N) == (6144, 3072)
    ):
        sched &= ~SCHED_WA_QUAD
    if not (
        rn
        and sched & 8
        and sched & SCHED_TDM_COUNT
        and G == 32
        and n_cus == 256
        and (M, N, cm, cn, cfg.tile_m, cfg.tile_n) == (6144, 6144, 4, 4, 256, 256)
    ):
        sched &= ~SCHED_WA_TINY
    if not sched & SCHED_WA_TINY:
        sched &= ~SCHED_R21W_PHASE
    if not sched & SCHED_WA_QUAD:
        sched &= ~SCHED_R21W_PIN
    if not (sched & SCHED_WC_LIGHT and sched & SCHED_RING_SYNC and cm * cn > 1):
        sched &= ~SCHED_RV_SPLIT
    if not (
        cm * cn > 1
        and mode == GROUPED_M
        and sched & SCHED_P384
        and sched & SCHED_PROLOGUE_CLUSTER
        and sched & SCHED_SLOT3_EARLY
        and sched & SCHED_SEAM_PIPE
        and sched & SCHED_SB_GROUPS
    ):
        sched &= ~SCHED_R22C_M121
    if mode != GROUPED_M or N not in (3072, 6144) or cfg.tile_n != 384:
        sched &= ~SCHED_R22C_M121
    if not (cm * cn > 1 and sched & SCHED_RV_SPLIT):
        sched &= ~SCHED_R22C_124
    if not (M % 256 == N % 256 == 0 and cfg.tile_m == cfg.tile_n == 256):
        sched &= ~SCHED_R22C_124
    if not (M % 256 == N % 256 == 0 and cfg.tile_m == cfg.tile_n == 256):
        sched &= ~SCHED_R22C_124
    if not (sched & SCHED_RV_SPLIT and sched & SCHED_WC_ROW and sched & SCHED_TDM_STORES):
        sched &= ~SCHED_R22B_132
    if not (
        mode == GROUPED_M
        and cm * cn > 1
        and N in (3072, 6144)
        and cfg.tile_n == 384
        and sched & SCHED_P384
        and sched & SCHED_PB_NEAR
        and sched & SCHED_SEAM_PIPE
        and sched & SCHED_SLOT3_EARLY
    ):
        sched &= ~SCHED_R23_137
    if not (sched & SCHED_WA_QUAD and sched & SCHED_R21W_PIN):
        sched &= ~SCHED_R23_170
    if not (sched & SCHED_WA_TINY):
        sched &= ~SCHED_R23_176
    if not (
        mode == VARIABLE_K
        and G == 32
        and sched & SCHED_R22C_124
        and not sched & (SCHED_WA_TINY | SCHED_WA_QUAD)
        and cfg.num_buffers == 4
    ):
        sched &= ~(1 << 242)
    if not (
        ep
        and rn
        and n_cus == 256
        and N in (3072, 3584, 6144)
        and not sched & SCHED_CARRY_DECODE
        and mode == GROUPED_M
        and G == 224
        and (M, cm) in ((131040, 2), (262080, 4))
        and cfg.tile_m == 320
        and cfg.tile_n == 256
        and sched & SCHED_SPLIT_STEP
    ):
        sched &= ~(1 << 203)
    if not (
        ep
        and rn
        and mode == GROUPED_M
        and sched & (1 << 203)
        and cfg.num_buffers == 3
        and cfg.kpair == 1
        and not k_tail
    ):
        sched &= ~(1 << 226)
    if not (
        ep
        and rn
        and mode == GROUPED_M
        and sched & (1 << 203)
        and cfg.num_buffers == 3
        and cfg.kpair == 1
        and not k_tail
        and N in (6144, 3072)
        and sched & SCHED_RING_SYNC
        and sched & SCHED_SPLIT_STEP
    ):
        sched &= ~(1 << 273)
    if not (
        ep
        and rn
        and mode == VARIABLE_K
        and sched & (1 << 196)
        and cfg.num_buffers == 3
        and sched & SCHED_STAGE_AHEAD
        and sched & SCHED_ASYNC_STORES
        and not sched & (SCHED_TDM_STORES | SCHED_CARRY_DECODE | SCHED_OPERAND_REUSE)
        and cfg.kpair == 1
        and sched & SCHED_RING_SYNC
    ):
        sched &= ~(1 << 323)
    if not (
        ep
        and rn
        and mode == GROUPED_M
        and sched & (1 << 203)
        and cfg.num_buffers == 3
        and cfg.kpair == 1
        and not k_tail
        and sched & (1 << 207)
        and M == 262080
        and sched & (1 << 273)
        and sched & SCHED_RING_SYNC
        and sched & SCHED_SPLIT_STEP
        and cfg.tile_m == 320
        and cfg.tile_n == 256
    ):
        sched &= ~(1 << 376)
    if not (
        ep
        and rn
        and mode == VARIABLE_K
        and sched & (1 << 196)
        and cfg.num_buffers == 3
        and sched & SCHED_STAGE_AHEAD
        and sched & SCHED_ASYNC_STORES
        and not sched & (SCHED_TDM_STORES | SCHED_CARRY_DECODE | SCHED_OPERAND_REUSE)
        and cfg.kpair == 1
        and sched & SCHED_KEEP_STORE_REGS
        and cfg.tile_m == cfg.tile_n == 256
        and G == 224
        and sched & (1 << 323)
        and sched & SCHED_STAGE_AHEAD
        and not sched & SCHED_TDM_STORES
    ):
        sched &= ~(1 << 407)
    if not (
        ep
        and rn
        and mode == GROUPED_M
        and sched & (1 << 203)
        and cfg.num_buffers == 3
        and cfg.kpair == 1
        and not k_tail
        and G == 224
        and M == 262080
        and cm == 4
        and cfg.tile_m == 320
        and cfg.tile_n == 256
        and N % 256 == 0
        and not out_f32
        and not beta1
        and sched & (1 << 207)
        and sched & SCHED_RING_SYNC
        and sched & SCHED_SPLIT_STEP
        and sched & ((1 << 273) | (1 << 226))
        and not sched & (SCHED_TDM_STORES | SCHED_ASYNC_STORES)
    ):
        sched &= ~(1 << 569)
    # XW (bits 640..719): the per-XCD split; the plain variable-K order or the KQ25 task list only
    if not (
        persist
        and ep
        and rn
        and n_cus == 256
        and (
            (
                mode == VARIABLE_K
                and not sched
                & (SCHED_WA_TINY | SCHED_WA_QUAD | SCHED_OPERAND_REUSE | SCHED_CARRY_DECODE | SCHED_P384)
            )
            or (mode == GROUPED_M and sched & (1 << 203))
        )
    ):
        sched &= ~(((1 << 80) - 1) << 640)
    # XA / XA_NF (bits 720, 721): the XCD-affine order; the plain variable-K order only
    if not (
        persist
        and ep
        and rn
        and n_cus == 256
        and mode == VARIABLE_K
        and G % 8 == 0
        and not sched & (SCHED_WA_TINY | SCHED_WA_QUAD | SCHED_OPERAND_REUSE | SCHED_P384)
    ):
        sched &= ~(1 << 720)
    if not sched & (1 << 720):
        sched &= ~(1 << 721)
    if not sched & SCHED_WA_QUAD:  # XQ
        sched &= ~(1 << 722)
    if not (
        persist and mode == GROUPED_M and sched & SCHED_P384 and n_cus == 256 and (cm, cn) == (4, 4)
    ):  # XG
        sched &= ~(1 << 723)
    if not (
        persist
        and mode == GROUPED_M
        and sched & SCHED_P384
        and sched & SCHED_SLOT3_EARLY
        and not sched & SCHED_WG_OVL
        and cfg[2] == 3
        and cfg[3] == 1
    ):  # PL
        sched &= ~((1 << 726) | (1 << 727) | (1 << 728) | (1 << 729))
    for _b in (726, 727, 728):  # (one plan: the lowest bit)
        if sched & (1 << _b):
            sched &= ~sum(1 << _c for _c in range(_b + 1, 730))
    if not (
        persist
        and mode == GROUPED_M
        and sched & SCHED_P384
        and sched & SCHED_SLOT3_EARLY
        and sched & SCHED_SEAM_PIPE
        and not sched & SCHED_WG_OVL
        and cfg[2] == 3
        and cfg[3] == 1
    ):  # B1L
        sched &= ~(1 << 730)
    if not (
        persist
        and mode == GROUPED_M
        and sched & SCHED_P384
        and sched & SCHED_SLOT3_EARLY
        and sched & SCHED_SEAM_PIPE
        and sched & SCHED_SEAM_DECODE
        and sched & (1 << 727)
        and not sched & (SCHED_WG_OVL | SCHED_R21F_68 | (1 << 730))
        and cfg[2] == 3
        and cfg[3] == 1
    ):  # RN
        sched &= ~(1 << 735)
    if not (
        ep
        and rn
        and mode == GROUPED_M
        and cfg.kpair == 1
        and cfg.tile_n == 256
        and not out_f32
        and not beta1
        and not sched & (SCHED_ASYNC_STORES | SCHED_TDM_STORES | SCHED_TDM_COUNT | SCHED_P384 | SCHED_WG_OVL)
        and not sched & (1 << 569)
    ):  # KTS
        sched &= ~(1 << 731)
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
        *w5,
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


# X0: the GPU process runs without XNACK (target id gfx1250:xnack-), so no memory access is ever replayed
# and the registers of an issued load / store need not be kept until it is acknowledged. FlyDSL's target carries no
# xnack feature ("any"), and its LLVM then keeps them with s_wait_xcnt unless this variable says otherwise. The
# variable is part of FlyDSL's cache key for gfx1250; it is set for this module's own compile only, and only for a
# config that asks for it (SCHED_XNACK_OFF_CODEGEN, a host-side flag taken out of the sched word before the kernel key).
import contextlib as _ctx
import os as _os


@_ctx.contextmanager
def _xnack_off_codegen():
    old = _os.environ.get("LLVM_GFX1250_ANY_XNACK_CODEGEN")  # envs: allow (LLVM's, saved and restored)
    _os.environ["LLVM_GFX1250_ANY_XNACK_CODEGEN"] = "0"
    try:
        yield
    finally:
        if old is None:
            _os.environ.pop("LLVM_GFX1250_ANY_XNACK_CODEGEN", None)
        else:
            _os.environ["LLVM_GFX1250_ANY_XNACK_CODEGEN"] = old


def _gemm(mode, a, sa, b, sb, out_dtype, out, accumulate, config, tabs=(None, None), m_out=None):
    """The entry points' shared body: the plan of the call's signature where there is one, else every check, the
    config (``config`` or the static pick, made safe for the K tail), the compiled launcher of the call's
    constexprs and the plan for the next call. ``tabs``: the mode's two offset tables, ``m_out``: grouped-M's."""
    g0, g1 = tabs
    dev = a.get_device()
    key = (
        (mode, config, out_dtype, accumulate, m_out, dev, a.shape, a.stride(), a.dtype),
        (b.shape, b.is_contiguous(), b.dtype, b.get_device()),
        (sa.shape, sa.is_contiguous(), sa.dtype, sa.get_device()),
        (sb.shape, sb.is_contiguous(), sb.dtype, sb.get_device()),
        out is not None and (out.shape, out.stride(), out.dtype, out.get_device()),
        g0 is not None and _sig(g0),
        g1 is not None and _sig(g1),
    )
    plan = _PLANS.get(key)
    cur = torch._C._cuda_getDevice()
    if plan is not None:
        fn, ints, const, slack, shape = plan
        res = torch.empty(shape, dtype=out_dtype, device=a.device) if out is None else out
        o, pa, pb = res.data_ptr(), a.data_ptr(), b.data_ptr()
        # launched if out, a and b are 16-byte aligned, a (so every tensor: the key has their devices) is on the
        # current device, a's storage holds its last 16-row block, and a and b have the storage slack the plan's
        # config relies on (else the full path); an unused offset table: any valid pointer
        if (
            not (o | pa | pb) & 15
            and dev == cur
            and _a_slack(a) >= slack
            and not (slack and _slack(b) < slack)
        ):
            p0, p1 = o if g0 is None else g0.data_ptr(), o if g1 is None else g1.data_ptr()
            stream = torch._C._cuda_getCurrentRawStream(cur)  # (the raw handle: no Stream object per launch)
            fn(o, pa, pb, sa.data_ptr(), sb.data_ptr(), p0, p1, *ints, stream, *const)
            return res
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
    xnack_off = bool(cfg.sched & SCHED_XNACK_OFF_CODEGEN)
    cfg = cfg._replace(sched=cfg.sched & ~SCHED_XNACK_OFF_CODEGEN)
    # variable-K: any expert may have an odd count of 128 tokens
    cfg, slack = _tail_safe(cfg, WMMA_K if mode == VARIABLE_K else K, a, b)
    if cfg.sched & ((1 << 38) | (1 << 57)) and K not in (3072, 6144):
        cfg = cfg._replace(sched=cfg.sched & ~((1 << 38) | (1 << 57)))
    if cfg.persist and cfg.sched & SCHED_P384 and (K // WMMA_K % 3 or K // WMMA_K < 6):
        # (SCHED_P384's tiles end in slot 2 and start in slot 0: whole revolutions of the 3 slots, two at least)
        cfg = cfg._replace(persist=False, sched=cfg.sched & ~SCHED_P384)
    # MM31: specialization lives in the constexpr sched key, never infer routing from M.
    if cfg.sched & (63 << 236):
        _expected = {(6144, 6144): 236, (6144, 3072): 237, (3072, 6144): 238}.get((N, K))
        _special = 0
        if (
            mode == GROUPED_M
            and bf16
            and not accumulate
            and G == 32
            and _expected is not None
            and cfg.kpair == 1
        ):
            if cfg.sched & (1 << _expected) and ldc == N:
                _special = 1 << _expected
            elif cfg.sched & (1 << (_expected + 3)):
                _special = 1 << (_expected + 3)
        cfg = cfg._replace(sched=(cfg.sched & ~(63 << 236)) | _special)
    # Only a full three-slot ring may drop the steady refill's out-of-range branch; hand-made configs check K too.
    if cfg.sched & (1 << 226) and K % (3 * WMMA_K):
        cfg = cfg._replace(sched=cfg.sched & ~(1 << 226))
    if cfg.sched & (1 << 273) and K != 28 * WMMA_K:
        cfg = cfg._replace(sched=cfg.sched & ~(1 << 273))
    if cfg.sched & (1 << 376) and K != 28 * WMMA_K:
        cfg = cfg._replace(sched=cfg.sched & ~(1 << 376))
    k_tail = mode == VARIABLE_K or K % (WMMA_K * cfg.kpair) != 0
    const = constexprs(mode, cfg, M, N, G, k_tail, not bf16, accumulate, ldc=ldc)
    ints = (M, N, K, K, K, ldc, K, K)  # (a's and b's rows and the scales' 32-row groups are K bytes apart)
    ptrs = [t.data_ptr() for t in (out, a, b, sa, sb, out if g0 is None else g0, out if g1 is None else g1)]
    fn = _COMPILED.get((const, xnack_off))
    if fn is not None:
        fn(*ptrs, *ints, torch._C._cuda_getCurrentRawStream(cur), *const)
    else:
        typed = [flyc.from_c_void_p(fx.Int8, p, assumed_align=16) for p in ptrs]
        # compiles and runs this call (None: compile only)
        with _xnack_off_codegen() if xnack_off else _ctx.nullcontext():
            fn = flyc.compile(_launch_gemm_mxfp8, *typed, *ints, torch.cuda.current_stream(), *const)
        if fn is None:
            return out
        _COMPILED[(const, xnack_off)] = fn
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
