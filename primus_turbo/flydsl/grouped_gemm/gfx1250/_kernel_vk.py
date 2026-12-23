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

"""gfx1250 grouped-GEMM variable-K / wgrad kernel: @flyc.jit _launch_grouped_bf16_variable_k.
One kernel per file, so an edit here changes only this kernel's FlyDSL cache key."""

from __future__ import annotations

import math

import flydsl.compiler as flyc
import flydsl.expr as fx
from flydsl._mlir import ir
from flydsl._mlir.dialects import llvm as _llvm
from flydsl._mlir.dialects import rocdl as _rocdl
from flydsl.expr import const_expr, gpu, range_constexpr, rocdl
from flydsl.expr.arith import _to_raw as _raw
from flydsl.expr.rocdl import cluster as _cluster
from flydsl.expr.rocdl import tdm_ops
from flydsl.expr.typing import Constexpr, T
from flydsl.expr.typing import Vector as Vec

from ._consts import *  # noqa: F401,F403
from ._device_helpers import *  # noqa: F401,F403

# What `xcd_band_skew`'s gate asks of the narrow band: it is taken only where the walk model says it
# takes at least 3% off the busiest walk slot's k-tiles. Measured on the DeepSeek-V3 wgrad fc2 key
# (MI455X, G 32), the narrow band wins at a modelled 5.98% (lognorm30 2048, +2.25%), 7.48%
# (adv 1024, +1.47%) and 14.6% - 15.2% (lognorm170, +6.07% to +8.05%), and loses at a modelled
# 1.45% (adv 2048, -1.57%) and 2.05% (adv 4096, +0.11%, noise); even routing models 0.00% and is
# within noise. Any threshold in (2.05%, 5.98%] classifies all of them; 3% is the round number in it.
VK_BAND_GAIN_NUM, VK_BAND_GAIN_DEN = 3, 100


@flyc.jit
def _launch_grouped_bf16_variable_k(
    arg_c: fx.Pointer,
    arg_a: fx.Pointer,
    arg_b: fx.Pointer,
    arg_etab: fx.Pointer,
    stream: fx.Stream,
    i32_n: fx.Int32,
    i32_k: fx.Int32,
    G: Constexpr[int],
    N_BLOCKS_N: Constexpr[int],
    N_BLOCKS_K: Constexpr[int],
    C_GRP_ELEMS: Constexpr[int],
    tile_m: Constexpr[int],
    tile_n: Constexpr[int],
    tile_k: Constexpr[int],
    m_warp: Constexpr[int],
    n_warp: Constexpr[int],
    num_buffers: Constexpr[int],
    is_f16: Constexpr[int] = 0,
    group_m: Constexpr[int] = 16,
    num_xcd: Constexpr[int] = 1,
    xcd_band: Constexpr[int] = 32,
    wmma_b2b: Constexpr[int] = 0,
    frag_pipeline: Constexpr[int] = 1,
    split_bar: Constexpr[int] = 0,
    k_tiles_const: Constexpr[int] = 0,
    # `c_off` is `g_idx * C_GRP_ELEMS + blk_n * ldc + blk_k`, so the stride and the per-expert
    # span must move TOGETHER or the store walks off the allocation; the entry point derives
    # `C_GRP_ELEMS` from this value and checks `out` against it.
    out_ldc: Constexpr[int] = 0,
    tdm_load_cache: Constexpr[int] = 0,
    tdm_store_cache: Constexpr[int] = 0,
    lds_pad: Constexpr[int] = 16,
    wave_grid: Constexpr[int] = 0,
    # Persistent workgroups.  0 = one workgroup per output tile, grid = TOTAL_TILES. > 0
    # launches exactly `persist` workgroups, each walking `TOTAL_TILES // persist` tiles; it
    # must DIVIDE TOTAL_TILES so the trip count stays a compile-time constant, and leave at
    # least 2 tiles per workgroup.
    persist: Constexpr[int] = 0,
    issue_first: Constexpr[int] = 0,
    # Bit-identical output.  n must divide ``wmma_m_rep`` so a chunk boundary never cuts a WMMA
    # fragment. A band's dim-0 extent goes NEGATIVE on a short tail or dead tile and the
    # descriptor field is unsigned -- a negative value is the FULL window -- so every extent is
    # clamped.
    epi_chunk: Constexpr[int] = 1,
    # 1: the stage-closing LDS wait of a deferred last sub-step is emitted after the k-tile's
    #    closing fence, so the scheduler cannot hoist it above the in-body sub-steps' matrix ops.
    # 2: 1, and each sub-step's fragment reads are issued one per matrix op at the head of the
    #    previous sub-step's run, one scheduling region per sub-step, with the running sub-step's
    #    fragments held live to the end of its run (see the NT launcher's `lds_cosched`).
    lds_cosched: Constexpr[int] = 0,
    # Workgroup cluster of mc_m x mc_n output tiles of ONE expert (1-D grid, cluster = mc_m*mc_n
    # consecutive workgroup ids) with TDM multicast: peers on one OUT_M block share the A block,
    # peers on one OUT_N block share the B block. All tiles of an expert have the same K range, so
    # peers agree on the k-tile count and on every load's extent. 1 x 1 = off.
    mc_m: Constexpr[int] = 1,
    mc_n: Constexpr[int] = 1,
    # early_timeout bit of the multicast loads.
    mc_early: Constexpr[int] = 1,
    # Cluster barrier every mc_sync steady k-tiles (0 = none).
    mc_sync: Constexpr[int] = 0,
    # 1 = cluster barrier at the start of every tile.
    mc_tile_sync: Constexpr[int] = 0,
    # 1 = cluster barrier after the last k-tile's fence, before the epilogue restages C.
    mc_epi_sync: Constexpr[int] = 0,
    # > 0 (needs lds_cosched=2 and split_bar): the next k-tile's sub-step-0 fragments are read
    # inside this k-tile's barrier window, after the first `head_pipe` deferred matrix ops and the
    # barrier wait, and carried into the next k-tile; the steady loop runs whole ring rotations so
    # every slot address is a loop-invariant register.
    head_pipe: Constexpr[int] = 0,
    # 1: with head_pipe, each run's fragment reads are issued as one burst at its head instead of
    #    one per matrix op, and the previous k-tile's deferred fragments are held live across it.
    hp_burst: Constexpr[int] = 0,
    # 1: with head_pipe, the rotation's k-tile index is made opaque to the loop optimizer, so the
    #    unrolled copies recompute their TDM addresses instead of each carrying strength-reduced
    #    64-bit induction variables, which spill the scalar file.
    hp_opaque: Constexpr[int] = 0,
    # bit 0: every wave issues one TDM load per k-tile -- waves [0, W/2) a row band of A, the others
    #        the same band of B -- with a wave-uniform descriptor built from per-wave constants, so
    #        the issue block has no branch. Same LDS image as the two-wave issue (needs tile_m ==
    #        tile_n, so both operands share the row pitch and the padding).
    # bit 1: with head_pipe, the issue block moves from the head of the k-tile's first run to behind
    #        that run's fragment reads, with its scalar ops spread between the matrix ops.
    tdm_deal: Constexpr[int] = 0,
    # Persistent tile seam (needs persist and two ring slots past the C staging).
    # bit 0: the epilogue prefetches the next tile's k-tiles 0 AND 1 (both slots clear of the staging).
    # bit 1 (needs bit 0, head_pipe, num_buffers=4): no store wait and seam barrier at the end of the
    #        epilogue. The next tile waits for its k-tile 0 only (TENSORcnt retires in order, and k-tiles 0
    #        and 1 were issued ahead of the stores), runs k-tile 0, then waits for everything -- this
    #        wave's share of the store included -- and a barrier before it issues k-tiles 2 and 3, the
    #        first ones that land on the staging. K_TILES is clamped to >= 4 so that k-tile is a steady one.
    # bit 2: the next tile's decode (expert table reads included) is done at the top of the tile.
    vk_ovl: Constexpr[int] = 0,
    # Persistent tile seam, the epilogue and the tile decode (needs persist). Bit-identical to 0: it moves
    # matrix ops, staging writes and table reads, never an address, an extent or an accumulation order.
    # bit 0 (needs a deferred last sub-step -- head_pipe or split_bar -- and epi_chunk > 1): the last
    #        k-tile's deferred sub-step runs one epilogue chunk at a time, and each chunk's matrix ops are
    #        dealt between the conversion and staging writes of the chunk before it, whose results are
    #        already final; the last chunk's conversion is the only one left without matrix work.
    # bit 1: the tile decode is carried over from the previous tile's next-tile decode instead of being
    #        recomputed, with its expert-table read, at the top of every tile.
    # bit 2: with vk_ovl bit 2, the next tile's decode moves from the top of the tile to behind its first
    #        head read, past the prologue barriers (which would wait for its table read), and the table
    #        words are made uniform only in the epilogue that consumes them.
    # bit 3 (needs head_pipe and vk_ovl bit 1): the tile's first k-tile does not wait for its whole
    #        sub-step 0 read: the head is read in first-use order and each matrix op waits for its own
    #        fragments only.
    # bit 4 (needs head_pipe, num_buffers=4 and vk_ovl bits 0 and 2): the next tile's k-tiles 0 and 1 are
    #        issued as soon as their ring slots are free -- ahead of the tile's second-to-last k-tile when
    #        K_TILES % 4 == 0, ahead of its last one when K_TILES % 4 == 3 -- instead of in the epilogue,
    #        so their load latency is no longer waited for at the top of the next tile.
    # bit 7 (needs bits 0 and 4, vk_ovl = 7 and whole output tiles): C leaves through the vector memory path.
    #        Each wave stages its own sub-tile, one 16-row block at a time, in a private LDS region past the
    #        ring, reads every block back row-major (16 lanes per 256 B row segment) and stores it with
    #        full-line global stores, so there is no staging barrier, no TDM store and no store descriptor,
    #        and the ring never holds C. The next tile's k-tiles 2 and 3 are issued at the epilogue fence,
    #        right behind its k-tiles 0 and 1, and its peeled k-tile 0 issues nothing.
    # bit 8 (needs bit 7): the read-back and store of each block is one asynchronous LDS-to-global store per
    #        row pair instead of an LDS load and a global store.
    # bit 9 (needs bit 0, vk_ovl bit 1, whole output tiles; excludes bit 7): C is staged as without it, but each
    #        wave stores the rows it staged itself, two rows per asynchronous LDS-to-global store (full 128 B
    #        lines), a chunk at a time two chunks behind its staging writes: no staging barrier, no TDM store
    #        and no store descriptor, and the stores count on ASYNCcnt instead of TENSORcnt. The next tile's
    #        k-tiles 2 and 3 are issued once every wave's stores have read the staging (ASYNCcnt 0 and a
    #        barrier): at its peeled k-tile 0's fence, or with bit 10 at its prologue fence.
    # bit 11 (needs bit 7 without bit 8): the epilogue runs in steps of one 16-row block: a step deals the next
    #        block's matrix ops, this block's conversions and the staging writes between them, and ends with the
    #        read-back of the block staged one step earlier as one burst, so the DS port turns from writes to
    #        reads once per block instead of once per fragment; the stores of a block follow one step later,
    #        one per matrix op.
    # bit 13 (needs bit 11): the last two blocks of every wave leave by asynchronous LDS-to-global stores straight
    #        from the private staging (no read-back, no store data in registers); they complete in the background
    #        and the staging blocks they read are reused only by the next tile's epilogue, which waits for them.
    # bit 14 (needs bit 0, vk_ovl bit 1, an even epi_chunk > 1 and half the C staging within one ring slot;
    #        excludes bits 7 and 9): C is staged chunk-major, so the first half of the chunks fills the ring slot
    #        of the next tile's k-tile 2 and the second half that of its k-tile 3, and the next tile releases the
    #        two slots one k-step apart: its peeled k-tile 0 waits for the first half of the store ops only and
    #        issues k-tile 2, its k-tile 1 (which still issues k-tile 4 at its head) waits for the second half
    #        and issues k-tile 3. K_TILES is clamped to >= 6 so that k-tiles 1 and 2 are steady ones.
    # bit 16 (needs bits 11 and 13): the private staging has three 16-row blocks per wave at a dense 256 B row
    #        pitch, the 16 B chunks of row r XOR-swizzled by r (conflict-free for both the fragment-layout writes
    #        and the row-major reads), and the last three blocks leave by asynchronous stores.
    # bit 17 (needs bit 11): a block's read-back is held two steps instead of one before its stores.
    # bit 19 (needs bit 7): the C global stores carry the non-temporal hint.
    # bit 18 (needs bit 11): every block is staged within its own step -- its last two staging writes follow the
    #        step's matrix ops instead of opening the next step -- so no conversion result lives across a step.
    # bit 15 (DIAGNOSTIC ONLY, WRONG OUTPUT; needs bit 0, epi_chunk even, excludes bits 7 / 9 / 14): the TDM
    #        stores of the second half of the chunks are skipped, to measure the kernel with half the C traffic.
    # bit 12 (needs mc_tile_sync and a cluster): the per-tile cluster barrier is split: each workgroup signals
    #        it at its epilogue fence (all its waves are past the k-loop) when a next tile follows, and the next
    #        tile only waits for it, so a peer that is up to an epilogue behind no longer stalls the others.
    # bit 20 (needs bit 4): every next-tile k-tile goes out at the first k-tile head at which its ring slot is free,
    #        whatever K_TILES % 4. With bit 7 the ring runs on across the seam: the heads of the last three k-tiles
    #        issue the next tile's k-tiles (K_TILES + j) % 4, j = 0, 1, 2, the epilogue the fourth, and the next
    #        tile waits for all four at its prologue fence. Without bit 7 the next tile's k-tile 0 goes out at the
    #        head of k-tile K_TILES - 4 + (-K_TILES) % 4 + 1 and its k-tile 1 one k-tile later (the epilogue when
    #        that is past the last k-tile); K_TILES % 4 == 1, where k-tile 1's slot frees first, keeps both in the
    #        epilogue so that k-tile 0 still retires first.
    # bit 21 (needs bits 7 and 20, tdm_deal = 3): the next-tile k-tile that a drain head (and the epilogue) issues
    #        is selected without a branch -- its index (K_TILES + j) % 4 and its ring slot are scalars -- and the
    #        issue is dealt between the matrix ops of the k-tile's first run, like a steady k-tile's (tdm_deal
    #        bit 1), so neither the issue nor the next tile's decode that feeds it runs ahead of the k-tile's
    #        matrix work. Same loads, same slots, same descriptors as bit 20 alone.
    # bits 22-23 (field f = (vk_seam >> 22) & 3; need bit 11): a fragment's staging write follows its conversion
    #        by (2, 3, 4, 6)[f] epilogue slots instead of 2, so fewer staging writes wait for every VALU write in
    #        flight (matrix ops included). Same staging writes, read-backs and stores.
    # Bits 20 - 23 were built and measured without bits 8 - 10 and 14 - 18, and refuse them.
    vk_seam: Constexpr[int] = 0,
    # > 0 (needs persist): phase groups of tile walks (clusters, or workgroups without one) start their first
    # tile later, so that the groups reach their tile seams -- and their C write-back bursts -- out of phase.
    # bits 0-9: sleep per group step, in 64-clock `s_sleep` units; bits 10-11: groups, 0 = 2 by walk parity,
    # 1 = 2 by walk half (walk < C_STEP / 2 or not), 2 = 4 by walk % 4, 3 = 4 by walk quarter. Group g sleeps
    # g steps.
    vk_stagger: Constexpr[int] = 0,
    # beta = 1 into an fp32 `arg_c` (e.g. a weight's main_grad): `out[g] += sum` with the old C added to the
    # fp32 accumulators, no rounding to the operand dtype. 0 = overwrite a bf16 / fp16 `arg_c`. 1 = the old C
    # comes through LDS: TDM loads of two row halves (the first during the last k-tile, into the buffer it
    # does not read), the sum staged in place over them and TDM-stored. 2 = every lane reads its fragments of
    # the old C from global memory into registers and writes the sums back, no LDS. 5 / 6 = the store of 1 / 2
    # without the old C: `out[g] = sum` as fp32, for the first write of a step into a buffer nobody cleared.
    accum: Constexpr[int] = 0,
    # `arg_c` under `accum`. 0 = fp32, as above. 1 = the operand dtype (e.g. a bf16 main_grad): the old C is added
    # to the fp32 accumulators and the sum rounded once; with `accum` 1 a tile that fits one ring buffer comes in
    # whole during the last k-tile. 2 = the operand dtype, the accumulators rounded to it before the add, which
    # reproduces a separate dW and `out.add_(dW)` bit for bit (the entry's `_round_first` test hook).
    accum_c16: Constexpr[int] = 0,
    # > 0: the XCD band (in tiles, like xcd_band) the walk takes when an expert holds more than 1.25x the mean rows
    # *and* the walk model says the narrow band takes at least VK_BAND_GAIN_NUM / VK_BAND_GAIN_DEN off the busiest
    # walk slot, xcd_band otherwise. Under skewed routing a cluster's time is the rows of the experts its walk
    # visits, and a band of B / mc cluster tiles keeps a cluster on B / (2 mc) consecutive tiles per span, so a wide
    # band hands the heavy experts to a few clusters; at near-balanced routing the wide band's L2 locality wins. The
    # rows test alone cannot tell the two apart -- it fires on routings the narrow band loses on -- so the gate also
    # replays the walk: `n[slot][expert]` is a trace-time matrix (`_vk_band_gate_plan`), and the k-tiles of the
    # busiest slot under each band come out of a bucket sum of the expert table, the same for every workgroup.
    # Bit-identical to 0 whichever band is picked: both bands permute the same tiles.
    xcd_band_skew: Constexpr[int] = 0,
    # 1 (needs persist): when an expert holds more than 1.25x the mean rows (the `xcd_band_skew` test), the walk's
    # expert slots are dealt longest first. The band taken then must keep every walk on one position per round
    # (its span divides the round), so the tiles slot s holds past whole rounds land on the same walks for every s
    # of one class s % P, P = round / gcd(round, tiles per expert): a walk's time is a constant plus or minus the
    # k-tiles of one class. The experts, by rows descending, each join the class with the fewest k-tiles so far
    # (then the fewest members, then the lowest class) that is not full, and member n of class q takes slot
    # q + n * P. The order is read from the expert table, the same for every workgroup. Bit-identical to 0: the
    # slots are a permutation of whole experts.
    skew_lpt: Constexpr[int] = 0,
):
    WMMA_M = WMMA_N = 16
    WMMA_K = 32
    WAVE = 32
    EB = 2
    K_WS = tile_k // WMMA_K
    warp_tile_m = tile_m // m_warp
    warp_tile_n = tile_n // n_warp
    wmma_m_rep = warp_tile_m // WMMA_M
    wmma_n_rep = warp_tile_n // WMMA_N
    n_acc = wmma_m_rep * wmma_n_rep
    num_waves = m_warp * n_warp
    block = num_waves * WAVE
    TILES_PER_EXPERT = N_BLOCKS_N * N_BLOCKS_K
    TOTAL_TILES = G * TILES_PER_EXPERT
    PERSIST = persist if persist else TOTAL_TILES
    TILES_PER_WG = TOTAL_TILES // PERSIST
    if persist:
        if TOTAL_TILES % persist:
            raise ValueError(f"persist={persist} must divide TOTAL_TILES={TOTAL_TILES}")
        if TILES_PER_WG < 2:
            raise ValueError(
                f"persist={persist} leaves {TILES_PER_WG} tile(s) per workgroup; with one "
                f"tile 'the accumulator was not cleared between tiles' is unobservable"
            )
    if epi_chunk < 1 or wmma_m_rep % epi_chunk:
        raise ValueError(f"epi_chunk must divide wmma_m_rep={wmma_m_rep}, got {epi_chunk}")
    NB1 = num_buffers - 1
    MC = mc_m * mc_n
    if mc_m not in (1, 2, 4) or mc_n not in (1, 2, 4):
        raise ValueError(f"mc_m and mc_n must be 1, 2 or 4, got {mc_m} x {mc_n}")
    if MC > 1:
        # The tile walk runs over whole clusters inside one expert, so a peer never sits in
        # another expert (whose K range differs) and every peer walks the same trip count.
        if N_BLOCKS_N % mc_m or N_BLOCKS_K % mc_n:
            raise ValueError(
                f"a {mc_m} x {mc_n} cluster needs whole clusters per expert: "
                f"N_BLOCKS_N={N_BLOCKS_N}, N_BLOCKS_K={N_BLOCKS_K}"
            )
        if PERSIST % MC:
            raise ValueError(f"the grid ({PERSIST}) must be a whole number of {MC}-workgroup clusters")
        if group_m % mc_m or (num_xcd > 1 and xcd_band % MC):
            raise ValueError(f"group_m={group_m} / xcd_band={xcd_band} must be multiples of the cluster")
    if mc_sync < 0:
        raise ValueError(f"mc_sync must be >= 0, got {mc_sync}")

    def _pow2(v):
        return v > 0 and v & (v - 1) == 0

    if xcd_band_skew < 0 or (xcd_band_skew and (num_xcd <= 1 or xcd_band_skew % MC)):
        raise ValueError(
            f"xcd_band_skew={xcd_band_skew} needs num_xcd > 1 and a multiple of the cluster ({MC} workgroups)"
        )
    C_TOTAL = TOTAL_TILES // MC
    C_PER_EXPERT = TILES_PER_EXPERT // MC
    C_STEP = PERSIST // MC
    LPT_P = 1
    if skew_lpt:
        lpt_step, lpt_per = (C_STEP, C_PER_EXPERT) if MC > 1 else (PERSIST, TILES_PER_EXPERT)
        lpt_span = (xcd_band_skew or xcd_band) // MC * num_xcd
        if not (num_xcd > 1 and 0 < lpt_span <= lpt_step * TILES_PER_WG):
            lpt_span = 1
        lpt_p = lpt_step // math.gcd(lpt_step, lpt_per)
        if skew_lpt != 1 or not persist or lpt_step % lpt_span or G % lpt_p:
            raise ValueError(
                f"skew_lpt={skew_lpt} must be 0 or 1 and needs persist and a skew band whose span ({lpt_span}) "
                f"divides the walk round ({lpt_step})"
            )
        # The class key packs (k-tiles << 10) | (members << 5) | class and the order holds an expert per byte: past 32
        # classes, 32 members per class or 256 experts the walk keeps its plain order.
        if lpt_p <= 32 and G // lpt_p <= 32 and G <= 256:
            LPT_P = lpt_p
    # The narrow band's gate (see `xcd_band_skew`): the k-tile floor of the k-loop's `K_TILES`, the row
    # cap that keeps a walk slot's k-tiles inside Int32, and the walk plan the two bands are weighed on.
    # No plan (a walk the closed form does not cover) leaves the rows test alone, i.e. today's rule.
    GATE_KT_MIN = NB1 + 3 if vk_seam & 16384 else (NB1 + 1 if vk_ovl & 2 else NB1)
    GATE_RMAX = ((1 << 15) - 1) * tile_k
    gate_plan = (
        _vk_band_gate_plan(
            *((C_TOTAL, C_PER_EXPERT, C_STEP) if MC > 1 else (TOTAL_TILES, TILES_PER_EXPERT, PERSIST)),
            num_xcd,
            xcd_band // MC,
            xcd_band_skew // MC,
            G,
        )
        if xcd_band_skew
        else None
    )
    # Peer patterns at lx = ly = 0: A is shared down a column of the cluster (stride mc_m), B
    # along a row.
    MC_A_PAT = (
        1 | ((1 << mc_m) if mc_n > 1 else 0) | (((1 << (2 * mc_m)) | (1 << (3 * mc_m))) if mc_n > 2 else 0)
    )
    MC_B_PAT = (1 << mc_m) - 1

    if tile_k % WMMA_K or warp_tile_m % WMMA_M or warp_tile_n % WMMA_N:
        raise ValueError(f"tile ({tile_m},{tile_n},{tile_k}) / warps ({m_warp},{n_warp}) not WMMA-aligned")
    if K_WS < 2:
        raise ValueError(f"tile_k={tile_k} needs at least 2 WMMA K-steps")
    if num_waves < 2:
        raise ValueError("need >= 2 waves so the two TDM jobs land on different waves")
    if num_buffers < 2:
        raise ValueError("num_buffers must be >= 2")
    if split_bar not in (0, 1):
        raise ValueError(
            f"split_bar must be 0 or 1 by the time it reaches the launcher, got {split_bar}; "
            f"-1 (auto) is resolved by the entry point via _auto_split_bar()"
        )
    if split_bar and frag_pipeline == 2:
        raise ValueError("split_bar is not supported with frag_pipeline=2")
    if lds_cosched not in (0, 1, 2):
        raise ValueError(f"lds_cosched must be 0, 1 or 2 on the variable-K path, got {lds_cosched}")
    if not _vk_lds_cosched_ok(lds_cosched, wmma_m_rep, wmma_n_rep, frag_pipeline):
        raise ValueError(
            f"lds_cosched={lds_cosched} needs frag_pipeline=1 and, from level 2, fewer fragment reads per "
            f"sub-step ({2 * (wmma_m_rep + wmma_n_rep)}) than matrix ops ({n_acc}); "
            f"got frag_pipeline={frag_pipeline}"
        )
    if head_pipe and (lds_cosched != 2 or not split_bar or issue_first or k_tiles_const):
        raise ValueError(
            f"head_pipe={head_pipe} needs lds_cosched=2, split_bar=1, issue_first=0 and k_tiles_const=0"
        )
    if head_pipe < 0 or not _head_pipe_fits(head_pipe, wmma_m_rep, wmma_n_rep):
        raise ValueError(f"head_pipe={head_pipe} leaves too few deferred matrix ops for the head reads")
    if (hp_burst or hp_opaque) and not head_pipe:
        raise ValueError("hp_burst / hp_opaque need head_pipe")
    if tdm_deal not in (0, 1, 3):
        raise ValueError(f"tdm_deal must be 0, 1 or 3 (bit 1 places the branch-free issue), got {tdm_deal}")
    if tdm_deal and (num_waves % 2 or tile_k % (num_waves // 2) or tile_m != tile_n):
        raise ValueError(
            f"tdm_deal needs an even wave count whose half divides tile_k and tile_m == tile_n, got "
            f"{num_waves} waves, tile ({tile_m},{tile_n},{tile_k})"
        )
    if (tdm_deal & 2) and (not head_pipe or hp_burst):
        raise ValueError("tdm_deal bit 1 needs head_pipe with hp_burst=0")
    _check_tdm_cache(tdm_load_cache, _TDM_TH_LOAD, "tdm_load_cache")
    _check_tdm_cache(tdm_store_cache, _TDM_TH_STORE, "tdm_store_cache")

    if lds_pad <= 0 or lds_pad % 16:
        raise ValueError(f"lds_pad must be a positive multiple of 16, got {lds_pad}")
    LDS_PAD = lds_pad
    LDS_A_ROW = tile_m * EB + LDS_PAD
    LDS_B_ROW = tile_n * EB + LDS_PAD
    STAGE_A = ((tile_k * LDS_A_ROW + 15) // 16) * 16
    STAGE_B = ((tile_k * LDS_B_ROW + 15) // 16) * 16
    PITCH = ((STAGE_A + STAGE_B + 1023) // 1024) * 1024
    elem_cls = fx.Float16 if is_f16 else fx.BFloat16
    C_ROW_E = tile_n + C_PAD_E
    C_STORE_B = ((tile_m * C_ROW_E * EB + 127) // 128) * 128
    ARENA_B = max(num_buffers * PITCH, C_STORE_B)
    # The next tile's k-tile 0 is prefetched into the first buffer past the C staging, which covers
    # C_PITCHES buffers from the arena base.
    C_PITCHES = -(-C_STORE_B // PITCH)
    PREFETCH_OK = bool(persist) and C_PITCHES < num_buffers
    # vk_seam bit 7: per-wave staging past the ring, WS_NSUB blocks of 16 rows; the pad keeps both the
    # fragment-layout writes and the row-major reads at two LDS cycles per 128-bit access.
    WS_NSUB = 3 if (vk_seam & (256 | 65536)) else 2
    WS_RB = warp_tile_n * EB if (vk_seam & 65536) else (warp_tile_n + C_PAD_E) * EB
    WS_SUB = WMMA_M * WS_RB
    WS_WAVE = WS_NSUB * WS_SUB
    ARENA_TOT = (ARENA_B + num_waves * WS_WAVE) if (vk_seam & 128) else ARENA_B
    if ARENA_TOT > _GFX1250_LDS_BYTES:
        raise ValueError(f"LDS arena {ARENA_TOT} B exceeds the gfx1250 budget {_GFX1250_LDS_BYTES} B")
    _check_smem(ARENA_TOT, str(_get_arch()))
    if vk_ovl < 0 or vk_ovl > 7 or vk_ovl == 2 or vk_ovl == 6:
        raise ValueError(f"vk_ovl must be a bitfield of 1, 2 (needs 1) and 4, got {vk_ovl}")
    if vk_ovl and not (PREFETCH_OK and C_PITCHES + 2 <= num_buffers):
        raise ValueError(
            f"vk_ovl={vk_ovl} needs persist and two ring slots past the C staging "
            f"(C_PITCHES={C_PITCHES}, num_buffers={num_buffers})"
        )
    if (vk_ovl & 2) and (not head_pipe or num_buffers != 4 or C_PITCHES != 2 or MC > 1 and mc_sync):
        raise ValueError("vk_ovl bit 1 needs head_pipe, num_buffers=4, C_PITCHES=2 and mc_sync=0")
    if vk_seam < 0 or vk_seam & ~(31 | 0xFFFF80):
        raise ValueError(f"vk_seam must be a bitfield of 1, 2, 4, 8, 16 and 128 .. 8388608, got {vk_seam}")
    if (vk_seam & 0xF00000) and (vk_seam & 0x7C700):
        raise ValueError("vk_seam bits 20 - 23 exclude bits 8, 9, 10 and 14 - 18")
    if (vk_seam & 12582912) and not (vk_seam & 2048):
        raise ValueError("vk_seam bits 22 / 23 need bit 11")
    if (vk_seam & 1048576) and not (vk_seam & 16):
        raise ValueError("vk_seam bit 20 needs bit 4")
    if (vk_seam & 2097152) and ((vk_seam & (128 | 1048576)) != (128 | 1048576) or tdm_deal != 3):
        raise ValueError("vk_seam bit 21 needs bits 7 and 20 and tdm_deal=3")
    if (vk_seam & 131072) and not (vk_seam & 2048):
        raise ValueError("vk_seam bit 17 needs bit 11")
    if (vk_seam & 262144) and not (vk_seam & 2048):
        raise ValueError("vk_seam bit 18 needs bit 11")
    if (vk_seam & 65536) and (vk_seam & (2048 | 8192)) != (2048 | 8192):
        raise ValueError("vk_seam bit 16 needs bits 11 and 13")
    if (vk_seam & 32768) and (not (vk_seam & 1) or epi_chunk % 2 or (vk_seam & (128 | 512 | 16384))):
        raise ValueError(
            "vk_seam bit 15 (diagnostic) needs bit 0 and an even epi_chunk, excludes bits 7, 9 and 14"
        )
    if (vk_seam & 16384) and (
        not (vk_seam & 1)
        or not (vk_ovl & 2)
        or not head_pipe
        or epi_chunk < 2
        or epi_chunk % 2
        or (tile_m // 2) * C_ROW_E * EB > PITCH
        or PITCH + (tile_m // 2) * C_ROW_E * EB > C_PITCHES * PITCH
        or (vk_seam & (128 | 512))
    ):
        raise ValueError(
            "vk_seam bit 14 needs bit 0, vk_ovl bit 1, head_pipe, an even epi_chunk > 1 and half the C staging "
            "within one ring slot, and excludes bits 7 and 9"
        )
    if (vk_seam & 8192) and not (vk_seam & 2048):
        raise ValueError("vk_seam bit 13 needs bit 11")
    if (vk_seam & 4096) and not (MC > 1 and mc_tile_sync and persist):
        raise ValueError("vk_seam bit 12 needs a cluster with mc_tile_sync and persist")
    if (vk_seam & 2048) and (vk_seam & (128 | 256)) != 128:
        raise ValueError("vk_seam bit 11 needs bit 7 without bit 8")
    if (vk_seam & 128) and ((vk_seam & 17) != 17 or vk_ovl != 7 or warp_tile_n * EB != 256):
        raise ValueError("vk_seam bit 7 needs bits 0 and 4, vk_ovl=7 and 256 B wave row segments")
    if (vk_seam & 256) and not (vk_seam & 128):
        raise ValueError("vk_seam bit 8 needs bit 7")
    if (vk_seam & 512) and (
        not (vk_seam & 1) or not (vk_ovl & 2) or (vk_seam & 128) or warp_tile_n * EB != 256
    ):
        raise ValueError(
            "vk_seam bit 9 needs bit 0 and vk_ovl bit 1, excludes bit 7, and 256 B wave row segments"
        )
    if (vk_seam & 1024) and not (vk_seam & 512):
        raise ValueError("vk_seam bit 10 needs bit 9")
    if vk_stagger and (not persist or vk_stagger < 0 or vk_stagger >= 4096):
        raise ValueError(f"vk_stagger={vk_stagger} needs persist and must be < 4096")
    if (vk_seam & 16) and not (head_pipe and num_buffers == 4 and (vk_ovl & 5) == 5):
        raise ValueError("vk_seam bit 4 needs head_pipe, num_buffers=4 and vk_ovl bits 0 and 2")
    if vk_seam and not persist:
        raise ValueError(f"vk_seam={vk_seam} needs persist")
    if (vk_seam & 1) and (not (head_pipe or split_bar) or epi_chunk < 2):
        raise ValueError(
            "vk_seam bit 0 needs a deferred last sub-step (head_pipe or split_bar) and epi_chunk > 1"
        )
    if (vk_seam & 8) and not (head_pipe and (vk_ovl & 2)):
        raise ValueError("vk_seam bit 3 needs head_pipe and vk_ovl bit 1")
    # k-tiles the epilogue prefetches for the next tile, and TDM ops one wave issues for the C store.
    PRE_KT = 2 if vk_ovl else 1
    EPI_OPS = (epi_chunk * m_warp) if epi_chunk > 1 else 1
    if vk_seam & 32768:
        EPI_OPS //= 2
    if accum not in (0, 1, 2, 5, 6):
        raise ValueError(f"accum must be 0, 1, 2, 5 or 6, got {accum}")
    ACC_IMPL = accum & 3  # the way C takes under `accum`: 1 = LDS and TDM, 2 = registers
    C_LOAD = bool(accum) and not (accum & 4)  # the old C is read and added
    # The k-loop knobs (head_pipe, tdm_deal, the cluster) leave the old C alone: its early load is issued at the
    # last k-tile's head, past the last in-loop fence, by a plain TDM load. Under `persist` a 16-bit C through LDS
    # sits in the C staging slots, clear of the next tile's prefetch (C_PERSIST below), and its TDM stores read them
    # as the overwrite's do, so vk_ovl's seam carries over; vk_seam bits 0, 4 and 7 up and the chunked epilogue are
    # not built for it.
    if accum and (out_ldc or epi_chunk != 1 or issue_first or (vk_seam & ~14)):
        raise ValueError(
            "accum needs out_ldc=0, epi_chunk=1, issue_first=0 and vk_seam within bits 1, 2 and 3"
        )
    if accum_c16 not in (0, 1, 2) or (accum_c16 and not accum):
        raise ValueError(f"accum_c16 must be 0, or 1 or 2 with accum, got {accum_c16}")
    if accum_c16 and not C_LOAD:
        raise ValueError(
            "accum 5 / 6 store an fp32 C; the first write of a 16-bit C is the overwrite (accum 0)"
        )
    if accum and persist and not (accum == 1 and accum_c16):
        raise ValueError("persist with accum needs a 16-bit C through LDS (accum 1, accum_c16)")
    CEB = EB if accum_c16 else 4  # bytes per element of C under `accum`
    # accum 1: a half is C_HALF rows of the old C, padded like the stage rows; each fits one ring buffer, and
    # the two warp rows split the tile along the same line, so a wave reads, adds and stages within one half.
    C_LDS_ROW = tile_n * CEB + LDS_PAD
    C_HALF = tile_m // 2
    C_WHOLE = bool(accum_c16) and tile_m * C_LDS_ROW <= PITCH
    C_ROWS = tile_m if C_WHOLE else C_HALF  # rows of the old C per TDM load and store
    # A 16-bit C in two halves with three buffers or more: past the fence ahead of the last k-tile two buffers are
    # free, so both halves come in during that k-tile, and none is left to load after the k-loop.
    C_BOTH_EARLY = bool(accum_c16) and accum == 1 and not C_WHOLE and num_buffers >= 3 and not persist
    if ACC_IMPL == 1 and not C_WHOLE and (m_warp != 2 or C_HALF * C_LDS_ROW > PITCH):
        raise ValueError(
            f"accum={accum} needs m_warp=2 and half the C tile ({C_HALF * C_LDS_ROW} B) within one ring buffer "
            f"({PITCH} B)"
        )
    # Under `persist` part p of the old C (the whole tile, or half p) sits in ring slot p, inside the C staging
    # region that BUF_SHIFT keeps clear of the next tile's prefetch. A part comes in at the last k-tile's head
    # unless that k-tile reads its slot (K_TILES % num_buffers decides, uniform per tile), else past the entry
    # fence, ahead of the prefetch.
    C_PERSIST = bool(accum == 1 and persist)
    C_NS = 1 if C_WHOLE else 2
    if C_PERSIST and (C_NS > C_PITCHES or not PREFETCH_OK):
        raise ValueError(
            f"persist with accum needs the old C's {C_NS} ring slot(s) within the C staging ({C_PITCHES}) and a "
            f"slot past it for the next tile's prefetch ({num_buffers} buffers)"
        )
    if C_PERSIST:
        EPI_OPS = C_NS  # a TDM store per part of the old C, one op on every wave

    @flyc.kernel(name="kernel_grouped_bf16_variable_k_gfx1250", known_block_size=[block, 1, 1])
    def kernel_grouped_variable_k(
        arg_c: fx.Pointer,
        arg_a: fx.Pointer,
        arg_b: fx.Pointer,
        arg_etab: fx.Pointer,
        i32_n: fx.Int32,
        i32_k: fx.Int32,
    ):
        if const_expr(wmma_b2b):
            rocdl.disable_xdl_arb_stall()
        ldn_b = fx.Int64(i32_n) * EB
        ldk_b = fx.Int64(i32_k) * EB
        ldc64 = fx.Int64(out_ldc) if const_expr(out_ldc) else fx.Int64(i32_k)

        tid = fx.Int32(fx.thread_idx.x)
        wave = rocdl.readfirstlane(T.i32, tid // WAVE)
        lane = tid % WAVE
        lane16 = lane % 16
        kgrp = lane // 16
        l8 = lane % 8
        hi8 = lane16 // 8
        wave_m = (wave % m_warp) if const_expr(wave_grid) else (wave // n_warp)
        wave_n = (wave // m_warp) if const_expr(wave_grid) else (wave % n_warp)

        pid = fx.Int32(fx.block_idx.x)
        mc_lx = mc_ly = mc_a_pat = mc_b_pat = None
        if const_expr(MC > 1):
            mc_cid = pid // fx.Int32(MC)
            mc_lid = pid - mc_cid * fx.Int32(MC)
            if const_expr(mc_m > 1):
                mc_lx = mc_lid % fx.Int32(mc_m)
            if const_expr(mc_n > 1):
                mc_ly = mc_lid // fx.Int32(mc_m)
            # The peers (self included) that issue the same A / B load; the hardware's flat id in
            # the cluster is lx + ly * mc_m. Masks are workgroup-uniform and symmetric: every peer
            # a mask names computes the same mask, so each multicast load has exactly one matching
            # load per peer.
            if const_expr(mc_n > 1):
                mc_a_pat = fx.Int32(MC_A_PAT)
                if const_expr(mc_m > 1):
                    mc_a_pat = mc_a_pat << mc_lx
            if const_expr(mc_m > 1):
                mc_b_pat = fx.Int32(MC_B_PAT)
                if const_expr(mc_n > 1):
                    mc_b_pat = mc_b_pat << (fx.Int32(mc_m) * mc_ly)

        dl_pat = None
        if const_expr(tdm_deal):
            # Per-wave descriptor constants, as integer arithmetic on the 0/1 operand index: a
            # loop-invariant compare would be carried into the loop as a lane mask.
            DL_PARTS = num_waves // 2
            DL_ROWS = tile_k // DL_PARTS
            dl_b = wave // fx.Int32(DL_PARTS)
            dl_part = wave - dl_b * fx.Int32(DL_PARTS)
            dl_rows = dl_part * fx.Int32(DL_ROWS)
            dl_b64 = fx.Int64(dl_b)
            dl_ld = ldn_b + dl_b64 * (ldk_b - ldn_b)
            dl_ga = fx.Int64(fx.ptrtoint(fx.recast_iter(fx.Int8, arg_a)))
            dl_gb = fx.Int64(fx.ptrtoint(fx.recast_iter(fx.Int8, arg_b)))
            dl_gbase = dl_ga + dl_b64 * (dl_gb - dl_ga)
            dl_lds = dl_b * fx.Int32(STAGE_A) + dl_part * fx.Int32(DL_ROWS * LDS_A_ROW)
            DL_GPTR = fx.PointerType.get(
                elem_ty=fx.Int8.ir_type, address_space=fx.AddressSpace.Global, alignment=16
            )
            if const_expr(MC > 1):
                pa_ = mc_a_pat if const_expr(mc_a_pat is not None) else fx.Int32(0)
                pb_ = mc_b_pat if const_expr(mc_b_pat is not None) else fx.Int32(0)
                dl_pat = pa_ + dl_b * (pb_ - pa_)

        band_skewed = sel_c = sel_t = lpt_words = None
        if const_expr(xcd_band_skew or skew_lpt):
            # Max and sum of the experts' row counts: lane i reads experts i, i + 32, ...; readlane gathers them.
            et_s = _i32_table(arg_etab)
            zero_s = lane * fx.Int32(0)
            l_max = zero_s
            l_sum = zero_s
            rows_s = []
            for j_s in range_constexpr((G + WAVE - 1) // WAVE):
                e_s = lane + fx.Int32(j_s * WAVE)
                in_s = e_s < fx.Int32(G)
                v_s = et_s[in_s.select(e_s, fx.Int32(G - 1)) * fx.Int32(2) + fx.Int32(1)]
                v_s = in_s.select(v_s, zero_s)
                rows_s.append(v_s)
                l_max = (v_s > l_max).select(v_s, l_max)
                l_sum = l_sum + v_s
            s_max = fx.Int32(rocdl.readlane(T.i32, l_max, fx.Int32(0)))
            s_sum = fx.Int32(rocdl.readlane(T.i32, l_sum, fx.Int32(0)))
            for i_s in range_constexpr(1, WAVE):
                v_m = fx.Int32(rocdl.readlane(T.i32, l_max, fx.Int32(i_s)))
                s_max = (v_m > s_max).select(v_m, s_max)
                s_sum = s_sum + fx.Int32(rocdl.readlane(T.i32, l_sum, fx.Int32(i_s)))
            band_skewed = fx.Int64(s_max) * fx.Int64(4 * G) > fx.Int64(s_sum) * fx.Int64(5)
            if const_expr(gate_plan is not None):
                # The narrow band also has to pay for itself on the walk, not only on the rows: the
                # k-tiles of the busiest walk slot under each band, from the same expert table, with the
                # narrow band taken only where it takes at least VK_BAND_GAIN_NUM / VK_BAND_GAIN_DEN of
                # them off. The rows are capped so that a slot's k-tiles stay inside Int32; past the cap
                # the heaviest experts weigh the same, which can only make the imbalance look smaller.
                if const_expr(k_tiles_const):
                    kt_l = [zero_s + fx.Int32(max(k_tiles_const, GATE_KT_MIN)) for _ in rows_s]
                else:
                    kt_l = []
                    for v_k in rows_s:
                        v_c = (v_k > fx.Int32(GATE_RMAX)).select(fx.Int32(GATE_RMAX), v_k)
                        k_k = (v_c + fx.Int32(tile_k - 1)) // fx.Int32(tile_k)
                        kt_l.append((k_k < fx.Int32(GATE_KT_MIN)).select(fx.Int32(GATE_KT_MIN), k_k))
                gate_w, gate_n = _vk_band_gate_loads(gate_plan, kt_l, lane)
                band_skewed = _vk_band_skewed(band_skewed, gate_w, gate_n, VK_BAND_GAIN_NUM, VK_BAND_GAIN_DEN)

            def _band_consts(total, mc):
                # Power-of-two bands: the remap's span, last whole span and band shift, picked once per launch.
                bw, bn = xcd_band // mc, xcd_band_skew // mc
                if const_expr(not (_pow2(bw) and _pow2(bn) and _pow2(num_xcd))):
                    return None
                sw, sn = bw * num_xcd, bn * num_xcd
                return (
                    band_skewed.select(fx.Int32(total // sn * sn), fx.Int32(total // sw * sw)),
                    band_skewed.select(fx.Int32(sn - 1), fx.Int32(sw - 1)),
                    band_skewed.select(fx.Int32(bn.bit_length() - 1), fx.Int32(bw.bit_length() - 1)),
                )

            sel_c = _band_consts(C_TOTAL, MC) if const_expr(MC > 1) else None
            sel_t = _band_consts(TOTAL_TILES, 1)

        if const_expr(skew_lpt and LPT_P > 1):
            # lpt_rank[c]: rank of expert lane + 32 c by rows, descending, ties by index (lanes past G rank G).
            lpt_rank = [zero_s for _ in rows_s]
            for lpt_j in range_constexpr(G):
                lpt_vj = fx.Int32(rocdl.readlane(T.i32, rows_s[lpt_j // WAVE], fx.Int32(lpt_j % WAVE)))
                for lpt_c in range_constexpr(len(rows_s)):
                    lpt_vc = rows_s[lpt_c]
                    lpt_me = lane + fx.Int32(lpt_c * WAVE)
                    lpt_ahead = (lpt_vj > lpt_vc) | ((lpt_vj == lpt_vc) & (lpt_me > fx.Int32(lpt_j)))
                    lpt_rank[lpt_c] = lpt_rank[lpt_c] + lpt_ahead.select(fx.Int32(1), zero_s)
            # k-tiles per expert, capped so that a class sum stays below 2^20.
            LPT_RMAX = ((1 << 15) - 1) * tile_k
            lpt_rows = [(rv > fx.Int32(LPT_RMAX)).select(fx.Int32(LPT_RMAX), rv) for rv in rows_s]
            lpt_kt = [(rv + fx.Int32(tile_k - 1)) // fx.Int32(tile_k) for rv in lpt_rows]
            lpt_perm = [lane + fx.Int32(ci * WAVE) for ci in range_constexpr(len(rows_s))]
            lpt_keys = [fx.Int32(qi) for qi in range_constexpr(LPT_P)]
            # The expert of slot 4 w + j sits in byte j of word w, so the walk looks it up with scalar ops only.
            lpt_words = [
                fx.Int32(sum((4 * wi + j) << (8 * j) for j in range(4) if 4 * wi + j < G))
                for wi in range_constexpr(-(-G // 4))
            ]
            if band_skewed:
                for lpt_r in range(G):
                    lp_hit = [fx.Int32(rocdl.ballot(T.i32, rk_l == lpt_r)) for rk_l in lpt_rank]
                    lp_g = fx.Int32(fx.cttz(lp_hit[0]))
                    if const_expr(len(rows_s) == 1):
                        lp_k = fx.Int32(rocdl.readlane(T.i32, lpt_kt[0], lp_g))
                    else:
                        # A chunk without the rank has an empty ballot, whose cttz (32) is no lane.
                        lp_k = fx.Int32(rocdl.readlane(T.i32, lpt_kt[0], lp_g & fx.Int32(WAVE - 1)))
                    for lp_c in range_constexpr(1, len(rows_s)):
                        lp_l = fx.Int32(fx.cttz(lp_hit[lp_c]))
                        lp_in = lp_hit[lp_c] != fx.Int32(0)
                        lp_kc = fx.Int32(rocdl.readlane(T.i32, lpt_kt[lp_c], lp_l & fx.Int32(WAVE - 1)))
                        lp_k = lp_in.select(lp_kc, lp_k)
                        lp_g = lp_in.select(lp_l + fx.Int32(lp_c * WAVE), lp_g)
                    lp_m = lpt_keys[0]
                    for lp_q in range_constexpr(1, LPT_P):
                        lp_m = (lpt_keys[lp_q] < lp_m).select(lpt_keys[lp_q], lp_m)
                    lp_n = (lp_m >> fx.Int32(5)) & fx.Int32(31)
                    lp_slot = (lp_m & fx.Int32(31)) + lp_n * fx.Int32(LPT_P)
                    lp_new = (lp_n == fx.Int32(G // LPT_P - 1)).select(
                        fx.Int32(0x7FFFFFFF), lp_m + (lp_k << fx.Int32(10)) + fx.Int32(32)
                    )
                    lpt_keys = [(kq_l == lp_m).select(lp_new, kq_l) for kq_l in lpt_keys]
                    lpt_perm = [
                        (lane + fx.Int32(cp_l * WAVE) == lp_slot).select(lp_g, pp_l)
                        for cp_l, pp_l in enumerate(lpt_perm)
                    ]
                lpt_words = []
                for lpt_w in range_constexpr(-(-G // 4)):
                    lp_word = fx.Int32(0)
                    for lpt_b in range_constexpr(min(4, G - 4 * lpt_w)):
                        lpt_s = 4 * lpt_w + lpt_b
                        lp_src = lpt_perm[lpt_s // WAVE]
                        lp_e = fx.Int32(rocdl.readlane(T.i32, lp_src, fx.Int32(lpt_s % WAVE)))
                        lp_word = lp_word | (lp_e << fx.Int32(8 * lpt_b))
                    lpt_words.append(lp_word)

        def _expert(slot):
            if const_expr(lpt_words is None):
                return slot
            s_e = fx.Int32(slot)
            w_e = s_e >> fx.Int32(2)
            word_e = lpt_words[0]
            for i_e in range_constexpr(1, len(lpt_words)):
                word_e = (w_e == fx.Int32(i_e)).select(lpt_words[i_e], word_e)
            g_e = (word_e >> ((s_e & fx.Int32(3)) << fx.Int32(3))) & fx.Int32(255)
            # Opaque to known-bits: with the index known below 256 the table read takes a VGPR scaled offset,
            # whose VGPR the next matrix op then has to wait for behind the C stores in flight.
            i32 = ir.IntegerType.get_signless(32)
            return fx.Int32(
                _llvm.inline_asm(i32, [_raw(g_e)], "s_mov_b32 $0, $1", "=s,s", has_side_effects=False)
            )

        def _remap(raw, total, mc):
            sel = (sel_c if const_expr(mc > 1) else sel_t) if const_expr(xcd_band_skew) else None
            if const_expr(sel is not None):
                # `_xcd_band_remap` with the picked constants: s * span + (r % num_xcd) * band + r // num_xcd.
                nf, mask, lb = sel
                r = raw & mask
                moved = (
                    raw - r + ((r & fx.Int32(num_xcd - 1)) << lb) + (r >> fx.Int32(num_xcd.bit_length() - 1))
                )
                return (raw < nf).select(moved, raw)
            t = _xcd_band_remap(raw, total, num_xcd, xcd_band // mc)
            if const_expr(xcd_band_skew):
                t = band_skewed.select(_xcd_band_remap(raw, total, num_xcd, xcd_band_skew // mc), t)
            return t

        def _cluster_tile(c_raw):
            ct = _remap(c_raw, C_TOTAL, MC)
            g = _expert(rocdl.readfirstlane(T.i32, ct // fx.Int32(C_PER_EXPERT)))
            lc = ct % fx.Int32(C_PER_EXPERT)
            mp, kp = _group_m_tile_decode(lc, N_BLOCKS_N // mc_m, N_BLOCKS_K // mc_n, group_m // mc_m)
            bn = (mp * fx.Int32(mc_m) + mc_lx) if const_expr(mc_m > 1) else mp
            bk = (kp * fx.Int32(mc_n) + mc_ly) if const_expr(mc_n > 1) else kp
            return g, bn, bk

        def _tile_dec(tile_raw):
            if const_expr(MC > 1):
                return _cluster_tile(tile_raw)
            tile = _remap(tile_raw, TOTAL_TILES, 1)
            g = _expert(rocdl.readfirstlane(T.i32, tile // fx.Int32(TILES_PER_EXPERT)))
            bn, bk = _group_m_tile_decode(tile % fx.Int32(TILES_PER_EXPERT), N_BLOCKS_N, N_BLOCKS_K, group_m)
            return g, bn, bk

        def _one_output_tile(tile_raw, carry=None):
            if const_expr(carry is not None):
                # This tile's decode, done by the previous tile's `_next_dec()` (vk_seam bit 1):
                # (g, blk_n_idx, blk_k_idx, m_start, m_len).
                cv = carry.load()
                g_idx = rocdl.readfirstlane(T.i32, cv[0])
                blk_n_idx = rocdl.readfirstlane(T.i32, cv[1])
                blk_k_idx = rocdl.readfirstlane(T.i32, cv[2])
            elif const_expr(MC > 1):
                # `tile_raw` counts whole clusters.
                g_idx, blk_n_idx, blk_k_idx = _cluster_tile(tile_raw)
            else:
                tile = _remap(tile_raw, TOTAL_TILES, 1)
                g_idx = _expert(rocdl.readfirstlane(T.i32, tile // fx.Int32(TILES_PER_EXPERT)))
                local = tile % fx.Int32(TILES_PER_EXPERT)
                blk_n_idx, blk_k_idx = _group_m_tile_decode(local, N_BLOCKS_N, N_BLOCKS_K, group_m)

            # (m_start, m_len) per expert. m_len is the *valid* token count, which is
            # `masked_k[g]` when the caller passed one -- the padded tail between m_start+m_len
            # and the next expert's m_start is then never addressed.
            et = _i32_table(arg_etab)
            if const_expr(carry is not None):
                m_start = rocdl.readfirstlane(T.i32, cv[3])
                m_len = rocdl.readfirstlane(T.i32, cv[4])
            else:
                e = g_idx * fx.Int32(2)
                m_start = rocdl.readfirstlane(T.i32, et[e])
                m_len = rocdl.readfirstlane(T.i32, et[e + fx.Int32(1)])

            blk_n = blk_n_idx * tile_m
            blk_k = blk_k_idx * tile_n
            n_valid = i32_n - blk_n
            k_valid = i32_k - blk_k

            # CORRECTNESS: back the *read* descriptors off so their window never leaves the row.
            # A descriptor claims tile_m*EB bytes per row but a short last block has only
            # n_valid*EB valid, and the extents are not symmetric: a dim-0 extent bounds
            # addressing, a dim-1 extent bounds addressing on a STORE, but a dim-1 extent on a
            # LOAD clamps the DATA only -- an over-claimed load walks off the allocation and
            # faults the device.
            blk_n_eff = (blk_n > (i32_n - fx.Int32(tile_m))).select(i32_n - fx.Int32(tile_m), blk_n)
            blk_k_eff = (blk_k > (i32_k - fx.Int32(tile_n))).select(i32_k - fx.Int32(tile_n), blk_k)
            n_back = blk_n - blk_n_eff
            k_back = blk_k - blk_k_eff

            def _next_dec():
                # The index is CLAMPED rather than guarded, because `tile_raw + PERSIST` on the
                # last tile decodes an expert past the table.
                if const_expr(MC > 1):
                    # Same clamp for every peer, so the (never consumed) last prefetch still pairs.
                    nxt_raw = tile_raw + fx.Int32(C_STEP)
                    nxt_raw = (nxt_raw > fx.Int32(C_TOTAL - 1)).select(fx.Int32(C_TOTAL - 1), nxt_raw)
                    g2, bn2_idx, bk2_idx = _cluster_tile(nxt_raw)
                else:
                    nxt_raw = tile_raw + fx.Int32(PERSIST)
                    nxt_raw = (nxt_raw > fx.Int32(TOTAL_TILES - 1)).select(fx.Int32(TOTAL_TILES - 1), nxt_raw)
                    nxt = _remap(nxt_raw, TOTAL_TILES, 1)
                    g2 = _expert(rocdl.readfirstlane(T.i32, nxt // fx.Int32(TILES_PER_EXPERT)))
                    l2 = nxt % fx.Int32(TILES_PER_EXPERT)
                    bn2_idx, bk2_idx = _group_m_tile_decode(l2, N_BLOCKS_N, N_BLOCKS_K, group_m)
                e2 = g2 * fx.Int32(2)
                if const_expr(vk_seam & 4):
                    # Made uniform by the epilogue that consumes them.
                    ms2 = et[e2]
                    ml2 = et[e2 + fx.Int32(1)]
                else:
                    ms2 = rocdl.readfirstlane(T.i32, et[e2])
                    ml2 = rocdl.readfirstlane(T.i32, et[e2 + fx.Int32(1)])
                bn2 = bn2_idx * tile_m
                bk2 = bk2_idx * tile_n
                bne2 = (bn2 > (i32_n - fx.Int32(tile_m))).select(i32_n - fx.Int32(tile_m), bn2)
                bke2 = (bk2 > (i32_k - fx.Int32(tile_n))).select(i32_k - fx.Int32(tile_n), bk2)
                return ms2, ml2, bne2, bke2, g2, bn2_idx, bk2_idx

            # vk_seam bit 2 computes it after the tile's prologue barriers instead, which would
            # otherwise wait for its table read.
            nxt_dec = _next_dec() if const_expr(PREFETCH_OK and (vk_ovl & 4) and not (vk_seam & 4)) else None

            arena = fx.SharedAllocator(static=False)
            arena.allocate(ARENA_TOT)
            base_ptr = arena.base_ptr

            def _bidx(p):
                return fx.Int64(fx.ptrtoint(p))

            def _buf_ptr(s):
                return fx.add_offset(base_ptr, s * PITCH)

            # Identity when `persist == 0`; otherwise a CONSTANT +1, so every tile starts its
            # k-loop at buffer 1 and the epilogue's C staging -- always at the arena base,
            # inside buffer 0 -- is never the target of a cross-tile prefetch. It must be a
            # constant and not an alternation, or every other tile's prefetch lands in the
            # staging it is supposed to avoid.
            BUF_SHIFT = (C_PITCHES % num_buffers) if persist else 0

            def _slot(kt):
                return ((kt + BUF_SHIFT) % num_buffers) if BUF_SHIFT else (kt % num_buffers)

            def _gv(base, off, shape, stride):
                return fx.Tensor(fx.make_view(fx.add_offset(base, off), fx.make_layout(shape, stride)))

            def _lv(ptr, shape, stride):
                return fx.Tensor(fx.make_view(ptr, fx.make_layout(shape, stride)))

            def _tdm(gt, rows, cols_b, stride, pad_interval, mask=None):
                atom = fx.rocdl.make_tdm_atom(
                    gt,
                    [rows, cols_b],
                    strides=[stride, None],
                    num_warps=1,
                    pad_interval=pad_interval,
                    pad_amount=LDS_PAD,
                    cache_modifier=tdm_load_cache,
                    early_timeout=True if const_expr(mask is None) else bool(mc_early),
                )
                if const_expr(mask is not None):
                    atom = fx.atom_set_value(atom, "workgroup_mask", mask)
                return atom

            def _mc_mask(pat, rem):
                # Peers share the expert, hence `rem`: an empty window is a plain load on all of them.
                return None if const_expr(pat is None) else (rem > fx.Int32(0)).select(pat, fx.Int32(0))

            gA_base = fx.recast_iter(fx.Int8, arg_a)
            gB_base = fx.recast_iter(fx.Int8, arg_b)
            gC_base = fx.recast_iter(fx.PointerType.get(elem_cls.ir_type, arg_c.address_space), arg_c)

            def _c_sum(acc, old):
                # What `accum` stores for a fragment: the fp32 sum, or (`accum_c16`) the sum rounded once.
                if const_expr(not accum_c16):
                    return acc + old
                if const_expr(accum_c16 == 2):
                    acc = acc.to(elem_cls).to(fx.Float32)
                return (acc + old.to(fx.Float32)).to(elem_cls)

            if const_expr(ACC_IMPL == 1):
                gC8_base = fx.recast_iter(fx.Int8, arg_c)
                ldc_b4 = ldc64 * CEB

                def _c_half_off(hh):
                    return (
                        fx.Int64(g_idx) * fx.Int64(C_GRP_ELEMS)
                        + fx.Int64(blk_n + hh * C_HALF) * ldc64
                        + fx.Int64(blk_k)
                    ) * fx.Int64(CEB)

                def _c_load(dst, hh):
                    # Rows hh * C_HALF .. hh * C_HALF + C_ROWS of this tile's old C into LDS at `dst`, rows
                    # C_LDS_ROW apart. Whole tiles only (checked by the entry point), so the window lies inside
                    # the allocation. The last wave issues it past the last fence that counts operand loads, so
                    # its TENSORcnt holds these alone.
                    if wave == num_waves - 1:
                        gt = _gv(gC8_base, _c_half_off(hh), (C_ROWS, tile_n * CEB), (ldc_b4, 1))
                        atom = _tdm(gt, fx.Int32(C_ROWS), fx.Int32(tile_n * CEB), ldc_b4, tile_n * CEB)
                        fx.copy(atom, gt, _lv(dst, (C_ROWS, tile_n * CEB), (C_LDS_ROW, 1)))

                def _c_early(kt):
                    # During the last k-tile `kt`, into the buffer it does not read: k-tile kt - 1 is consumed by
                    # the fence ahead of it, and nothing is prefetched past the steady loop. With C_BOTH_EARLY the
                    # second half too, into the buffer of k-tile kt - 2 (three buffers) or kt - 3 (four).
                    # C_PERSIST: every part whose slot k-tile kt does not read.
                    def _go():
                        if const_expr(C_PERSIST):
                            c_last = _slot(kt)
                            for p in range_constexpr(C_NS):
                                if c_last != fx.Int32(p):
                                    _c_load(_buf_ptr(p), p)
                        else:
                            _c_load(_buf_ptr(_slot(kt + 1)), 0)
                            if const_expr(C_BOTH_EARLY):
                                _c_load(_buf_ptr(_slot(kt + 2)), 1)

                    return _go

            def _issue_dealt(pa, kt, ms, ml, bne, bke, col=None):
                ktk = fx.Int32(kt) * fx.Int32(tile_k)
                rem = (ml - dl_rows) - ktk
                rem = (rem < fx.Int32(0)).select(fx.Int32(0), rem)
                if const_expr(col is None):
                    # The tile decode divides in vector registers; read the column back so the
                    # descriptor is built in scalar registers.
                    col = rocdl.readfirstlane(T.i32, bne + dl_b * (bke - bne))
                off = fx.Int64(fx.Int32(ms) + dl_rows + ktk) * dl_ld + fx.Int64(col) * fx.Int64(EB)
                gt = fx.Tensor(
                    fx.make_view(
                        fx.inttoptr(DL_GPTR, dl_gbase + off),
                        fx.make_layout((DL_ROWS, tile_m * EB), (dl_ld, 1)),
                    )
                )
                atom = _tdm(gt, rem, fx.Int32(tile_m * EB), dl_ld, tile_m * EB, _mc_mask(dl_pat, rem))
                fx.copy(atom, gt, _lv(fx.add_offset(pa, dl_lds), (DL_ROWS, tile_m * EB), (LDS_A_ROW, 1)))

            dl_col = None
            if const_expr(tdm_deal):
                dl_col = rocdl.readfirstlane(T.i32, blk_n_eff + dl_b * (blk_k_eff - blk_n_eff))

            def issue(s, kt, dec=None):
                pa = _buf_ptr(s)
                ms, ml, bne, bke = dec if dec is not None else (m_start, m_len, blk_n_eff, blk_k_eff)
                if const_expr(tdm_deal):
                    _issue_dealt(pa, kt, ms, ml, bne, bke, dl_col if const_expr(dec is None) else None)
                else:
                    _issue_pair(pa, kt, ms, ml, bne, bke)

            def _issue_pair(pa, kt, ms, ml, bne, bke):
                m_off = fx.Int32(ms) + fx.Int32(kt) * fx.Int32(tile_k)
                rem = ml - fx.Int32(kt) * fx.Int32(tile_k)
                rem = (rem < fx.Int32(0)).select(fx.Int32(0), rem)
                m_off64 = fx.Int64(m_off)
                if wave == 0 % num_waves:
                    gt = _gv(
                        gA_base,
                        m_off64 * ldn_b + fx.Int64(bne) * fx.Int64(EB),
                        (tile_k, tile_m * EB),
                        (ldn_b, 1),
                    )
                    # Full width: the backed-off window is entirely valid columns, so there is
                    # nothing left for a dim-1 extent to clamp.
                    atom = _tdm(gt, rem, fx.Int32(tile_m * EB), ldn_b, tile_m * EB, _mc_mask(mc_a_pat, rem))
                    fx.copy(atom, gt, _lv(pa, (tile_k, tile_m * EB), (LDS_A_ROW, 1)))
                if wave == 1 % num_waves:
                    gt = _gv(
                        gB_base,
                        m_off64 * ldk_b + fx.Int64(bke) * fx.Int64(EB),
                        (tile_k, tile_n * EB),
                        (ldk_b, 1),
                    )
                    atom = _tdm(gt, rem, fx.Int32(tile_n * EB), ldk_b, tile_n * EB, _mc_mask(mc_b_pat, rem))
                    fx.copy(atom, gt, _lv(fx.add_offset(pa, STAGE_A), (tile_k, tile_n * EB), (LDS_B_ROW, 1)))

            wmb = wave_m * warp_tile_m
            wnb = wave_n * warp_tile_n

            a_lane = (l8 + kgrp * fx.Int32(8)) * fx.Int32(LDS_A_ROW) + (
                wmb + hi8 * fx.Int32(8) + n_back
            ) * fx.Int32(EB)
            b_lane = (
                (l8 + kgrp * fx.Int32(8)) * fx.Int32(LDS_B_ROW)
                + (wnb + hi8 * fx.Int32(8) + k_back) * fx.Int32(EB)
                + fx.Int32(STAGE_A)
            )
            vec8 = ir.VectorType.get([8], elem_cls.ir_type)
            _PTR3 = ir.Type.parse("!llvm.ptr<3>")

            def _tr(addr, const_off):
                ptr_val = _llvm.inttoptr(_PTR3, _raw(addr + fx.Int32(const_off)))
                return Vec(_rocdl.ds_load_tr16_b128(vec8, ptr_val))

            def _frag(addr, row_stride, k_row_off, col_off):
                base = k_row_off * row_stride + col_off
                v0 = _tr(addr, base)
                v1 = _tr(addr, base + 16 * row_stride)
                return v0.shuffle(v1, list(range(16))).bitcast(fx.Int32)

            wmma_atom = fx.make_mma_atom(fx.rocdl.WMMA(WMMA_M, WMMA_N, WMMA_K, elem_cls, fx.Float32))
            c_frags = [fx.make_rmem_tensor(8, fx.Float32) for _ in range_constexpr(n_acc)]
            for cf in c_frags:
                cf.store(Vec.filled(8, 0.0, fx.Float32))

            def _rmem(n, v):
                t = fx.make_rmem_tensor(n, fx.Int32)
                t.store(v)
                return t

            DS_A = DS_B = 2
            KS_DS = wmma_m_rep * DS_A + wmma_n_rep * DS_B

            def _load_ks(addrs, ks):
                a_addr, b_addr = addrs
                act = [
                    _rmem(8, _frag(a_addr, LDS_A_ROW, ks * WMMA_K, wm * WMMA_M * EB))
                    for wm in range_constexpr(wmma_m_rep)
                ]
                wt = [
                    _rmem(8, _frag(b_addr, LDS_B_ROW, ks * WMMA_K, wn * WMMA_N * EB))
                    for wn in range_constexpr(wmma_n_rep)
                ]
                return act, wt

            def _mma_ks(state):
                act, wt = state
                for wm in range_constexpr(wmma_m_rep):
                    for wn_raw in range_constexpr(wmma_n_rep):
                        wn = (wmma_n_rep - 1 - wn_raw) if (wm % 2 == 1) else wn_raw
                        idx = wm * wmma_n_rep + wn
                        fx.gemm(wmma_atom, c_frags[idx], wt[wn], act[wm], c_frags[idx])

            def _hold_live(state):
                act, wt = state
                for t in act + wt:
                    _llvm.call_intrinsic(None, "llvm.fake.use", [_raw(t.load())], [], [])

            def _issue_ks0(prefetch_kt, c_load):
                # The TDM loads a k-tile issues at its first sub-step: the next stage, then (`accum` 1, last
                # k-tile) the early halves of the old C.
                if const_expr(prefetch_kt is not None):
                    rocdl.sched_barrier(0)
                    issue(_slot(prefetch_kt), prefetch_kt)
                    rocdl.sched_barrier(0)
                if const_expr(c_load is not None):
                    rocdl.sched_barrier(0)
                    c_load()
                    rocdl.sched_barrier(0)

            def compute_ktile(buf, prefetch_kt, defer_last=False, c_load=None):
                addrs = (fx.Int32(buf) + a_lane, fx.Int32(buf) + b_lane)
                n_mma = K_WS - 1 if const_expr(defer_last) else K_WS
                if const_expr(lds_cosched >= 2):
                    if const_expr(issue_first and prefetch_kt is not None):
                        rocdl.sched_barrier(0)
                        issue(_slot(prefetch_kt), prefetch_kt)
                        rocdl.sched_barrier(0)
                    ring = [_load_ks(addrs, 0), None]
                    rocdl.sched_dsrd(KS_DS)
                    rocdl.sched_barrier(0)
                    for ks in range_constexpr(K_WS):
                        load_ks = ks + 1
                        # Only this sub-step's reads are in flight here.
                        rocdl.s_wait_dscnt(0)
                        if const_expr(
                            ks == 0 and (prefetch_kt is not None or c_load is not None) and not issue_first
                        ):
                            _issue_ks0(prefetch_kt, c_load)
                        if const_expr(load_ks < K_WS):
                            ring[load_ks % 2] = _load_ks(addrs, load_ks)
                        if const_expr(ks < n_mma):
                            _mma_ks(ring[ks % 2])
                            if const_expr(load_ks < K_WS):
                                for _j in range_constexpr(KS_DS):
                                    rocdl.sched_dsrd(1)
                                    rocdl.sched_mfma(1)
                                rocdl.sched_mfma(n_acc - KS_DS)
                                # Must follow the group hints; placed before them, the hints are ignored.
                                _hold_live(ring[ks % 2])
                            else:
                                rocdl.sched_mfma(n_acc)
                        elif const_expr(load_ks < K_WS):
                            rocdl.sched_dsrd(KS_DS)
                        rocdl.sched_barrier(0)
                    return ring[(K_WS - 1) % 2] if const_expr(defer_last) else None
                late_waits = []
                if const_expr(frag_pipeline == 2):
                    cur_a, cur_b = _load_ks(addrs, 0)
                    for ks in range_constexpr(K_WS):
                        nxt_a = (
                            [
                                _rmem(8, _frag(addrs[0], LDS_A_ROW, (ks + 1) * WMMA_K, wm * WMMA_M * EB))
                                for wm in range_constexpr(wmma_m_rep)
                            ]
                            if const_expr(ks + 1 < K_WS)
                            else None
                        )
                        rocdl.s_wait_dscnt(wmma_m_rep * DS_A if const_expr(nxt_a is not None) else 0)
                        if const_expr(ks == 0 and (prefetch_kt is not None or c_load is not None)):
                            _issue_ks0(prefetch_kt, c_load)
                        _mma_ks((cur_a, cur_b))
                        if const_expr(ks + 1 < K_WS):
                            cur_a = nxt_a
                            cur_b = [
                                _rmem(8, _frag(addrs[1], LDS_B_ROW, (ks + 1) * WMMA_K, wn * WMMA_N * EB))
                                for wn in range_constexpr(wmma_n_rep)
                            ]
                            rocdl.s_wait_dscnt(0)
                elif const_expr(frag_pipeline):
                    if const_expr(issue_first and prefetch_kt is not None):
                        rocdl.sched_barrier(0)
                        issue(_slot(prefetch_kt), prefetch_kt)
                        rocdl.sched_barrier(0)
                    cur = _load_ks(addrs, 0)
                    for ks in range_constexpr(K_WS):
                        nxt = _load_ks(addrs, ks + 1) if const_expr(ks + 1 < K_WS) else None
                        if const_expr(lds_cosched == 1 and ks >= n_mma):
                            late_waits.append(KS_DS if const_expr(nxt is not None) else 0)
                        else:
                            rocdl.s_wait_dscnt(KS_DS if const_expr(nxt is not None) else 0)
                        if const_expr(
                            ks == 0 and (prefetch_kt is not None or c_load is not None) and not issue_first
                        ):
                            _issue_ks0(prefetch_kt, c_load)
                        if const_expr(ks < n_mma):
                            _mma_ks(cur)
                        if const_expr(nxt is not None):
                            cur = nxt
                else:
                    for ks in range_constexpr(K_WS):
                        cur = _load_ks(addrs, ks)
                        rocdl.s_wait_dscnt(0)
                        if const_expr(ks == 0 and (prefetch_kt is not None or c_load is not None)):
                            _issue_ks0(prefetch_kt, c_load)
                        if const_expr(ks < n_mma):
                            _mma_ks(cur)
                rocdl.sched_barrier(0)
                for w in late_waits:
                    rocdl.s_wait_dscnt(w)
                return cur if const_expr(defer_last) else None

            def _vk_split_fence(tail, outstanding):
                tdm_ops.tensor_wait(outstanding)
                rocdl.sched_barrier(0)
                rocdl.s_barrier_signal(_WG_BARRIER)
                rocdl.sched_barrier(0)
                _mma_ks(tail)
                rocdl.sched_barrier(0)
                rocdl.s_barrier_wait(_WG_BARRIER)

            # CORRECTNESS: the TDM outstanding budget is counted PER WAVE, not per workgroup.
            TDM_PW = 1

            def _fence(outstanding):
                tdm_ops.tensor_wait(outstanding)
                gpu.barrier()

            # Clamp it up to the pipeline depth: a short expert then runs a few extra k-tiles
            # whose reads are all past m_len, hence zeroed, and the barriers stay matched.
            # vk_ovl bit 1 peels steady k-tile 0, so it keeps one more.
            KT_MIN = NB1 + 3 if const_expr(vk_seam & 16384) else (NB1 + 1 if const_expr(vk_ovl & 2) else NB1)
            if const_expr(k_tiles_const):
                K_TILES = max(k_tiles_const, KT_MIN)
            else:
                k_tiles_raw = (m_len + fx.Int32(tile_k - 1)) // fx.Int32(tile_k)
                K_TILES = (k_tiles_raw < fx.Int32(KT_MIN)).select(fx.Int32(KT_MIN), k_tiles_raw)

            # Every peer walks the same number of tiles, each with the same K_TILES (same expert), so
            # every cluster barrier below is taken the same number of times by all of them.
            if const_expr(MC > 1 and mc_tile_sync and (vk_seam & 4096)):
                # Past the first tile the signal was given at the previous tile's epilogue fence.
                if tile_raw < fx.Int32(C_STEP):
                    _cluster.cluster_barrier()
                else:
                    _cluster.cluster_wait()
            elif const_expr(MC > 1 and mc_tile_sync):
                _cluster.cluster_barrier()
            for i in range_constexpr(NB1):
                if PREFETCH_OK and i < PRE_KT:
                    # `tile_raw < PERSIST` is exactly `_t == 0` and is workgroup-uniform.
                    if tile_raw < fx.Int32(C_STEP):
                        issue(_slot(i), i)
                elif const_expr(not (vk_ovl & 2)):
                    issue(_slot(i), i)
            if const_expr(vk_seam & 128):
                # Every later tile finds its k-tiles 0..3 issued by the previous tile's epilogue.
                if tile_raw < fx.Int32(C_STEP):
                    for i in range_constexpr(PRE_KT, num_buffers):
                        issue(_slot(i), i)
            n_steady = (K_TILES - NB1) if const_expr(k_tiles_const) else (K_TILES - fx.Int32(NB1))

            if const_expr(vk_seam & 128):
                # In flight: k-tiles 0..3 and nothing behind them; in-order retirement. With bit 20 they were
                # issued in the order the previous tile's slots freed, so k-tile 0 may not be the first: wait for
                # all four.
                _fence(outstanding=0 if const_expr(vk_seam & 1048576) else TDM_PW * NB1)
            elif const_expr(vk_seam & 512):
                # In flight on TENSORcnt: k-tiles 0 and 1 only (the stores count on ASYNCcnt).
                if const_expr(vk_seam & 1024):
                    # Past the barrier every wave's stores have read the staging, so k-tiles 2 and 3 may
                    # land on it.
                    rocdl.s_wait_asynccnt(0)
                _fence(outstanding=TDM_PW)
                if const_expr(vk_seam & 1024):
                    for i in range_constexpr(PRE_KT, num_buffers):
                        issue(_slot(i), i)
            elif const_expr(vk_ovl & 2):
                # In flight: k-tiles 0 and 1, then (past the first tile) this wave's EPI_OPS store ops of
                # the previous tile. In-order retirement: at most TDM_PW + EPI_OPS left = k-tile 0 landed.
                # The first tile has no store behind k-tile 1, so it waits for TDM_PW on its own.
                if tile_raw < fx.Int32(C_STEP):
                    tdm_ops.tensor_wait(TDM_PW)
                _fence(outstanding=TDM_PW + EPI_OPS)
            elif const_expr(split_bar):
                _fence(outstanding=TDM_PW * (num_buffers - 2))

            MMA_ORDER = [
                (wm, (wmma_n_rep - 1 - wn_raw) if (wm % 2 == 1) else wn_raw)
                for wm in range_constexpr(wmma_m_rep)
                for wn_raw in range_constexpr(wmma_n_rep)
            ]

            def _mma_ks_range(state, lo, hi):
                act, wt = state
                for wm, wn in MMA_ORDER[lo:hi]:
                    idx = wm * wmma_n_rep + wn
                    fx.gemm(wmma_atom, c_frags[idx], wt[wn], act[wm], c_frags[idx])

            def _addrs(kt):
                buf = _bidx(_buf_ptr(_slot(kt)))
                return (fx.Int32(buf) + a_lane, fx.Int32(buf) + b_lane)

            def _load_into(addrs, ks, dst):
                act, wt = dst
                for wm in range_constexpr(wmma_m_rep):
                    act[wm].store(_frag(addrs[0], LDS_A_ROW, ks * WMMA_K, wm * WMMA_M * EB))
                for wn in range_constexpr(wmma_n_rep):
                    wt[wn].store(_frag(addrs[1], LDS_B_ROW, ks * WMMA_K, wn * WMMA_N * EB))

            def _load_into_first_use(addrs, ks, dst):
                # MMA_ORDER's first row needs A fragment 0 and every B fragment, each later row one
                # more A fragment.
                act, wt = dst
                act[0].store(_frag(addrs[0], LDS_A_ROW, ks * WMMA_K, 0))
                rocdl.sched_barrier(0)
                for wn in range_constexpr(wmma_n_rep):
                    wt[wn].store(_frag(addrs[1], LDS_B_ROW, ks * WMMA_K, wn * WMMA_N * EB))
                    rocdl.sched_barrier(0)
                for wm in range_constexpr(1, wmma_m_rep):
                    act[wm].store(_frag(addrs[0], LDS_A_ROW, ks * WMMA_K, wm * WMMA_M * EB))
                    rocdl.sched_barrier(0)

            def _opaque(v):
                # An asm result cannot be rematerialized, so the allocator keeps the address live
                # instead of recomputing it with a VALU add inside the loop.
                i32 = ir.IntegerType.get_signless(32)
                return fx.Int32(
                    _llvm.inline_asm(i32, [_raw(v)], "v_mov_b32 $0, $1", "=v,v", has_side_effects=True)
                )

            def _hp_run_issue(addrs, ring, prefetch_kt, issue_fn=None):
                # Sub-step 0 with the TDM issue inside its run: sub-step 1's reads ride the first KS_DS
                # matrix ops as usual, then the issue block's scalar ops are dealt DL_SALU per matrix op.
                # The issue follows the reads in program order, so its LDS write cannot hold them back.
                DL_SALU = 2
                DL_ILV = min(12, n_acc - KS_DS)
                ring[1] = _load_ks(addrs, 1)
                _mma_ks_range(ring[0], 0, KS_DS)
                for _j in range_constexpr(KS_DS):
                    rocdl.sched_dsrd(1)
                    rocdl.sched_mfma(1)
                rocdl.sched_barrier(0)
                if const_expr(issue_fn is not None):
                    issue_fn()
                else:
                    issue(_slot(prefetch_kt), prefetch_kt)
                _mma_ks_range(ring[0], KS_DS, n_acc)
                for _j in range_constexpr(DL_ILV):
                    rocdl.sched_mfma(1)
                    rocdl.sched_group_barrier(4, DL_SALU, 0)
                rocdl.sched_mfma(n_acc - KS_DS - DL_ILV)
                _hold_live(ring[0])
                rocdl.sched_barrier(0)

            def _hp_ktile(addrs, prefetch_kt, head, prev_tail=None, first=False, issue_fn=None, c_load=None):
                # `head` holds this k-tile's sub-step 0, read in the previous barrier window.
                # `prev_tail` (the previous k-tile's deferred sub-step, whose matrix ops may still be
                # in flight) is held live across this run so the reads here cannot reuse its registers.
                # `first`: the head was read just ahead of this run, so its matrix ops wait for their
                # own fragments instead of the whole head.
                # `issue_fn` (vk_seam bit 21, with prefetch_kt None): an issue dealt into the first run instead.
                # `c_load` (`accum` 1, last k-tile): the early load of the old C, issued at sub-step 0.
                ring = [head, None]
                for ks in range_constexpr(K_WS):
                    load_ks = ks + 1
                    if const_expr(not (first and ks == 0)):
                        rocdl.s_wait_dscnt(0)
                    if const_expr(ks == 0 and issue_fn is not None):
                        _hp_run_issue(addrs, ring, None, issue_fn)
                    elif const_expr(ks == 0 and prefetch_kt is not None and (tdm_deal & 2)):
                        _hp_run_issue(addrs, ring, prefetch_kt)
                    else:
                        if const_expr(ks == 0 and prefetch_kt is not None):
                            rocdl.sched_barrier(0)
                            issue(_slot(prefetch_kt), prefetch_kt)
                            rocdl.sched_barrier(0)
                        if const_expr(ks == 0 and c_load is not None):
                            rocdl.sched_barrier(0)
                            c_load()
                            rocdl.sched_barrier(0)
                        if const_expr(load_ks < K_WS):
                            ring[load_ks % 2] = _load_ks(addrs, load_ks)
                        if const_expr(ks < K_WS - 1):
                            _mma_ks(ring[ks % 2])
                            if const_expr(load_ks < K_WS and hp_burst):
                                rocdl.sched_dsrd(KS_DS)
                                rocdl.sched_mfma(n_acc)
                                _hold_live(ring[ks % 2])
                                if const_expr(ks == 0 and prev_tail is not None):
                                    _hold_live(prev_tail)
                            elif const_expr(load_ks < K_WS):
                                for _j in range_constexpr(KS_DS):
                                    rocdl.sched_dsrd(1)
                                    rocdl.sched_mfma(1)
                                rocdl.sched_mfma(n_acc - KS_DS)
                                _hold_live(ring[ks % 2])
                            else:
                                rocdl.sched_mfma(n_acc)
                        elif const_expr(load_ks < K_WS):
                            rocdl.sched_dsrd(KS_DS)
                        rocdl.sched_barrier(0)
                return ring[(K_WS - 1) % 2]

            def _hp_fence(tail, outstanding, nxt_addrs, head, late=()):
                if const_expr(isinstance(outstanding, tuple)):
                    # (cond_a, count_a, cond_b, count_b), the conditions uniform, exclusive and exhaustive.
                    if outstanding[0]:
                        tdm_ops.tensor_wait(outstanding[1])
                    if outstanding[2]:
                        tdm_ops.tensor_wait(outstanding[3])
                elif const_expr(isinstance(outstanding, list)):
                    # [(cond, count), ...], the conditions uniform, exclusive and exhaustive.
                    for q in range_constexpr(len(outstanding)):
                        if outstanding[q][0]:
                            tdm_ops.tensor_wait(outstanding[q][1])
                else:
                    tdm_ops.tensor_wait(outstanding)
                rocdl.sched_barrier(0)
                rocdl.s_barrier_signal(_WG_BARRIER)
                rocdl.sched_barrier(0)
                _mma_ks_range(tail, 0, head_pipe)
                rocdl.sched_mfma(head_pipe)
                rocdl.sched_barrier(0)
                rocdl.s_barrier_wait(_WG_BARRIER)
                rocdl.sched_barrier(0)
                if const_expr(len(late) > 0):
                    for lk in range_constexpr(len(late)):
                        issue(_slot(late[lk]), late[lk])
                    rocdl.sched_barrier(0)
                if const_expr(nxt_addrs is not None):
                    _load_into(nxt_addrs, 0, head)
                _mma_ks_range(tail, head_pipe, n_acc)
                if const_expr(nxt_addrs is not None and hp_burst):
                    rocdl.sched_dsrd(KS_DS)
                    rocdl.sched_mfma(n_acc - head_pipe)
                    _hold_live(tail)
                elif const_expr(nxt_addrs is not None):
                    for _j in range_constexpr(KS_DS):
                        rocdl.sched_dsrd(1)
                        rocdl.sched_mfma(1)
                    rocdl.sched_mfma(n_acc - head_pipe - KS_DS)
                    _hold_live(tail)
                else:
                    rocdl.sched_mfma(n_acc - head_pipe)
                rocdl.sched_barrier(0)

            if const_expr(head_pipe):
                HEAD = (
                    [fx.make_rmem_tensor(8, fx.Int32) for _ in range_constexpr(wmma_m_rep)],
                    [fx.make_rmem_tensor(8, fx.Int32) for _ in range_constexpr(wmma_n_rep)],
                )
                # One address pair per ring slot, computed once: inside the loop a VALU add feeding
                # a fragment read is waited on with a full `depctr_va_vdst(0)` behind the WMMAs.
                SLOT_ADDRS = [
                    tuple(_opaque(x) for x in _addrs(s - BUF_SHIFT)) for s in range_constexpr(num_buffers)
                ]
                if const_expr(vk_seam & 8):
                    _load_into_first_use(SLOT_ADDRS[_slot(0)], 0, HEAD)
                else:
                    _load_into(SLOT_ADDRS[_slot(0)], 0, HEAD)
                rocdl.sched_barrier(0)
            if const_expr(PREFETCH_OK and (vk_ovl & 4) and (vk_seam & 4)):
                # Behind the head reads, whose latency it covers.
                nxt_dec = _next_dec()
                rocdl.sched_barrier(0)

            def _steady_hp(kt, addrs, nxt_addrs, prev_tail=None):
                tail = _hp_ktile(addrs, kt + NB1, HEAD, prev_tail)
                _hp_fence(tail, TDM_PW * (num_buffers - 2), nxt_addrs, HEAD)
                return tail

            def _steady_ktile(kt):
                buf = _bidx(_buf_ptr(_slot(kt)))
                if const_expr(head_pipe):
                    _steady_hp(kt, _addrs(kt), _addrs(kt + 1))
                elif const_expr(split_bar):
                    tail = compute_ktile(buf, kt + NB1, defer_last=True)
                    _vk_split_fence(tail, TDM_PW * (num_buffers - 2))
                else:
                    _fence(outstanding=TDM_PW * (num_buffers - 2))
                    compute_ktile(buf, kt + NB1)
                if const_expr(MC > 1 and mc_sync > 0):
                    if fx.Int32(kt % mc_sync) == fx.Int32(mc_sync - 1):
                        _cluster.cluster_barrier()

            if const_expr(k_tiles_const):
                for kt in range_constexpr(n_steady):
                    _steady_ktile(kt)
            elif const_expr(head_pipe and (vk_ovl & 2)):
                # Steady k-tile 0 (K_TILES >= NB1 + 1) issues nothing: its prefetch target and the
                # remaining prologue slot are the C staging. Its fence retires everything (k-tile 1 and
                # this wave's store ops), and the barrier makes every wave's store complete, before
                # k-tiles NB1 - 1 and NB1 are issued; from k-tile 1 on the ring runs as usual.
                tail0 = _hp_ktile(SLOT_ADDRS[_slot(0)], None, HEAD, first=bool(vk_seam & 8))
                KT_PEEL = 1
                if const_expr((vk_seam & 128) or (vk_seam & 1024)):
                    # k-tiles 2 and 3 are already in flight (issued by the previous epilogue / the prologue).
                    _hp_fence(tail0, TDM_PW * (num_buffers - 2), SLOT_ADDRS[_slot(1)], HEAD)
                elif const_expr(vk_seam & 16384):
                    # In flight: k-tile 1, then the store ops, chunk by chunk. At most EPI_OPS / 2 left = k-tile
                    # 1 and the first half of the stores (k-tile 2's slot) retired. The first tile has no store
                    # behind k-tile 1.
                    if tile_raw < fx.Int32(C_STEP):
                        tdm_ops.tensor_wait(0)
                    _hp_fence(tail0, EPI_OPS // 2, SLOT_ADDRS[_slot(1)], HEAD, late=(NB1 - 1,))
                    # k-tile 1 issues k-tile 4 at its head as usual; in flight then: the second half of the stores,
                    # k-tile 2, k-tile 4. At most 1 left = k-tile 2 landed and every store retired, so k-tile 3
                    # (the second half's slot) goes out at the fence. k-tile 2's fence waits for k-tile 3 with
                    # k-tile 4 ahead of it and k-tile 5 behind.
                    tail1 = _hp_ktile(SLOT_ADDRS[_slot(1)], NB1 + 1, HEAD, tail0)
                    _hp_fence(tail1, TDM_PW, SLOT_ADDRS[_slot(2)], HEAD, late=(NB1,))
                    tail2 = _hp_ktile(SLOT_ADDRS[_slot(2)], NB1 + 2, HEAD, tail1)
                    _hp_fence(tail2, TDM_PW, SLOT_ADDRS[_slot(3)], HEAD)
                    KT_PEEL = 3
                else:
                    if const_expr(vk_seam & 512):
                        rocdl.sched_barrier(0)
                        rocdl.s_wait_asynccnt(0)
                    _hp_fence(tail0, 0, SLOT_ADDRS[_slot(1)], HEAD, late=(NB1 - 1, NB1))
                n_st = n_steady - fx.Int32(KT_PEEL)
                n_rot = n_st // fx.Int32(num_buffers)
                for it in range(n_rot):
                    prev = None
                    for r in range_constexpr(num_buffers):
                        kt_r = it * num_buffers + (r + KT_PEEL)
                        if const_expr(hp_opaque):
                            kt_r = rocdl.readfirstlane(T.i32, fx.Int32(kt_r))
                        prev = _steady_hp(
                            kt_r, SLOT_ADDRS[_slot(r + KT_PEEL)], SLOT_ADDRS[_slot(r + KT_PEEL + 1)], prev
                        )
                n_done = n_rot * fx.Int32(num_buffers)
                for kr in range(n_st - n_done):
                    kt = n_done + kr + fx.Int32(KT_PEEL)
                    _steady_ktile(kt)
            elif const_expr(head_pipe):
                # Whole ring rotations first, so every slot (and its addresses) is a constant.
                n_rot = n_steady // fx.Int32(num_buffers)
                for it in range(n_rot):
                    prev = None
                    for r in range_constexpr(num_buffers):
                        kt_r = it * num_buffers + r
                        if const_expr(hp_opaque):
                            kt_r = rocdl.readfirstlane(T.i32, fx.Int32(kt_r))
                        prev = _steady_hp(kt_r, SLOT_ADDRS[_slot(r)], SLOT_ADDRS[_slot(r + 1)], prev)
                        if const_expr(MC > 1 and mc_sync > 0):
                            if fx.Int32(kt_r % mc_sync) == fx.Int32(mc_sync - 1):
                                _cluster.cluster_barrier()
                n_done = n_rot * fx.Int32(num_buffers)
                for kr in range(n_steady - n_done):
                    kt = n_done + kr
                    _steady_ktile(kt)
            else:
                for kt in range(n_steady):
                    _steady_ktile(kt)

            last_tail = None
            dec2 = None
            if const_expr(vk_seam & 16):
                # The next tile's k-tiles 0 and 1 land in slots 2 and 3 (BUF_SHIFT), which hold this tile's
                # k-tiles K_TILES - 4 and K_TILES - 3 when K_TILES % 4 == 0 (both read before the
                # second-to-last k-tile's fence) and K_TILES - 3 and K_TILES - 2 when K_TILES % 4 == 3
                # (both read before the last one's); otherwise one of them is the last k-tile's.
                dec2 = nxt_dec
                if const_expr(vk_seam & 4):
                    dec2 = (rocdl.readfirstlane(T.i32, dec2[0]), rocdl.readfirstlane(T.i32, dec2[1])) + tuple(
                        dec2[2:]
                    )
                k4 = K_TILES % fx.Int32(4)
                pre_a = k4 == fx.Int32(0)
                pre_not_a = k4 != fx.Int32(0)
                pre_b = k4 == fx.Int32(3)
                pre_epi = ((k4 + fx.Int32(3)) % fx.Int32(4)) < fx.Int32(2)

                def _pre_issue():
                    for pk in range_constexpr(PRE_KT):
                        issue(_slot(pk), pk, dec=dec2[:4])

                if const_expr(vk_seam & 1048576):
                    K4S = [k4 == fx.Int32(c) for c in range_constexpr(4)]

                    def _issue_next(i):
                        issue(_slot(i), i, dec=dec2[:4])

                    def _issue_rot(r):
                        # The next tile's k-tile (K_TILES + r) % 4, one uniform branch per residue so that its
                        # slot and row offset stay constants.
                        for c in range_constexpr(4):
                            if K4S[c]:
                                _issue_next((c + r) % 4)

                    if const_expr(vk_seam & 2097152):
                        col2 = rocdl.readfirstlane(T.i32, dec2[2] + dl_b * (dec2[3] - dec2[2]))

                        def _issue_rt(r):
                            # _issue_rot(r) without the branches: k-tile (K_TILES + r) % 4 into its slot.
                            i_rt = (k4 + fx.Int32(r)) & fx.Int32(3)
                            s_rt = (i_rt + fx.Int32(BUF_SHIFT)) & fx.Int32(num_buffers - 1)
                            _issue_dealt(
                                fx.add_offset(base_ptr, s_rt * fx.Int32(PITCH)),
                                i_rt,
                                dec2[0],
                                dec2[1],
                                dec2[2],
                                dec2[3],
                                col2,
                            )

            for j in range_constexpr(NB1):
                kt = n_steady + j
                buf = _bidx(_buf_ptr(_slot(kt)))
                if const_expr(head_pipe):
                    if const_expr(vk_seam & 2097152):
                        pass
                    elif const_expr((vk_seam & 1048576) and NB1 == 3):
                        # Drain head j: the slot of k-tile K_TILES - 4 + j is free (read before the previous fence).
                        rocdl.sched_barrier(0)
                        if const_expr(vk_seam & 128):
                            _issue_rot(j)
                        else:
                            # Slot 2 (next k-tile 0) holds k-tile K_TILES - 4 + (-K_TILES) % 4, slot 3 (next
                            # k-tile 1) the one after it.
                            if const_expr(j == 0):
                                if K4S[0]:
                                    _issue_next(0)
                            if const_expr(j == 1):
                                if K4S[0]:
                                    _issue_next(1)
                                if K4S[3]:
                                    _issue_next(0)
                            if const_expr(j == 2):
                                if K4S[3]:
                                    _issue_next(1)
                                if K4S[2]:
                                    _issue_next(0)
                        rocdl.sched_barrier(0)
                    else:
                        if const_expr((vk_seam & 16) and j == NB1 - 2):
                            if pre_a:
                                _pre_issue()
                        if const_expr((vk_seam & 16) and j == NB1 - 1):
                            if pre_b:
                                _pre_issue()
                    if const_expr(vk_seam & 2097152):
                        tail = _hp_ktile(_addrs(kt), None, HEAD, issue_fn=lambda j=j: _issue_rt(j))
                    else:
                        c_load = _c_early(kt) if const_expr(accum == 1 and j == NB1 - 1) else None
                        tail = _hp_ktile(_addrs(kt), None, HEAD, c_load=c_load)
                    if const_expr((vk_seam & 1048576) and NB1 == 3 and j < 2):
                        # In flight: this tile's k-tiles behind this one, then the next tile's issued so far.
                        if const_expr(vk_seam & 128):
                            _hp_fence(tail, TDM_PW * 2, _addrs(kt + 1), HEAD)
                        elif const_expr(j == 0):
                            _hp_fence(
                                tail, (K4S[0], TDM_PW * 2, k4 != fx.Int32(0), TDM_PW), _addrs(kt + 1), HEAD
                            )
                        else:
                            _hp_fence(
                                tail,
                                [(K4S[0], TDM_PW * 2), (K4S[3], TDM_PW), (pre_epi, 0)],
                                _addrs(kt + 1),
                                HEAD,
                            )
                    elif const_expr((vk_seam & 16) and j == NB1 - 2):
                        _hp_fence(tail, (pre_a, TDM_PW * PRE_KT, pre_not_a, 0), _addrs(kt + 1), HEAD)
                    elif const_expr(j < num_buffers - 2):
                        _hp_fence(tail, TDM_PW * (num_buffers - 3 - j), _addrs(kt + 1), HEAD)
                    elif const_expr(vk_seam & 1):
                        last_tail = tail
                    else:
                        _mma_ks(tail)
                elif const_expr(split_bar):
                    c_load = _c_early(kt) if const_expr(accum == 1 and j == NB1 - 1) else None
                    tail = compute_ktile(buf, None, defer_last=True, c_load=c_load)
                    if const_expr(j < num_buffers - 2):
                        _vk_split_fence(tail, TDM_PW * (num_buffers - 3 - j))
                    elif const_expr(vk_seam & 1):
                        last_tail = tail
                    else:
                        _mma_ks(tail)
                else:
                    _fence(outstanding=TDM_PW * (num_buffers - 2 - j))
                    c_load = _c_early(kt) if const_expr(accum == 1 and j == NB1 - 1) else None
                    compute_ktile(buf, None, c_load=c_load)

            # epilogue: out[g] tile, both output axes clamped
            if const_expr(vk_seam & 1):
                # Read where each chunk is staged, after its last matrix ops.
                accs = None
            else:
                accs = [c_frags[idx].load() for idx in range_constexpr(n_acc)]
            # vk_seam bit 4: the next tile's k-tiles 0 and 1 may be in flight; they are not in the staging.
            # Bit 20 with bit 7: the three issued at the drain heads.
            _fence(
                outstanding=(
                    TDM_PW * (3 if const_expr((vk_seam & (128 | 1048576)) == (128 | 1048576)) else PRE_KT)
                )
                if const_expr(vk_seam & 16)
                else 0
            )
            if const_expr(MC > 1 and mc_epi_sync):
                _cluster.cluster_barrier()
            if const_expr(C_PERSIST):
                # The part of the old C in the slot the last k-tile read, ahead of the next tile's prefetch so that
                # the last wave's TENSORcnt retires it first.
                c_last = _slot(K_TILES - 1)
                for p in range_constexpr(C_NS):
                    if c_last == fx.Int32(p):
                        _c_load(_buf_ptr(p), p)
            if const_expr(vk_seam & 4096):
                # The fence's barrier put every wave past the k-loop; the next tile waits for this signal.
                if tile_raw + fx.Int32(C_STEP) < fx.Int32(C_TOTAL):
                    _cluster.cluster_signal_once_per_wg()
            if const_expr(vk_seam & 128):
                # Every wave is past its last ring read, so all four slots may be refilled: the next tile's
                # k-tiles 2 and 3 go out behind its k-tiles 0 and 1, riding the first two blocks' matrix ops.
                rocdl.sched_barrier(0)
                if const_expr(not (vk_seam & 1048576)):
                    if pre_epi:
                        _pre_issue()
                rocdl.sched_barrier(0)
                VB_BLK = 1 if const_expr(vk_seam & 2048) else 2
                VB_MMA = VB_BLK * wmma_n_rep
                _mma_ks_range(last_tail, 0, VB_MMA)
                if const_expr(vk_seam & 2097152):
                    _issue_rt(3)
                elif const_expr(vk_seam & 1048576):
                    # The last k-tile's slot: the fourth of the next tile's k-tiles.
                    _issue_rot(3)
                else:
                    for pk in range_constexpr(PRE_KT, num_buffers):
                        issue(_slot(pk), pk, dec=dec2[:4])
                if const_expr(carry is not None):
                    carry.store(
                        Vec.from_elements([dec2[4], dec2[5], dec2[6], dec2[0], dec2[1], 0, 0, 0], fx.Int32)
                    )
                for _j in range_constexpr(VB_MMA):
                    rocdl.sched_mfma(1)
                    rocdl.sched_group_barrier(0x4, 2, 0)
                rocdl.sched_barrier(0)
                # Slot u: matrix op VB_MMA + u, conversion of fragment u, staging write of fragment u - 2, and
                # (row pair j = u - VR) the read-back / store of the blocks, VL slots apart. Fragments run in
                # MMA_ORDER, block by block; block b lives in staging block b % WS_NSUB of this wave.
                VR = wmma_n_rep + 2
                VL = 0 if const_expr(vk_seam & 256) else wmma_n_rep
                NF = n_acc
                ws_wave = fx.Int32(ARENA_B) + wave * fx.Int32(WS_WAVE)
                st_lane = ws_wave + lane16 * fx.Int32(WS_RB) + kgrp * fx.Int32(16)
                ld_lane = fx.Int32(_bidx(base_ptr)) + ws_wave + kgrp * fx.Int32(WS_RB) + lane16 * fx.Int32(16)
                # Whole tiles and out_ldc = 0 (checked by the entry point): the row stride is OUT_N, known here,
                # so every store of the tile is one base plus an immediate offset.
                ROW_B = C_GRP_ELEMS // (N_BLOCKS_N * tile_m) * EB
                g_vb = (
                    fx.Int64(fx.ptrtoint(fx.recast_iter(fx.Int8, arg_c)))
                    + (
                        fx.Int64(g_idx) * fx.Int64(C_GRP_ELEMS)
                        + fx.Int64(blk_n + wmb) * fx.Int64(ROW_B // EB)
                        + fx.Int64(blk_k + wnb)
                    )
                    * fx.Int64(EB)
                    + fx.Int64(kgrp * fx.Int32(ROW_B) + lane16 * fx.Int32(16))
                )
                vec4i = ir.VectorType.get([4], ir.IntegerType.get_signless(32))
                _PTR1 = ir.Type.parse("!llvm.ptr<1>")

                def _lds_p(addr):
                    return _llvm.inttoptr(_PTR3, _raw(addr))

                def _g_addr(j):
                    return g_vb + fx.Int64(((j // wmma_n_rep) * WMMA_M + 2 * (j % wmma_n_rep)) * ROW_B)

                def _ld_off(j):
                    return ((j // wmma_n_rep) % WS_NSUB) * WS_SUB + 2 * (j % wmma_n_rep) * WS_RB

                def _stage_slot(f):
                    return f + 2

                def _rd_slot(j):
                    return j + VR

                def _n_after(kind, u0, u1):
                    # Ops of `kind` emitted in slots u0 < u <= u1 (staging writes and reads are DS ops,
                    # asynchronous stores ASYNC ops), counted the way they are emitted below.
                    n = 0
                    for u in range(u0 + 1, u1 + 1):
                        if kind == "ds" and 0 <= u - 2 < NF:
                            n += 1
                        if kind == "ds" and VL and 0 <= u - VR < NF:
                            n += 1
                        if kind == "async" and 0 <= u - VR < NF:
                            n += 1
                    return n

                if const_expr(vk_seam & 2048):
                    # Step s, slot k: matrix op of block s + VB_BLK, conversion of block s, staging write of
                    # fragment 8 s + k - 2, store of row pair k of block s - 2 - VDL; the step closes with the
                    # read-back of block s - 1, whose last staging write was this step's slot 1.
                    VDL = 2 if const_expr(vk_seam & 131072) else 1
                    NB_ = wmma_m_rep
                    FPB = wmma_n_rep
                    NAS = WS_NSUB if const_expr(vk_seam & 8192) else 0
                    # vk_seam bits 22-23 (field f): the staging write follows its conversion by (2, 3, 4, 6)[f] slots.
                    EPI_LAG_B = (2, 3, 4, 6)[(vk_seam >> 22) & 3]
                    cvt = {}
                    rdv = {}
                    if const_expr(vk_seam & 65536):
                        # Chunk c (16 B) of row r of a block sits at chunk c ^ r. Fragment column chunk 2 wn + kgrp
                        # of row lane16, and row-pair chunk lane16 of row 2 i + kgrp, both land on (2 w) ^ sx.
                        sx = kgrp ^ lane16
                        SW_ST = [
                            fx.Int32(_bidx(base_ptr))
                            + ws_wave
                            + lane16 * fx.Int32(WS_RB)
                            + ((sx ^ fx.Int32(2 * w)) * fx.Int32(16))
                            for w in range_constexpr(FPB)
                        ]
                        SW_LD = [
                            fx.Int32(_bidx(base_ptr))
                            + ws_wave
                            + kgrp * fx.Int32(WS_RB)
                            + ((sx ^ fx.Int32(2 * w)) * fx.Int32(16))
                            for w in range_constexpr(FPB)
                        ]

                    def _stage(h, wm, wn):
                        if const_expr(vk_seam & 65536):
                            _llvm.store(
                                _raw(h.bitcast(fx.Int32)),
                                _lds_p(SW_ST[wn] + fx.Int32((wm % WS_NSUB) * WS_SUB)),
                                alignment=16,
                            )
                        else:
                            fx.ptr_store(
                                h.bitcast(fx.Int8),
                                base_ptr + (st_lane + fx.Int32((wm % WS_NSUB) * WS_SUB + wn * WMMA_N * EB)),
                            )

                    def _ld_addr(j):
                        if const_expr(vk_seam & 65536):
                            i = j % wmma_n_rep
                            return SW_LD[i] + fx.Int32(((j // wmma_n_rep) % WS_NSUB) * WS_SUB + 2 * i * WS_RB)
                        return ld_lane + fx.Int32(_ld_off(j))

                    if const_expr(NAS):
                        # The previous tile's asynchronous stores read staging blocks 0 and 1.
                        rocdl.s_wait_asynccnt(0)
                    for s in range_constexpr(NB_ + 2 + VDL):
                        for k in range_constexpr(FPB):
                            if const_expr(s + VB_BLK < NB_):
                                f_m = (s + VB_BLK) * FPB + k
                                _mma_ks_range(last_tail, f_m, f_m + 1)
                            if const_expr(s < NB_):
                                wm, wn = MMA_ORDER[s * FPB + k]
                                cvt[s * FPB + k] = c_frags[wm * wmma_n_rep + wn].load().to(elem_cls)
                            fs = s * FPB + k - EPI_LAG_B
                            if const_expr(0 <= fs < NF and not ((vk_seam & 262144) and k < 2)):
                                wm, wn = MMA_ORDER[fs]
                                _stage(cvt.pop(fs), wm, wn)
                            bs = s - 2 - VDL
                            if const_expr(0 <= bs < NB_ - NAS):
                                j = bs * FPB + k
                                _llvm.store(
                                    rdv.pop(j),
                                    _llvm.inttoptr(_PTR1, _raw(_g_addr(j))),
                                    alignment=16,
                                    nontemporal=True if const_expr(vk_seam & 524288) else None,
                                )
                            rocdl.sched_barrier(0)
                        if const_expr((vk_seam & 262144) and s < NB_):
                            for k in range_constexpr(FPB - 2, FPB):
                                wm, wn = MMA_ORDER[s * FPB + k]
                                _stage(cvt.pop(s * FPB + k), wm, wn)
                                rocdl.sched_barrier(0)
                        bl = s - 1
                        if const_expr(0 <= bl < NB_ - NAS):
                            # In program order behind the block's last staging write; the LDS runs a wave's
                            # accesses in order.
                            _llvm.fence(_llvm.AtomicOrdering.acq_rel, syncscope="wavefront")
                            for k in range_constexpr(FPB):
                                j = bl * FPB + k
                                rdv[j] = _llvm.load(vec4i, _lds_p(_ld_addr(j)), alignment=16)
                            rocdl.sched_barrier(0)
                        elif const_expr(NB_ - NAS <= bl < NB_):
                            # The block's staging writes have landed: only the next block's (this step's
                            # slots 2.. ) were issued behind its last one.
                            if const_expr(vk_seam & 262144):
                                # Behind the block's last staging write (its own step's tail): the previous block's
                                # read-back, if it has one, and the next block's staging writes.
                                rocdl.s_wait_dscnt(
                                    (FPB if 0 <= bl - 1 < NB_ - NAS else 0) + (FPB if bl + 1 < NB_ else 0)
                                )
                            else:
                                rocdl.s_wait_dscnt(max(0, min(FPB - EPI_LAG_B, NF - (bl + 1) * FPB)))
                            _llvm.fence(_llvm.AtomicOrdering.acq_rel, syncscope="wavefront")
                            for k in range_constexpr(FPB):
                                j = bl * FPB + k
                                _rocdl.global_store_async_from_lds_b128(
                                    _llvm.inttoptr(_PTR1, _raw(_g_addr(j))), _lds_p(_ld_addr(j)), 0
                                )
                            rocdl.sched_barrier(0)
                    return

                cvt = {}
                rdv = {}
                for u in range_constexpr(NF + VR + VL):
                    if const_expr(VB_MMA + u < NF):
                        _mma_ks_range(last_tail, VB_MMA + u, VB_MMA + u + 1)
                    if const_expr(u < NF):
                        wm, wn = MMA_ORDER[u]
                        cvt[u] = c_frags[wm * wmma_n_rep + wn].load().to(elem_cls)
                    fs = u - 2
                    if const_expr(0 <= fs < NF):
                        wm, wn = MMA_ORDER[fs]
                        if const_expr((vk_seam & 256) and fs % wmma_n_rep == 0 and wm >= WS_NSUB):
                            # The block this one overwrites has been read by its asynchronous stores.
                            j_last = (wm - WS_NSUB + 1) * wmma_n_rep - 1
                            rocdl.s_wait_asynccnt(_n_after("async", _rd_slot(j_last), u - 1))
                        fx.ptr_store(
                            cvt.pop(fs).bitcast(fx.Int8),
                            base_ptr + (st_lane + fx.Int32((wm % WS_NSUB) * WS_SUB + wn * WMMA_N * EB)),
                        )
                    j = u - VR
                    if const_expr(0 <= j < NF):
                        if const_expr(j % wmma_n_rep == 0):
                            # The block's last staging write is in program order before its read-back.
                            _llvm.fence(_llvm.AtomicOrdering.acq_rel, syncscope="wavefront")
                        if const_expr(vk_seam & 256):
                            if const_expr(j % wmma_n_rep == 0):
                                rocdl.s_wait_dscnt(_n_after("ds", _stage_slot(j + wmma_n_rep - 1), u))
                            _rocdl.global_store_async_from_lds_b128(
                                _llvm.inttoptr(_PTR1, _raw(_g_addr(j))),
                                _lds_p(ld_lane + fx.Int32(_ld_off(j))),
                                0,
                            )
                        else:
                            rdv[j] = _llvm.load(vec4i, _lds_p(ld_lane + fx.Int32(_ld_off(j))), alignment=16)
                    js = u - VR - VL
                    if const_expr(VL and 0 <= js < NF):
                        # Behind the read-back, so that it cannot take this store's data registers.
                        rocdl.sched_barrier(0)
                        _llvm.store(rdv.pop(js), _llvm.inttoptr(_PTR1, _raw(_g_addr(js))), alignment=16)
                    rocdl.sched_barrier(0)
                return
            if const_expr(vk_seam & 1):
                # The prefetch issue below rides the first chunk's matrix ops.
                rocdl.sched_barrier(0)
                if const_expr(epi_chunk > 1):
                    EPI_CH_MMA = (wmma_m_rep // epi_chunk) * wmma_n_rep
                    _mma_ks_range(last_tail, 0, EPI_CH_MMA)
            if const_expr((PREFETCH_OK or carry is not None) and dec2 is None):
                dec2 = nxt_dec if const_expr(nxt_dec is not None) else _next_dec()
                if const_expr(vk_seam & 4):
                    dec2 = (rocdl.readfirstlane(T.i32, dec2[0]), rocdl.readfirstlane(T.i32, dec2[1])) + tuple(
                        dec2[2:]
                    )
            if const_expr(vk_seam & 1048576):
                # K_TILES % 4 == 2: k-tile 1's slot was the last k-tile's; == 1: both, k-tile 0 first.
                if K4S[2]:
                    _issue_next(1)
                if K4S[1]:
                    _pre_issue()
            elif const_expr(vk_seam & 16):
                if pre_epi:
                    _pre_issue()
            elif PREFETCH_OK:
                # Ahead of the store ops, so the next tile can wait for these alone (in-order TENSORcnt).
                for pk in range_constexpr(PRE_KT):
                    issue(_slot(pk), pk, dec=dec2[:4])
            if const_expr(carry is not None):
                carry.store(
                    Vec.from_elements([dec2[4], dec2[5], dec2[6], dec2[0], dec2[1], 0, 0, 0], fx.Int32)
                )
            c_off = fx.Int64(g_idx) * fx.Int64(C_GRP_ELEMS) + fx.Int64(blk_n) * ldc64 + fx.Int64(blk_k)
            if const_expr(vk_seam & 1):
                for _j in range_constexpr(EPI_CH_MMA):
                    rocdl.sched_mfma(1)
                    rocdl.sched_group_barrier(0x4, 2, 0)

            def _epi_stage(wm_lo, wm_hi):
                for wm in range_constexpr(wm_hi - wm_lo):
                    wmg = wm_lo + wm
                    row_rel = wmb + wmg * WMMA_M + lane16
                    for wn in range_constexpr(wmma_n_rep):
                        col_rel = wnb + wn * WMMA_N + kgrp * 8
                        acc = (
                            c_frags[wmg * wmma_n_rep + wn].load()
                            if const_expr(accs is None)
                            else accs[wmg * wmma_n_rep + wn]
                        )
                        h = acc.to(elem_cls)
                        fx.ptr_store(h.bitcast(fx.Int8), base_ptr + (row_rel * C_ROW_E + col_rel) * EB)

            def _stg_shift(lr):
                # vk_seam bit 14: the second half of the staging starts at the second slot, so that the first
                # slot holds the first half only.
                return (PITCH - (tile_m // 2) * C_ROW_E * EB) if const_expr(lr >= tile_m // 2) else 0

            def _epi_store(r0, rows, lr0=None):
                # Output rows [r0, r0 + rows) of the tile, staged at LDS rows [lr0, lr0 + rows) (default r0).
                if const_expr(lr0 is None):
                    lr0 = r0
                if const_expr(r0):
                    ext0 = n_valid - fx.Int32(r0)
                    ext0 = (ext0 > fx.Int32(0)).select(ext0, fx.Int32(0))
                    off = c_off + fx.Int64(r0) * ldc64
                else:
                    ext0, off = n_valid, c_off
                gts = _gv(gC_base, off, (rows, C_ROW_E), (C_ROW_E, 1))
                atom = fx.rocdl.make_tdm_atom(
                    gts,
                    [ext0, (k_valid < fx.Int32(tile_n)).select(k_valid, fx.Int32(tile_n))],
                    strides=[ldc64, None],
                    num_warps=num_waves,
                    cache_modifier=tdm_store_cache,
                    early_timeout=False,
                )
                src = (
                    fx.recast_iter(elem_cls, base_ptr)
                    if const_expr(lr0 == 0)
                    else fx.recast_iter(
                        elem_cls,
                        fx.add_offset(
                            base_ptr,
                            lr0 * C_ROW_E * EB + (_stg_shift(lr0) if const_expr(vk_seam & 16384) else 0),
                        ),
                    )
                )
                fx.copy(atom, _lv(src, (rows, C_ROW_E), (C_ROW_E, 1)), gts)

            if const_expr(vk_seam & 1):
                # Chunk 0's matrix ops are above. Chunk ch's run one per step with chunk ch - 1's
                # conversions, in MMA order, each fragment's staging write EPI_LAG steps behind its
                # conversion so that it never waits for it; every step is fenced so the order holds.
                EPI_REP = wmma_m_rep // epi_chunk
                EPI_ROWS = EPI_REP * WMMA_M
                EPI_LAG = 2

                def _epi_cvt(k):
                    wm, wn = MMA_ORDER[k]
                    if const_expr(vk_seam & 16384):
                        # Chunk-major: chunk ch of wave row i at LDS rows (ch * m_warp + i) * EPI_ROWS, the second
                        # half of the chunks shifted to the second slot.
                        ch_ = wm // EPI_REP
                        row_rel = (
                            wave_m * fx.Int32(EPI_ROWS)
                            + fx.Int32(ch_ * m_warp * EPI_ROWS + (wm % EPI_REP) * WMMA_M)
                            + lane16
                        )
                        col_rel = wnb + wn * WMMA_N + kgrp * 8
                        h = c_frags[wm * wmma_n_rep + wn].load().to(elem_cls)
                        return h, base_ptr + (
                            (row_rel * C_ROW_E + col_rel) * EB + fx.Int32(_stg_shift(ch_ * m_warp * EPI_ROWS))
                        )
                    row_rel = wmb + wm * WMMA_M + lane16
                    col_rel = wnb + wn * WMMA_N + kgrp * 8
                    h = c_frags[wm * wmma_n_rep + wn].load().to(elem_cls)
                    return h, base_ptr + (row_rel * C_ROW_E + col_rel) * EB

                if const_expr(vk_seam & 512):
                    # Whole tiles and out_ldc = 0 (checked by the entry point): the row stride is OUT_N.
                    ROW_B = C_GRP_ELEMS // (N_BLOCKS_N * tile_m) * EB
                    _PTR1 = ir.Type.parse("!llvm.ptr<1>")
                    a_lds = (
                        fx.Int32(_bidx(base_ptr))
                        + (wmb + kgrp) * fx.Int32(C_ROW_E * EB)
                        + (wnb + lane16 * fx.Int32(8)) * fx.Int32(EB)
                    )
                    a_glb = (
                        fx.Int64(fx.ptrtoint(fx.recast_iter(fx.Int8, arg_c)))
                        + (
                            fx.Int64(g_idx) * fx.Int64(C_GRP_ELEMS)
                            + fx.Int64(blk_n + wmb) * fx.Int64(ROW_B // EB)
                            + fx.Int64(blk_k + wnb)
                        )
                        * fx.Int64(EB)
                        + fx.Int64(kgrp * fx.Int32(ROW_B) + lane16 * fx.Int32(16))
                    )

                    def _async_chunk(c, n_after):
                        # This wave's EPI_ROWS rows of chunk c, two per store; `n_after` staging writes were
                        # issued behind the chunk's own.
                        rocdl.s_wait_dscnt(n_after)
                        _llvm.fence(_llvm.AtomicOrdering.acq_rel, syncscope="wavefront")
                        for i in range_constexpr(EPI_ROWS // 2):
                            r = c * EPI_ROWS + 2 * i
                            _rocdl.global_store_async_from_lds_b128(
                                _llvm.inttoptr(_PTR1, _raw(a_glb + fx.Int64(r * ROW_B))),
                                _llvm.inttoptr(_PTR3, _raw(a_lds + fx.Int32(r * C_ROW_E * EB))),
                                0,
                            )
                        rocdl.sched_barrier(0)

                for ch in range_constexpr(1, epi_chunk + 1):
                    rocdl.sched_barrier(0)
                    pend = []
                    for j in range_constexpr(EPI_CH_MMA):
                        if const_expr(ch < epi_chunk):
                            _mma_ks_range(last_tail, ch * EPI_CH_MMA + j, ch * EPI_CH_MMA + j + 1)
                        pend.append(_epi_cvt((ch - 1) * EPI_CH_MMA + j))
                        if const_expr(j >= EPI_LAG):
                            h, addr = pend.pop(0)
                            fx.ptr_store(h.bitcast(fx.Int8), addr)
                        rocdl.sched_barrier(0)
                    for p in range_constexpr(len(pend)):
                        fx.ptr_store(pend[p][0].bitcast(fx.Int8), pend[p][1])
                    rocdl.sched_barrier(0)
                    if const_expr(vk_seam & 512):
                        if const_expr(ch >= 2):
                            _async_chunk(ch - 2, EPI_CH_MMA)
                    elif const_expr(vk_seam & 16384):
                        gpu.barrier()
                        for i in range_constexpr(m_warp):
                            _epi_store(
                                i * warp_tile_m + (ch - 1) * EPI_ROWS,
                                EPI_ROWS,
                                ((ch - 1) * m_warp + i) * EPI_ROWS,
                            )
                    else:
                        gpu.barrier()
                        if const_expr(not ((vk_seam & 32768) and ch - 1 >= epi_chunk // 2)):
                            for i in range_constexpr(m_warp):
                                _epi_store(i * warp_tile_m + (ch - 1) * EPI_ROWS, EPI_ROWS)
                if const_expr(vk_seam & 512):
                    _async_chunk(epi_chunk - 1, 0)
            elif const_expr(ACC_IMPL == 1):
                if const_expr(C_PERSIST):
                    # Part p in slot p; the one in the last k-tile's slot, if any, was issued past the entry fence.
                    p_h0 = _buf_ptr(0)
                    if const_expr(C_WHOLE):
                        c_base = fx.Int32(_bidx(p_h0))
                    else:
                        p_h1 = _buf_ptr(1)
                        c_base = (wave_m == fx.Int32(0)).select(
                            fx.Int32(_bidx(p_h0)), fx.Int32(_bidx(p_h1)) - fx.Int32(C_HALF * C_LDS_ROW)
                        )
                elif const_expr(C_WHOLE):
                    # The whole old C landed during the last k-tile and the entry fence drained it.
                    p_h0 = _buf_ptr(_slot(K_TILES))
                    c_base = fx.Int32(_bidx(p_h0))
                elif const_expr(C_BOTH_EARLY):
                    # Both halves landed during the last k-tile and the entry fence drained them.
                    p_h0 = _buf_ptr(_slot(K_TILES))
                    p_h1 = _buf_ptr(_slot(K_TILES + 1))
                    c_base = (wave_m == fx.Int32(0)).select(
                        fx.Int32(_bidx(p_h0)), fx.Int32(_bidx(p_h1)) - fx.Int32(C_HALF * C_LDS_ROW)
                    )
                else:
                    # Half 0 landed during the last k-tile and the entry fence drained it. Half 1 goes into the
                    # last k-tile's buffer, free past that fence, while the waves of half 0 add theirs.
                    # Without the old C the two buffers, both free past that fence, only stage the sums.
                    p_h0 = _buf_ptr(_slot(K_TILES))
                    p_h1 = _buf_ptr(_slot(K_TILES - 1))
                    if const_expr(C_LOAD):
                        _c_load(p_h1, 1)
                    # Half 1's base is backed off by its first row, so a wave's row offsets stay the tile's.
                    c_base = (wave_m == fx.Int32(0)).select(
                        fx.Int32(_bidx(p_h0)), fx.Int32(_bidx(p_h1)) - fx.Int32(C_HALF * C_LDS_ROW)
                    )
                # Each lane overwrites the bytes it read, so the sums are staged in place.
                vec_c = vec8 if const_expr(accum_c16) else ir.VectorType.get([8], ir.F32Type.get())

                def _c_lds(wm, wn):
                    row_rel = wmb + wm * WMMA_M + lane16
                    col_rel = wnb + wn * WMMA_N + kgrp * 8
                    return _llvm.inttoptr(_PTR3, _raw(c_base + row_rel * fx.Int32(C_LDS_ROW) + col_rel * CEB))

                def _old_c(wm):
                    return [
                        Vec(_llvm.load(vec_c, _c_lds(wm, wn), alignment=16))
                        for wn in range_constexpr(wmma_n_rep)
                    ]

                def _add_stage():
                    # Reads run one fragment row ahead of the adds and in-place stores that consume them.
                    olds = _old_c(0) if const_expr(C_LOAD) else None
                    for wm in range_constexpr(wmma_m_rep):
                        nxt = _old_c(wm + 1) if const_expr(C_LOAD and wm + 1 < wmma_m_rep) else None
                        for wn in range_constexpr(wmma_n_rep):
                            acc = accs[wm * wmma_n_rep + wn]
                            s = _c_sum(acc, olds[wn]).ir_value() if const_expr(C_LOAD) else _raw(acc)
                            _llvm.store(s, _c_lds(wm, wn), alignment=16)
                        olds = nxt
                        rocdl.sched_barrier(0)

                def _store_half(hh, src):
                    # A TDM store does not de-pad, so the padded rows go out as global rows of C_LDS_ROW bytes
                    # whose dim-1 extent stops at tile_n * CEB: the pad bytes fall outside it and are dropped.
                    gt_h = _gv(gC8_base, _c_half_off(hh), (C_ROWS, C_LDS_ROW), (ldc_b4, 1))
                    atom_h = fx.rocdl.make_tdm_atom(
                        gt_h,
                        [n_valid - fx.Int32(hh * C_HALF), fx.Int32(tile_n * CEB)],
                        strides=[ldc_b4, None],
                        num_warps=num_waves,
                        cache_modifier=tdm_store_cache,
                        early_timeout=False,
                    )
                    fx.copy(atom_h, _lv(src, (C_ROWS, C_LDS_ROW), (C_LDS_ROW, 1)), gt_h)

                if const_expr(C_PERSIST):
                    # In flight on the last wave behind a late part: its own share of the next tile's prefetch.
                    PF_OPS = TDM_PW * PRE_KT if const_expr(tdm_deal or num_waves <= 2) else 0
                    c_last = _slot(K_TILES - 1)
                    if const_expr(C_WHOLE):
                        if c_last == fx.Int32(0):
                            tdm_ops.tensor_wait(PF_OPS)
                            gpu.barrier()
                        _add_stage()
                        gpu.barrier()
                        _store_half(0, p_h0)
                    else:
                        if c_last < fx.Int32(2):
                            # One half is late: the waves of the other one add theirs while it lands.
                            first = (c_last == fx.Int32(0)).select(fx.Int32(1), fx.Int32(0))
                            if wave_m == first:
                                _add_stage()
                            tdm_ops.tensor_wait(PF_OPS)
                            gpu.barrier()
                            _store_half(first, _buf_ptr(first))
                            if wave_m != first:
                                _add_stage()
                            gpu.barrier()
                            _store_half(fx.Int32(1) - first, _buf_ptr(fx.Int32(1) - first))
                        else:
                            _add_stage()
                            gpu.barrier()
                            _store_half(0, p_h0)
                            _store_half(1, p_h1)
                elif const_expr(C_WHOLE):
                    _add_stage()
                    gpu.barrier()
                    _store_half(0, p_h0)
                elif const_expr(C_BOTH_EARLY or not C_LOAD):
                    _add_stage()
                    gpu.barrier()
                    _store_half(0, p_h0)
                    _store_half(1, p_h1)
                else:
                    if wave_m == fx.Int32(0):
                        _add_stage()
                    tdm_ops.tensor_wait(0)
                    gpu.barrier()
                    # Half 0 leaves while the waves of half 1 add theirs.
                    _store_half(0, p_h0)
                    if wave_m != fx.Int32(0):
                        _add_stage()
                    gpu.barrier()
                    _store_half(1, p_h1)
            elif const_expr(ACC_IMPL == 2):
                # Each lane's fragment row is 8 contiguous elements of one C row: read, add, write back in place
                # (without the old C: written only).
                _PTR1 = ir.Type.parse("!llvm.ptr<1>")
                vec_c = vec8 if const_expr(accum_c16) else ir.VectorType.get([8], ir.F32Type.get())
                c_lane = fx.Int64(fx.ptrtoint(fx.recast_iter(fx.Int8, arg_c))) + (
                    fx.Int64(g_idx) * fx.Int64(C_GRP_ELEMS)
                    + fx.Int64(blk_n + wmb + lane16) * ldc64
                    + fx.Int64(blk_k + wnb + kgrp * 8)
                ) * fx.Int64(CEB)
                row16_b = ldc64 * fx.Int64(WMMA_M * CEB)

                def _c_glb(wm, wn):
                    return _llvm.inttoptr(
                        _PTR1, _raw(c_lane + row16_b * fx.Int64(wm) + fx.Int64(wn * WMMA_N * CEB))
                    )

                def _old_c_glb(wm):
                    return [
                        Vec(_llvm.load(vec_c, _c_glb(wm, wn), alignment=16))
                        for wn in range_constexpr(wmma_n_rep)
                    ]

                # Loads run one fragment row ahead of the adds and stores that consume them.
                olds = _old_c_glb(0) if const_expr(C_LOAD) else None
                for wm in range_constexpr(wmma_m_rep):
                    nxt = _old_c_glb(wm + 1) if const_expr(C_LOAD and wm + 1 < wmma_m_rep) else None
                    for wn in range_constexpr(wmma_n_rep):
                        acc = accs[wm * wmma_n_rep + wn]
                        s = _c_sum(acc, olds[wn]).ir_value() if const_expr(C_LOAD) else _raw(acc)
                        _llvm.store(s, _c_glb(wm, wn), alignment=16)
                    olds = nxt
                    rocdl.sched_barrier(0)
            elif const_expr(epi_chunk > 1):
                EPI_REP = wmma_m_rep // epi_chunk
                EPI_ROWS = EPI_REP * WMMA_M
                for ch in range_constexpr(epi_chunk):
                    _epi_stage(ch * EPI_REP, (ch + 1) * EPI_REP)
                    gpu.barrier()
                    for i in range_constexpr(m_warp):
                        _epi_store(i * warp_tile_m + ch * EPI_ROWS, EPI_ROWS)
            else:
                _epi_stage(0, wmma_m_rep)
                gpu.barrier()
                _epi_store(0, tile_m)  # one band covering the whole tile
            if const_expr(not (vk_ovl & 2)):
                tdm_ops.tensor_wait(0)
                # Seam barrier: without it the persistent path is not reentrant.
                if persist:
                    gpu.barrier()

        # With a cluster the walk counts whole clusters: cluster c takes cluster tiles
        # c, c + C_STEP, ..., and its peers the adjacent tiles inside each.
        walk = mc_cid if const_expr(MC > 1) else pid
        if persist:
            if const_expr(vk_stagger > 0):
                ST_UNITS = vk_stagger & 1023
                ST_MODE = vk_stagger >> 10
                ST_NG = 2 if ST_MODE < 2 else 4
                if const_expr(ST_MODE % 2 == 0):
                    st_grp = walk % fx.Int32(ST_NG)
                else:
                    st_grp = walk // fx.Int32(max(C_STEP // ST_NG, 1))
                ST_SLEEPS = [127] * (ST_UNITS // 127) + ([ST_UNITS % 127] if ST_UNITS % 127 else [])
                for g_s in range_constexpr(1, ST_NG):
                    if st_grp >= fx.Int32(g_s):
                        for n_s in range_constexpr(len(ST_SLEEPS)):
                            _rocdl.s_sleep(ST_SLEEPS[n_s])
            carry = None
            if const_expr(vk_seam & 2):
                carry = fx.make_rmem_tensor(8, fx.Int32)
                g0, bn0, bk0 = _tile_dec(walk)
                et0 = _i32_table(arg_etab)
                e0 = g0 * fx.Int32(2)
                carry.store(
                    Vec.from_elements([g0, bn0, bk0, et0[e0], et0[e0 + fx.Int32(1)], 0, 0, 0], fx.Int32)
                )
            for _t in range(TILES_PER_WG):
                _one_output_tile(walk + _t * fx.Int32(C_STEP), carry)
            if const_expr(vk_ovl & 2):
                # The last tile's store ops (and its never-consumed prefetch) are still in flight.
                tdm_ops.tensor_wait(0)
            if const_expr(vk_seam & (256 | 512 | 8192)):
                # The asynchronous stores read this workgroup's LDS.
                rocdl.s_wait_asynccnt(0)
        else:
            _one_output_tile(walk)

    # The cluster geometry must reach both the kernel and the launch, or the cluster never forms.
    kernel_grouped_variable_k(
        arg_c,
        arg_a,
        arg_b,
        arg_etab,
        i32_n,
        i32_k,
        value_attrs=({"rocdl.cluster_dims": f"{MC},1,1"} if MC > 1 else None),
    ).launch(
        grid=(PERSIST, 1, 1),
        block=(block, 1, 1),
        stream=stream,
        cluster=((MC, 1, 1) if MC > 1 else None),
    )


# The triton pass was found to silently miscompile bf16 grouped GEMM here, so re-check numerics
# if this is changed.
_launch_grouped_bf16_variable_k.compile_hints["llvm_options"] = {
    "amdgpu-expert-scheduling-mode": True,
}


__all__ = [
    "_launch_grouped_bf16_variable_k",
]
