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

"""The device kernel of grouped_gemm/gfx1250/bf16_variable_k_tdm_flydsl: ``out[g] (+)= a[rows of g].T @ b[rows of g]``
in bf16 or fp16, accumulated in fp32.

``out`` has ``G`` experts of ``N_BLOCKS_N x N_BLOCKS_K`` tiles of ``tile_m x tile_n``; every expert has the same tiles
and its own contraction length, which ``arg_etab`` holds (``tables.py``). A tile is computed by a workgroup of 2 x 2
wave32 waves. The K loop runs over k-tiles of ``tile_k`` rows: the Tensor Data Mover loads the A and the B stage of a
k-tile into one of ``num_buffers`` LDS buffers while the waves multiply the previous one, 32 rows (a sub-step) at a
time. In the code ``n`` is the row and ``k`` the column of an expert's output, ``i32_n`` and ``i32_k`` their counts.

FlyDSL keys its cache on this file and on the files next to it."""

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

# Row pad of the epilogue's C staging in LDS, in 16-bit elements. With dense rows (256 columns = 512 B) the 16
# rows one ds_store_b128 touches all start on the same bank. A TDM store cannot de-pad, so the store reads the
# padded rows whole and the pad columns fall outside its dim-1 extent, which bounds a store's addressing.
C_PAD_E = 8
_WG_BARRIER = -1
LDS_BYTES = 320 * 1024  # of a workgroup


def _i32_table(arg):
    i32_ptr = fx.PointerType.get(elem_ty=fx.Int32.ir_type, address_space=fx.AddressSpace.Global, alignment=4)
    return fx.recast_iter(i32_ptr, arg)


def _group_m_tile_decode(tile, n_blocks_m: int, n_blocks_n: int, group_m: int):
    if const_expr(group_m <= 1):
        return tile // fx.Int32(n_blocks_n), tile % fx.Int32(n_blocks_n)
    n_in_group = fx.Int32(group_m * n_blocks_n)
    gid = tile // n_in_group
    first_m = gid * fx.Int32(group_m)
    rem_m = fx.Int32(n_blocks_m) - first_m
    size_m = (rem_m < fx.Int32(group_m)).select(rem_m, fx.Int32(group_m))
    t = tile % n_in_group
    return first_m + (t % size_m), t // size_m


def _xcd_band_remap(pid, total_tiles: int, num_xcd: int, band: int):
    if const_expr(num_xcd <= 1 or band <= 0):
        return pid
    span = band * num_xcd
    n_full = (total_tiles // span) * span
    if const_expr(n_full == 0):
        return pid
    s = pid // fx.Int32(span)
    r = pid % fx.Int32(span)
    xcd = r % fx.Int32(num_xcd)
    idx = r // fx.Int32(num_xcd)
    remapped = s * fx.Int32(span) + xcd * fx.Int32(band) + idx
    return (pid < fx.Int32(n_full)).select(remapped, pid)


def _xcd_band_remap_int(pid: int, total_tiles: int, num_xcd: int, band: int) -> int:
    """``_xcd_band_remap`` on plain integers, for the trace-time walk plan below."""
    if num_xcd <= 1 or band <= 0:
        return pid
    span = band * num_xcd
    n_full = (total_tiles // span) * span
    if n_full == 0 or pid >= n_full:
        return pid
    s, r = divmod(pid, span)
    return s * span + (r % num_xcd) * band + r // num_xcd


def _band_walk_mult(total: int, per_expert: int, step: int, num_xcd: int, band: int, n_groups: int):
    """``n[slot][expert]``: tiles of walk slot ``slot`` that fall in ``expert``, under ``band``.

    One row per slot of the persistent walk (a cluster where there is one, a workgroup otherwise);
    slot s takes the remapped tiles ``s + step * r``, r over the walk's rounds. Trace time only.
    """
    mult = [[0] * n_groups for _ in range(step)]
    for s in range(step):
        for r in range(total // step):
            mult[s][_xcd_band_remap_int(s + r * step, total, num_xcd, band) // per_expert] += 1
    return mult


def _band_plan_one(mult, n_groups: int, lanes: int, max_words: int):
    """One band's trace-time plan, or ``None`` where it does not fit the closed form.

    ``load(slot) = sum_e n[slot][e] * ktiles[e]``. Where ``n[slot][e]`` depends on ``e`` only
    through ``e % period`` -- it does whenever the band's span divides the walk round, which is the
    case the remap is built for -- the load collapses to ``sum_{u < period} nu[slot][u] *
    bucket[u]``, ``bucket[u]`` summing the k-tiles of the experts congruent to u, so the device
    side costs one term per bucket instead of one per expert. Slots with equal rows have equal
    loads, so only the distinct rows are kept and each takes one lane. ``nu`` goes into trace-time
    words, ``bits`` per slot, which the device reads with a shift and a mask.
    """
    period = next(
        (
            d
            for d in range(1, n_groups + 1)
            if n_groups % d == 0 and all(row[e] == row[e % d] for row in mult for e in range(n_groups))
        ),
        n_groups,
    )
    rows = list(dict.fromkeys(tuple(row[:period]) for row in mult))
    if len(rows) > lanes:
        return None
    bits = 1
    while (1 << bits) - 1 < max(max(r) for r in rows):
        bits *= 2
        if bits > 32:
            return None
    per_word = 32 // bits
    n_words = -(-len(rows) // per_word)
    if n_words > max_words:
        return None
    words = []
    for u in range(period):
        packed = [0] * n_words
        for s, row in enumerate(rows):
            packed[s // per_word] |= row[u] << (bits * (s % per_word))
        # Int32 takes the words signed: a weight in the top slot sets bit 31.
        words.append([w - (1 << 32) if w >> 31 else w for w in packed])
    return {"period": period, "bits": bits, "slots": len(rows), "words": words}


def _vk_band_gate_plan(
    total: int,
    per_expert: int,
    step: int,
    num_xcd: int,
    band_wide: int,
    band_skew: int,
    n_groups: int,
    lanes: int = 32,
    max_words: int = 4,
):
    """Trace-time plan of ``_vk_band_gate_loads``, or ``None`` where the walk does not fit it.

    ``band_wide`` and ``band_skew`` are in walk slots. The plan is a function of the geometry and
    the expert count alone, so every workgroup of the launch gets the same one.
    """
    if total <= 0 or step <= 0 or per_expert <= 0 or total % step or n_groups <= 0:
        return None
    if band_skew <= 0 or band_skew >= band_wide or num_xcd <= 1:
        return None
    bands = []
    for band in (band_wide, band_skew):
        one = _band_plan_one(
            _band_walk_mult(total, per_expert, step, num_xcd, band, n_groups), n_groups, lanes, max_words
        )
        if one is None:
            return None
        bands.append(one)
    fine = bands[0]["period"]
    for b in bands[1:]:
        fine = fine * b["period"] // math.gcd(fine, b["period"])
    # Both periods divide n_groups, so their lcm does too and one bucket pass serves both bands.
    return {"n_groups": n_groups, "fine": fine, "bands": bands}


def _vk_band_gate_loads(plan, ktiles_l, lane):
    """The two bands' modelled makespans: the k-tiles of the busiest walk slot, which the launch waits for.

    ``ktiles_l[j]`` holds the k-tiles of expert ``lane + 32 * j``, as every workgroup reads them from
    the expert table. Returns (wide, narrow) as uniform Int32 -- the same numbers on every workgroup,
    since the inputs and the plan are.
    """
    zero = lane * fx.Int32(0)
    fine = plan["fine"]
    bucket = [zero] * fine
    for e in range(plan["n_groups"]):
        k_e = fx.Int32(rocdl.readlane(T.i32, ktiles_l[e // 32], fx.Int32(e % 32)))
        bucket[e % fine] = bucket[e % fine] + k_e
    out = []
    for band in plan["bands"]:
        period, bits, slots, words = band["period"], band["bits"], band["slots"], band["words"]
        buck = bucket if period == fine else [zero] * period
        if period != fine:
            for u in range(fine):
                buck[u % period] = buck[u % period] + bucket[u]
        per_word = 32 // bits
        shift = (lane & fx.Int32(per_word - 1)) * fx.Int32(bits) if per_word > 1 else zero
        widx = lane >> fx.Int32(max(0, (per_word - 1).bit_length()))
        acc = zero
        for u in range(period):
            w_u = fx.Int32(words[u][0])
            for j in range(1, len(words[u])):
                w_u = (widx == fx.Int32(j)).select(fx.Int32(words[u][j]), w_u)
            acc = acc + ((w_u >> shift) & fx.Int32((1 << bits) - 1)) * buck[u]
        top = fx.Int32(rocdl.readlane(T.i32, acc, fx.Int32(0)))
        for s in range(1, slots):
            v_s = fx.Int32(rocdl.readlane(T.i32, acc, fx.Int32(s)))
            top = (v_s > top).select(v_s, top)
        out.append(top)
    return out[0], out[1]


def _vk_band_gate_pays(wide, narrow, num: int, den: int):
    """i1: the narrow band's modelled makespan is at least ``num / den`` below the wide band's."""
    return fx.Int64(wide - narrow) * fx.Int64(den) >= fx.Int64(wide) * fx.Int64(num)


def _vk_band_skewed(rows_skewed, wide, narrow, num: int, den: int):
    """The narrow band's test: the rows are skewed **and** the band pays for itself on the walk.

    A conjunction, so the launches that take the narrow band can only be fewer than under the rows
    test alone: a call either walks as it does today or falls back to the wide band, which is the
    schedule the key was tuned on.
    """
    return rows_skewed & _vk_band_gate_pays(wide, narrow, num, den)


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
    # Experts, the tiles of one, and the elements of one expert's output.
    G: Constexpr[int],
    N_BLOCKS_N: Constexpr[int],
    N_BLOCKS_K: Constexpr[int],
    C_GRP_ELEMS: Constexpr[int],
    # The output tile, the k-tile and the LDS buffers of the pipeline.
    tile_m: Constexpr[int],
    tile_n: Constexpr[int],
    tile_k: Constexpr[int],
    num_buffers: Constexpr[int],
    is_f16: Constexpr[int],
    # The tiles are dealt over the num_xcd XCDs in bands of xcd_band.
    num_xcd: Constexpr[int],
    xcd_band: Constexpr[int],
    # 1: no arbitration stall after a WMMA.
    wmma_b2b: Constexpr[int],
    # 1: the last sub-step of a k-tile runs between the signal and the wait of the k-tile's closing barrier.
    split_bar: Constexpr[int],
    # Persistent workgroups. 0: one workgroup per output tile. > 0: exactly `persist` workgroups, each walking
    # TOTAL_TILES // persist >= 2 tiles; each tile's epilogue issues the next tile's first two k-tiles into the ring slots
    # past the C staging. Needs head_pipe.
    persist: Constexpr[int],
    # The epilogue stages and stores C in this many bands of rows; it divides the fragment rows of a wave. A
    # band's dim-0 extent goes negative on a short tail and the descriptor field is unsigned, where a negative value is the
    # FULL window, so every extent is clamped.
    epi_chunk: Constexpr[int],
    # 1: the stage-closing LDS wait of a deferred last sub-step is emitted after the k-tile's
    #    closing fence, so the scheduler cannot hoist it above the in-body sub-steps' matrix ops.
    # 2: 1, and each sub-step's fragment reads are issued one per matrix op at the head of the
    #    previous sub-step's run, one scheduling region per sub-step, with the running sub-step's
    #    fragments held live to the end of its run: otherwise the allocator hands the reads registers that an
    #    in-flight WMMA still reads, and expert scheduling covers each such overwrite with a full wait.
    lds_cosched: Constexpr[int],
    # With head_pipe: workgroup clusters of mc_m x mc_n output tiles of ONE expert, with TDM multicast: peers on one
    # row of tiles share the A block, peers on one column the B block. All tiles of an expert have the same K range, so
    # peers agree on the k-tile count and on every load's extent. They meet at the start of every tile.
    mc_m: Constexpr[int],
    mc_n: Constexpr[int],
    # > 0 (needs lds_cosched 2, split_bar, 4 buffers and a cluster): the next k-tile's sub-step-0 fragments are read
    # inside this k-tile's barrier window, after the first `head_pipe` deferred matrix ops and the barrier wait, and carried
    # into the next k-tile; the steady loop runs whole ring rotations so every slot address is a loop-invariant register.
    # The A and B stages are loaded in two halves each, one per wave, and a steady k-tile's load is issued between the
    # matrix ops of its first run.
    head_pipe: Constexpr[int],
    # The seam between two tiles of a persistent workgroup; each level includes those below. It moves matrix ops,
    # staging writes and table reads, never an address, an extent or an accumulation order.
    # 1: the tile decode is carried over from the previous tile, which computes it behind its first head read (past the
    #    prologue barriers, which would wait for its table read); the head of a tile's first k-tile is read in first-use
    #    order and each matrix op waits for its own fragments only.
    # 2 (whole output tiles, 512-column tiles of 2 x 256, epi_chunk > 1, no accum): the last k-tile's deferred sub-step is
    #    dealt between the conversion and staging writes of the epilogue. C leaves through the vector memory path: each
    #    wave stages its own sub-tile, one block of 16 rows at a time, in a private LDS region past the ring, reads every
    #    block back row-major and stores it with full-line, non-temporal global stores one step later, the last two blocks
    #    by asynchronous LDS-to-global stores, so there is no staging barrier and no TDM store. The next tile's k-tiles 0
    #    and 1 are issued as soon as their ring slots are free, 2 and 3 at the epilogue fence. The per-tile cluster
    #    barrier is split: a workgroup signals it at its epilogue fence and the next tile only waits for it.
    # 3: every next-tile k-tile goes out at the first k-tile head at which its ring slot is free: the heads of the last three
    #    k-tiles issue the next tile's k-tiles (K_TILES + j) % 4, j = 0, 1, 2, the epilogue the fourth, dealt between
    #    matrix ops without a branch, and the next tile waits for all four at its prologue fence.
    # 4: a fragment's staging write follows its conversion by 6 epilogue slots instead of 2, so fewer staging writes wait
    #    for every VALU write in flight.
    vk_seam: Constexpr[int],
    # > 0 (needs persist): every other walk starts its first tile this many 64-clock `s_sleep` units later, so that
    # the two groups reach their tile seams, and their C write-back bursts, out of phase.
    vk_stagger: Constexpr[int],
    # How C is stored. 0: overwritten in the operands' dtype. 1: `out[g] += sum`, the old C coming through LDS: TDM
    # loads of two row halves (the first during the last k-tile, into the buffer it does not read), the sum staged in place
    # over them and TDM-stored. 2: the same, every lane reading its fragments of the old C from global memory into
    # registers and writing the sums back, no LDS. 5 / 6: the store of 1 / 2 without the old C, for the first write of a
    # step into an fp32 buffer nobody cleared.
    accum: Constexpr[int],
    # The dtype of C under `accum`. 0: fp32. 1: the operands'; the sum is rounded once, and with `accum` 1 a tile
    # that fits one ring buffer comes in whole during the last k-tile.
    accum_c16: Constexpr[int],
    # > 0: the XCD band the walk takes when an expert holds more than 1.25x the mean rows *and* the walk model says
    # that this narrow band takes at least VK_BAND_GAIN_NUM / VK_BAND_GAIN_DEN off the busiest walk slot; xcd_band otherwise.
    # Under skewed routing a cluster's time is the rows of the experts its walk visits, and a band of B / mc cluster tiles
    # keeps a cluster on B / (2 mc) consecutive tiles per span, so a wide band hands the heavy experts to a few clusters; at
    # near-balanced routing the wide band's L2 locality wins. The rows test alone cannot tell the two apart, so the gate also
    # replays the walk: `n[slot][expert]` is a trace-time matrix (`_vk_band_gate_plan`), and the k-tiles of the busiest slot
    # under each band come out of a bucket sum of the expert table, the same for every workgroup. Both bands permute the
    # same tiles.
    xcd_band_skew: Constexpr[int],
    # 1 (needs persist): when an expert holds more than 1.25x the mean rows (the `xcd_band_skew` test), the walk's
    # expert slots are dealt longest first. The band taken then must keep every walk on one position per round
    # (its span divides the round), so the tiles slot s holds past whole rounds land on the same walks for every s
    # of one class s % P, P = round / gcd(round, tiles per expert): a walk's time is a constant plus or minus the
    # k-tiles of one class. The experts, by rows descending, each join the class with the fewest k-tiles so far
    # (then the fewest members, then the lowest class) that is not full, and member n of class q takes slot
    # q + n * P. The order is read from the expert table, the same for every workgroup. The slots are a permutation of
    # whole experts.
    skew_lpt: Constexpr[int],
    # The GPU's index: a compiled launcher runs on the GPU of its first launch only.
    device: Constexpr[int],
):
    WMMA_M = WMMA_N = 16
    WMMA_K = 32
    WAVE = 32
    EB = 2
    K_WS = tile_k // WMMA_K
    warp_tile_m = tile_m // 2
    warp_tile_n = tile_n // 2
    wmma_m_rep = warp_tile_m // WMMA_M
    wmma_n_rep = warp_tile_n // WMMA_N
    n_acc = wmma_m_rep * wmma_n_rep
    block = 4 * WAVE
    TILES_PER_EXPERT = N_BLOCKS_N * N_BLOCKS_K
    TOTAL_TILES = G * TILES_PER_EXPERT
    PERSIST = persist if persist else TOTAL_TILES
    TILES_PER_WG = TOTAL_TILES // PERSIST
    # The configurations below are the ones `config.py` hands out; the code is written for these combinations only.
    ok = [
        tile_k % WMMA_K == 0 and warp_tile_m % WMMA_M == 0 and warp_tile_n % WMMA_N == 0,
        num_buffers >= 2 and K_WS >= 2 and wmma_m_rep % epi_chunk == 0,
        lds_cosched in (0, 1, 2) and (lds_cosched < 2 or 2 * (wmma_m_rep + wmma_n_rep) < n_acc),
        (head_pipe > 0) == (mc_m * mc_n > 1),
        bool(persist) or not (vk_seam or vk_stagger or xcd_band_skew or skew_lpt),
        accum in (0, 1, 2, 5, 6) and (not accum or epi_chunk == 1),
        not persist
        or (head_pipe > 0 and accum in (0, 1, 5) and TOTAL_TILES % persist == 0 and TILES_PER_WG >= 2),
        vk_seam in (0, 1, 2, 3, 4),
        vk_seam < 2 or (not accum and epi_chunk > 1 and tile_n == 256),
        vk_stagger < 1024,
    ]
    if head_pipe:
        ok += [
            lds_cosched == 2 and bool(split_bar) and num_buffers == 4,
            tile_m == tile_n and tile_k % 2 == 0,
            mc_m in (2, 4) and mc_n in (2, 4),
            N_BLOCKS_N % mc_m == 0 and N_BLOCKS_K % mc_n == 0 and PERSIST % (mc_m * mc_n) == 0,
            num_xcd == 1 or xcd_band % (mc_m * mc_n) == 0 and xcd_band_skew % (mc_m * mc_n) == 0,
            head_pipe + 2 * (wmma_m_rep + wmma_n_rep) <= n_acc,
        ]
    if not all(ok):
        raise ValueError(f"not a configuration of this kernel: check {ok.index(False)} failed")
    NB1 = num_buffers - 1
    MC = mc_m * mc_n

    def _pow2(v):
        return v > 0 and v & (v - 1) == 0

    C_TOTAL = TOTAL_TILES // MC
    C_PER_EXPERT = TILES_PER_EXPERT // MC
    C_STEP = PERSIST // MC
    LPT_P = 1
    if skew_lpt:
        lpt_step, lpt_per = C_STEP, C_PER_EXPERT
        lpt_span = (xcd_band_skew or xcd_band) // MC * num_xcd
        if not (num_xcd > 1 and 0 < lpt_span <= lpt_step * TILES_PER_WG):
            lpt_span = 1
        lpt_p = lpt_step // math.gcd(lpt_step, lpt_per)
        # The class key packs (k-tiles << 10) | (members << 5) | class and the order holds an expert per byte: past 32
        # classes, 32 members per class or 256 experts the walk keeps its plain order.
        if lpt_p <= 32 and G // lpt_p <= 32 and G <= 256:
            LPT_P = lpt_p
    # The narrow band's gate (see `xcd_band_skew`): the k-tile floor of the k-loop's `K_TILES`, the row
    # cap that keeps a walk slot's k-tiles inside Int32, and the walk plan the two bands are weighed on.
    # No plan (a walk the closed form does not cover) leaves the rows test alone.
    GATE_KT_MIN = NB1 + 1 if persist else NB1
    GATE_RMAX = ((1 << 15) - 1) * tile_k
    gate_plan = (
        _vk_band_gate_plan(
            C_TOTAL,
            C_PER_EXPERT,
            C_STEP,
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

    LDS_A_ROW = tile_m * EB + 32
    LDS_B_ROW = tile_n * EB + 32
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
    # vk_seam 2: per-wave staging past the ring, WS_NSUB blocks of 16 rows; the pad keeps both the
    # fragment-layout writes and the row-major reads at two LDS cycles per 128-bit access.
    WS_NSUB = 2
    WS_RB = (warp_tile_n + C_PAD_E) * EB
    WS_SUB = WMMA_M * WS_RB
    WS_WAVE = WS_NSUB * WS_SUB
    ARENA_TOT = (ARENA_B + 4 * WS_WAVE) if vk_seam >= 2 else ARENA_B
    if ARENA_TOT > LDS_BYTES:
        raise ValueError(f"the LDS arena of {ARENA_TOT} bytes exceeds the {LDS_BYTES} of a workgroup")
    if persist and C_PITCHES != 2:
        raise ValueError(f"persist needs a C staging of two ring slots, not {C_PITCHES}")
    # k-tiles the epilogue prefetches for the next tile, and TDM ops one wave issues for the C store.
    PRE_KT = 2 if persist else 1
    EPI_OPS = (epi_chunk * 2) if epi_chunk > 1 else 1
    ACC_IMPL = accum & 3  # the way C takes under `accum`: 1 = LDS and TDM, 2 = registers
    C_LOAD = bool(accum) and not (accum & 4)  # the old C is read and added
    # The k-loop knobs (head_pipe, the cluster) leave the old C alone: its early load is issued at the
    # last k-tile's head, past the last in-loop fence, by a plain TDM load. Under `persist` a 16-bit C through LDS
    # sits in the C staging slots, clear of the next tile's prefetch (C_PERSIST below), and its TDM stores read them
    # as the overwrite's do.
    CEB = EB if accum_c16 else 4  # bytes per element of C under `accum`
    # accum 1: a half is C_HALF rows of the old C, padded like the stage rows; each fits one ring buffer, and
    # the two warp rows split the tile along the same line, so a wave reads, adds and stages within one half.
    C_LDS_ROW = tile_n * CEB + 32
    C_HALF = tile_m // 2
    C_WHOLE = bool(accum_c16) and tile_m * C_LDS_ROW <= PITCH
    C_ROWS = tile_m if C_WHOLE else C_HALF  # rows of the old C per TDM load and store
    # A 16-bit C in two halves with three buffers or more: past the fence ahead of the last k-tile two buffers are
    # free, so both halves come in during that k-tile, and none is left to load after the k-loop.
    C_BOTH_EARLY = bool(accum_c16) and accum == 1 and not C_WHOLE and num_buffers >= 3 and not persist
    # Under `persist` part p of the old C (the whole tile, or half p) sits in ring slot p, inside the C staging
    # region that BUF_SHIFT keeps clear of the next tile's prefetch. A part comes in at the last k-tile's head
    # unless that k-tile reads its slot (K_TILES % num_buffers decides, uniform per tile), else past the entry
    # fence, ahead of the prefetch.
    C_PERSIST = bool(accum == 1 and persist)
    C_NS = 1 if C_WHOLE else 2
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
        ldc64 = fx.Int64(i32_k)

        tid = fx.Int32(fx.thread_idx.x)
        wave = rocdl.readfirstlane(T.i32, tid // WAVE)
        lane = tid % WAVE
        lane16 = lane % 16
        kgrp = lane // 16
        l8 = lane % 8
        hi8 = lane16 // 8
        wave_m = wave % 2
        wave_n = wave // 2

        pid = fx.Int32(fx.block_idx.x)
        mc_lx = mc_ly = mc_a_pat = mc_b_pat = None
        if const_expr(head_pipe):
            mc_cid = pid // fx.Int32(MC)
            mc_lid = pid - mc_cid * fx.Int32(MC)
            mc_lx = mc_lid % fx.Int32(mc_m)
            mc_ly = mc_lid // fx.Int32(mc_m)
            # The peers (self included) that issue the same A / B load; the hardware's flat id in
            # the cluster is lx + ly * mc_m. Masks are workgroup-uniform and symmetric: every peer
            # a mask names computes the same mask, so each multicast load has exactly one matching
            # load per peer.
            mc_a_pat = fx.Int32(MC_A_PAT)
            mc_a_pat = mc_a_pat << mc_lx
            mc_b_pat = fx.Int32(MC_B_PAT)
            mc_b_pat = mc_b_pat << (fx.Int32(mc_m) * mc_ly)

        dl_pat = None
        if const_expr(head_pipe):
            DL_ROWS = tile_k // 2
            dl_b = wave // fx.Int32(2)
            dl_part = wave - dl_b * fx.Int32(2)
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
            pa_ = mc_a_pat if const_expr(mc_a_pat is not None) else fx.Int32(0)
            pb_ = mc_b_pat if const_expr(mc_b_pat is not None) else fx.Int32(0)
            dl_pat = pa_ + dl_b * (pb_ - pa_)

        band_skewed = sel_c = lpt_words = None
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

            sel_c = _band_consts(C_TOTAL, MC) if const_expr(head_pipe) else None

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
            sel = sel_c if const_expr(xcd_band_skew) else None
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
            mp, kp = _group_m_tile_decode(lc, N_BLOCKS_N // mc_m, N_BLOCKS_K // mc_n, 16 // mc_m)
            bn = mp * fx.Int32(mc_m) + mc_lx
            bk = kp * fx.Int32(mc_n) + mc_ly
            return g, bn, bk

        def _tile_dec(tile_raw):
            if const_expr(head_pipe):
                return _cluster_tile(tile_raw)
            tile = _remap(tile_raw, TOTAL_TILES, 1)
            g = _expert(rocdl.readfirstlane(T.i32, tile // fx.Int32(TILES_PER_EXPERT)))
            bn, bk = _group_m_tile_decode(tile % fx.Int32(TILES_PER_EXPERT), N_BLOCKS_N, N_BLOCKS_K, 16)
            return g, bn, bk

        def _one_output_tile(tile_raw, carry=None):
            if const_expr(carry is not None):
                # This tile's decode, done by the previous tile's `_next_dec()`:
                # (g, blk_n_idx, blk_k_idx, m_start, m_len).
                cv = carry.load()
                g_idx = rocdl.readfirstlane(T.i32, cv[0])
                blk_n_idx = rocdl.readfirstlane(T.i32, cv[1])
                blk_k_idx = rocdl.readfirstlane(T.i32, cv[2])
            elif const_expr(head_pipe):
                # `tile_raw` counts whole clusters.
                g_idx, blk_n_idx, blk_k_idx = _cluster_tile(tile_raw)
            else:
                tile = _remap(tile_raw, TOTAL_TILES, 1)
                g_idx = _expert(rocdl.readfirstlane(T.i32, tile // fx.Int32(TILES_PER_EXPERT)))
                local = tile % fx.Int32(TILES_PER_EXPERT)
                blk_n_idx, blk_k_idx = _group_m_tile_decode(local, N_BLOCKS_N, N_BLOCKS_K, 16)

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
                # Same clamp for every peer, so the (never consumed) last prefetch still pairs.
                nxt_raw = tile_raw + fx.Int32(C_STEP)
                nxt_raw = (nxt_raw > fx.Int32(C_TOTAL - 1)).select(fx.Int32(C_TOTAL - 1), nxt_raw)
                g2, bn2_idx, bk2_idx = _cluster_tile(nxt_raw)
                e2 = g2 * fx.Int32(2)
                if const_expr(vk_seam):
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

            # (vk_seam computes it after the tile's prologue barriers, which would wait for its table read.)
            nxt_dec = _next_dec() if const_expr(persist and not vk_seam) else None

            arena = fx.SharedAllocator(static=False)
            arena.allocate(ARENA_TOT)
            base_ptr = arena.base_ptr

            def _bidx(p):
                return fx.Int64(fx.ptrtoint(p))

            def _buf_ptr(s):
                return fx.add_offset(base_ptr, s * PITCH)

            # Identity when `persist == 0`; otherwise a CONSTANT shift, so every tile starts its
            # k-loop past the C staging and the epilogue's C staging -- always at the arena base,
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
                    pad_amount=32,
                    cache_modifier=0,
                    early_timeout=mask is None,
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
                    # C_LDS_ROW apart. Whole tiles only (`entry.py` checks it), so the window lies inside
                    # the allocation. The last wave issues it past the last fence that counts operand loads, so
                    # its TENSORcnt holds these alone.
                    if wave == 3:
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
            if const_expr(head_pipe):
                dl_col = rocdl.readfirstlane(T.i32, blk_n_eff + dl_b * (blk_k_eff - blk_n_eff))

            def issue(s, kt, dec=None):
                pa = _buf_ptr(s)
                ms, ml, bne, bke = dec if dec is not None else (m_start, m_len, blk_n_eff, blk_k_eff)
                if const_expr(head_pipe):
                    _issue_dealt(pa, kt, ms, ml, bne, bke, dl_col if const_expr(dec is None) else None)
                else:
                    _issue_pair(pa, kt, ms, ml, bne, bke)

            def _issue_pair(pa, kt, ms, ml, bne, bke):
                m_off = fx.Int32(ms) + fx.Int32(kt) * fx.Int32(tile_k)
                rem = ml - fx.Int32(kt) * fx.Int32(tile_k)
                rem = (rem < fx.Int32(0)).select(fx.Int32(0), rem)
                m_off64 = fx.Int64(m_off)
                if wave == 0:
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
                if wave == 1:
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

            def _rmem(v):
                t = fx.make_rmem_tensor(8, fx.Int32)
                t.store(v)
                return t

            DS_A = DS_B = 2
            KS_DS = wmma_m_rep * DS_A + wmma_n_rep * DS_B

            def _load_ks(addrs, ks):
                a_addr, b_addr = addrs
                act = [
                    _rmem(_frag(a_addr, LDS_A_ROW, ks * WMMA_K, wm * WMMA_M * EB))
                    for wm in range_constexpr(wmma_m_rep)
                ]
                wt = [
                    _rmem(_frag(b_addr, LDS_B_ROW, ks * WMMA_K, wn * WMMA_N * EB))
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
                    ring = [_load_ks(addrs, 0), None]
                    rocdl.sched_dsrd(KS_DS)
                    rocdl.sched_barrier(0)
                    for ks in range_constexpr(K_WS):
                        load_ks = ks + 1
                        # Only this sub-step's reads are in flight here.
                        rocdl.s_wait_dscnt(0)
                        if const_expr(ks == 0 and (prefetch_kt is not None or c_load is not None)):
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
                cur = _load_ks(addrs, 0)
                for ks in range_constexpr(K_WS):
                    nxt = _load_ks(addrs, ks + 1) if const_expr(ks + 1 < K_WS) else None
                    if const_expr(lds_cosched == 1 and ks >= n_mma):
                        late_waits.append(KS_DS if const_expr(nxt is not None) else 0)
                    else:
                        rocdl.s_wait_dscnt(KS_DS if const_expr(nxt is not None) else 0)
                    if const_expr(ks == 0 and (prefetch_kt is not None or c_load is not None)):
                        _issue_ks0(prefetch_kt, c_load)
                    if const_expr(ks < n_mma):
                        _mma_ks(cur)
                    if const_expr(nxt is not None):
                        cur = nxt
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
            # `persist` peels steady k-tile 0, so it keeps one more.
            KT_MIN = NB1 + 1 if const_expr(persist) else NB1
            k_tiles_raw = (m_len + fx.Int32(tile_k - 1)) // fx.Int32(tile_k)
            K_TILES = (k_tiles_raw < fx.Int32(KT_MIN)).select(fx.Int32(KT_MIN), k_tiles_raw)

            # Every peer walks the same number of tiles, each with the same K_TILES (same expert), so
            # every cluster barrier below is taken the same number of times by all of them.
            if const_expr(vk_seam >= 2):
                # Past the first tile the signal was given at the previous tile's epilogue fence.
                if tile_raw < fx.Int32(C_STEP):
                    _cluster.cluster_barrier()
                else:
                    _cluster.cluster_wait()
            elif const_expr(head_pipe):
                _cluster.cluster_barrier()
            for i in range_constexpr(NB1):
                if persist and i < PRE_KT:
                    # `tile_raw < PERSIST` is exactly `_t == 0` and is workgroup-uniform.
                    if tile_raw < fx.Int32(C_STEP):
                        issue(_slot(i), i)
                elif const_expr(not persist):
                    issue(_slot(i), i)
            if const_expr(vk_seam >= 2):
                # Every later tile finds its k-tiles 0..3 issued by the previous tile's epilogue.
                if tile_raw < fx.Int32(C_STEP):
                    for i in range_constexpr(PRE_KT, num_buffers):
                        issue(_slot(i), i)
            n_steady = K_TILES - fx.Int32(NB1)

            if const_expr(vk_seam >= 2):
                # In flight: k-tiles 0..3 and nothing behind them; in-order retirement. From level 3 they were
                # issued in the order the previous tile's slots freed, so k-tile 0 may not be the first: wait for
                # all four.
                _fence(outstanding=0 if const_expr(vk_seam >= 3) else TDM_PW * NB1)
            elif const_expr(persist):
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

            def _load_into(addrs, dst):
                act, wt = dst
                for wm in range_constexpr(wmma_m_rep):
                    act[wm].store(_frag(addrs[0], LDS_A_ROW, 0, wm * WMMA_M * EB))
                for wn in range_constexpr(wmma_n_rep):
                    wt[wn].store(_frag(addrs[1], LDS_B_ROW, 0, wn * WMMA_N * EB))

            def _load_into_first_use(addrs, dst):
                # MMA_ORDER's first row needs A fragment 0 and every B fragment, each later row one
                # more A fragment.
                act, wt = dst
                act[0].store(_frag(addrs[0], LDS_A_ROW, 0, 0))
                rocdl.sched_barrier(0)
                for wn in range_constexpr(wmma_n_rep):
                    wt[wn].store(_frag(addrs[1], LDS_B_ROW, 0, wn * WMMA_N * EB))
                    rocdl.sched_barrier(0)
                for wm in range_constexpr(1, wmma_m_rep):
                    act[wm].store(_frag(addrs[0], LDS_A_ROW, 0, wm * WMMA_M * EB))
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
                # `issue_fn` (vk_seam 3, with prefetch_kt None): an issue dealt into the first run instead.
                # `c_load` (`accum` 1, last k-tile): the early load of the old C, issued at sub-step 0.
                ring = [head, None]
                for ks in range_constexpr(K_WS):
                    load_ks = ks + 1
                    if const_expr(not (first and ks == 0)):
                        rocdl.s_wait_dscnt(0)
                    if const_expr(ks == 0 and issue_fn is not None):
                        _hp_run_issue(addrs, ring, None, issue_fn)
                    elif const_expr(ks == 0 and prefetch_kt is not None):
                        _hp_run_issue(addrs, ring, prefetch_kt)
                    else:
                        if const_expr(ks == 0 and c_load is not None):
                            rocdl.sched_barrier(0)
                            c_load()
                            rocdl.sched_barrier(0)
                        if const_expr(load_ks < K_WS):
                            ring[load_ks % 2] = _load_ks(addrs, load_ks)
                        if const_expr(ks < K_WS - 1):
                            _mma_ks(ring[ks % 2])
                            if const_expr(load_ks < K_WS):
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
                    _load_into(nxt_addrs, head)
                _mma_ks_range(tail, head_pipe, n_acc)
                if const_expr(nxt_addrs is not None):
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
                if const_expr(vk_seam):
                    _load_into_first_use(SLOT_ADDRS[_slot(0)], HEAD)
                else:
                    _load_into(SLOT_ADDRS[_slot(0)], HEAD)
                rocdl.sched_barrier(0)
            if const_expr(vk_seam):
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

            if const_expr(persist):
                # Steady k-tile 0 (K_TILES >= NB1 + 1) issues nothing: its prefetch target and the
                # remaining prologue slot are the C staging. Its fence retires everything (k-tile 1 and
                # this wave's store ops), and the barrier makes every wave's store complete, before
                # k-tiles NB1 - 1 and NB1 are issued; from k-tile 1 on the ring runs as usual.
                tail0 = _hp_ktile(SLOT_ADDRS[_slot(0)], None, HEAD, first=bool(vk_seam))
                KT_PEEL = 1
                if const_expr(vk_seam >= 2):
                    # k-tiles 2 and 3 are already in flight (issued by the previous epilogue / the prologue).
                    _hp_fence(tail0, TDM_PW * (num_buffers - 2), SLOT_ADDRS[_slot(1)], HEAD)
                else:
                    _hp_fence(tail0, 0, SLOT_ADDRS[_slot(1)], HEAD, late=(NB1 - 1, NB1))
                n_st = n_steady - fx.Int32(KT_PEEL)
                n_rot = n_st // fx.Int32(num_buffers)
                for it in range(n_rot):
                    prev = None
                    for r in range_constexpr(num_buffers):
                        kt_r = it * num_buffers + (r + KT_PEEL)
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
                        prev = _steady_hp(kt_r, SLOT_ADDRS[_slot(r)], SLOT_ADDRS[_slot(r + 1)], prev)
                n_done = n_rot * fx.Int32(num_buffers)
                for kr in range(n_steady - n_done):
                    kt = n_done + kr
                    _steady_ktile(kt)
            else:
                for kt in range(n_steady):
                    _steady_ktile(kt)

            last_tail = None
            dec2 = None
            if const_expr(vk_seam >= 2):
                # The next tile's k-tiles 0 and 1 land in slots 2 and 3 (BUF_SHIFT), which hold this tile's
                # k-tiles K_TILES - 4 and K_TILES - 3 when K_TILES % 4 == 0 (both read before the
                # second-to-last k-tile's fence) and K_TILES - 3 and K_TILES - 2 when K_TILES % 4 == 3
                # (both read before the last one's); otherwise one of them is the last k-tile's.
                dec2 = nxt_dec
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

                if const_expr(vk_seam >= 3):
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
                    if const_expr(vk_seam == 2 and j == NB1 - 2):
                        if pre_a:
                            _pre_issue()
                    if const_expr(vk_seam == 2 and j == NB1 - 1):
                        if pre_b:
                            _pre_issue()
                    if const_expr(vk_seam >= 3):
                        tail = _hp_ktile(_addrs(kt), None, HEAD, issue_fn=lambda j=j: _issue_rt(j))
                    else:
                        c_load = _c_early(kt) if const_expr(accum == 1 and j == NB1 - 1) else None
                        tail = _hp_ktile(_addrs(kt), None, HEAD, c_load=c_load)
                    if const_expr(vk_seam >= 3 and j < 2):
                        # In flight: this tile's k-tiles behind this one, then the next tile's issued so far.
                        _hp_fence(tail, TDM_PW * 2, _addrs(kt + 1), HEAD)
                    elif const_expr(vk_seam >= 2 and j == NB1 - 2):
                        _hp_fence(tail, (pre_a, TDM_PW * PRE_KT, pre_not_a, 0), _addrs(kt + 1), HEAD)
                    elif const_expr(j < num_buffers - 2):
                        _hp_fence(tail, TDM_PW * (num_buffers - 3 - j), _addrs(kt + 1), HEAD)
                    elif const_expr(vk_seam >= 2):
                        last_tail = tail
                    else:
                        _mma_ks(tail)
                elif const_expr(split_bar):
                    c_load = _c_early(kt) if const_expr(accum == 1 and j == NB1 - 1) else None
                    tail = compute_ktile(buf, None, defer_last=True, c_load=c_load)
                    if const_expr(j < num_buffers - 2):
                        _vk_split_fence(tail, TDM_PW * (num_buffers - 3 - j))
                    else:
                        _mma_ks(tail)
                else:
                    _fence(outstanding=TDM_PW * (num_buffers - 2 - j))
                    c_load = _c_early(kt) if const_expr(accum == 1 and j == NB1 - 1) else None
                    compute_ktile(buf, None, c_load=c_load)

            # epilogue: out[g] tile, both output axes clamped
            if const_expr(vk_seam >= 2):
                # Read where each chunk is staged, after its last matrix ops.
                accs = None
            else:
                accs = [c_frags[idx].load() for idx in range_constexpr(n_acc)]
            # vk_seam 2: the next tile's k-tiles 0 and 1 may be in flight; they are not in the staging.
            # vk_seam 3: the three issued at the drain heads.
            _fence(
                outstanding=TDM_PW * (3 if const_expr(vk_seam >= 3) else PRE_KT)
                if const_expr(vk_seam >= 2)
                else 0
            )
            if const_expr(C_PERSIST):
                # The part of the old C in the slot the last k-tile read, ahead of the next tile's prefetch so that
                # the last wave's TENSORcnt retires it first.
                c_last = _slot(K_TILES - 1)
                for p in range_constexpr(C_NS):
                    if c_last == fx.Int32(p):
                        _c_load(_buf_ptr(p), p)
            if const_expr(vk_seam >= 2):
                # The fence's barrier put every wave past the k-loop; the next tile waits for this signal.
                if tile_raw + fx.Int32(C_STEP) < fx.Int32(C_TOTAL):
                    _cluster.cluster_signal_once_per_wg()
            if const_expr(vk_seam >= 2):
                # Every wave is past its last ring read, so all four slots may be refilled: the next tile's
                # k-tiles 2 and 3 go out behind its k-tiles 0 and 1, riding the first two blocks' matrix ops.
                rocdl.sched_barrier(0)
                if const_expr(vk_seam < 3):
                    if pre_epi:
                        _pre_issue()
                rocdl.sched_barrier(0)
                VB_BLK = 1
                VB_MMA = VB_BLK * wmma_n_rep
                _mma_ks_range(last_tail, 0, VB_MMA)
                if const_expr(vk_seam >= 3):
                    _issue_rt(3)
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
                NF = n_acc
                ws_wave = fx.Int32(ARENA_B) + wave * fx.Int32(WS_WAVE)
                st_lane = ws_wave + lane16 * fx.Int32(WS_RB) + kgrp * fx.Int32(16)
                ld_lane = fx.Int32(_bidx(base_ptr)) + ws_wave + kgrp * fx.Int32(WS_RB) + lane16 * fx.Int32(16)
                # Whole tiles: the row stride is the tiles' columns, known here,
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

                # Step s, slot k: matrix op of block s + VB_BLK, conversion of block s, staging write of
                # fragment 8 s + k - 2, store of row pair k of block s - 2 - VDL; the step closes with the
                # read-back of block s - 1, whose last staging write was this step's slot 1.
                VDL = 1
                NB_ = wmma_m_rep
                FPB = wmma_n_rep
                NAS = WS_NSUB
                # The staging write follows its conversion by this many slots.
                EPI_LAG_B = 6 if const_expr(vk_seam >= 4) else 2
                cvt = {}
                rdv = {}

                def _stage(h, wm, wn):
                    fx.ptr_store(
                        h.bitcast(fx.Int8),
                        base_ptr + (st_lane + fx.Int32((wm % WS_NSUB) * WS_SUB + wn * WMMA_N * EB)),
                    )

                def _ld_addr(j):
                    return ld_lane + fx.Int32(_ld_off(j))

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
                        if const_expr(0 <= fs < NF):
                            wm, wn = MMA_ORDER[fs]
                            _stage(cvt.pop(fs), wm, wn)
                        bs = s - 2 - VDL
                        if const_expr(0 <= bs < NB_ - NAS):
                            j = bs * FPB + k
                            _llvm.store(
                                rdv.pop(j),
                                _llvm.inttoptr(_PTR1, _raw(_g_addr(j))),
                                alignment=16,
                                nontemporal=True,
                            )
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
                        rocdl.s_wait_dscnt(max(0, min(FPB - EPI_LAG_B, NF - (bl + 1) * FPB)))
                        _llvm.fence(_llvm.AtomicOrdering.acq_rel, syncscope="wavefront")
                        for k in range_constexpr(FPB):
                            j = bl * FPB + k
                            _rocdl.global_store_async_from_lds_b128(
                                _llvm.inttoptr(_PTR1, _raw(_g_addr(j))), _lds_p(_ld_addr(j)), 0
                            )
                        rocdl.sched_barrier(0)
                return

            if const_expr(persist):
                dec2 = nxt_dec if const_expr(nxt_dec is not None) else _next_dec()
                if const_expr(vk_seam):
                    dec2 = (rocdl.readfirstlane(T.i32, dec2[0]), rocdl.readfirstlane(T.i32, dec2[1])) + tuple(
                        dec2[2:]
                    )
            if persist:
                # Ahead of the store ops, so the next tile can wait for these alone (in-order TENSORcnt).
                for pk in range_constexpr(PRE_KT):
                    issue(_slot(pk), pk, dec=dec2[:4])
            if const_expr(carry is not None):
                carry.store(
                    Vec.from_elements([dec2[4], dec2[5], dec2[6], dec2[0], dec2[1], 0, 0, 0], fx.Int32)
                )
            c_off = fx.Int64(g_idx) * fx.Int64(C_GRP_ELEMS) + fx.Int64(blk_n) * ldc64 + fx.Int64(blk_k)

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
                    num_warps=4,
                    cache_modifier=0,
                    early_timeout=False,
                )
                src = (
                    fx.recast_iter(elem_cls, base_ptr)
                    if const_expr(lr0 == 0)
                    else fx.recast_iter(
                        elem_cls,
                        fx.add_offset(
                            base_ptr,
                            lr0 * C_ROW_E * EB,
                        ),
                    )
                )
                fx.copy(atom, _lv(src, (rows, C_ROW_E), (C_ROW_E, 1)), gts)

            if const_expr(ACC_IMPL == 1):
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
                        num_warps=4,
                        cache_modifier=0,
                        early_timeout=False,
                    )
                    fx.copy(atom_h, _lv(src, (C_ROWS, C_LDS_ROW), (C_LDS_ROW, 1)), gt_h)

                if const_expr(C_PERSIST):
                    # In flight on the last wave behind a late part: its own share of the next tile's prefetch.
                    PF_OPS = TDM_PW * PRE_KT if const_expr(head_pipe) else 0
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
                    for i in range_constexpr(2):
                        _epi_store(i * warp_tile_m + ch * EPI_ROWS, EPI_ROWS)
            else:
                _epi_stage(0, wmma_m_rep)
                gpu.barrier()
                _epi_store(0, tile_m)  # one band covering the whole tile
            if const_expr(not persist):
                tdm_ops.tensor_wait(0)

        # With a cluster the walk counts whole clusters: cluster c takes cluster tiles
        # c, c + C_STEP, ..., and its peers the adjacent tiles inside each.
        walk = mc_cid if const_expr(head_pipe) else pid
        if persist:
            if const_expr(vk_stagger > 0):
                ST_UNITS = vk_stagger
                st_grp = walk % fx.Int32(2)
                ST_SLEEPS = [127] * (ST_UNITS // 127) + ([ST_UNITS % 127] if ST_UNITS % 127 else [])
                if st_grp >= fx.Int32(1):
                    for n_s in range_constexpr(len(ST_SLEEPS)):
                        _rocdl.s_sleep(ST_SLEEPS[n_s])
            carry = None
            if const_expr(vk_seam):
                carry = fx.make_rmem_tensor(8, fx.Int32)
                g0, bn0, bk0 = _tile_dec(walk)
                et0 = _i32_table(arg_etab)
                e0 = g0 * fx.Int32(2)
                carry.store(
                    Vec.from_elements([g0, bn0, bk0, et0[e0], et0[e0 + fx.Int32(1)], 0, 0, 0], fx.Int32)
                )
            for _t in range(TILES_PER_WG):
                _one_output_tile(walk + _t * fx.Int32(C_STEP), carry)
            # The last tile's store ops (and its never-consumed prefetch) are still in flight.
            tdm_ops.tensor_wait(0)
            if const_expr(vk_seam >= 2):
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
        value_attrs=({"rocdl.cluster_dims": f"{MC},1,1"} if head_pipe else None),
    ).launch(
        grid=(PERSIST, 1, 1),
        block=(block, 1, 1),
        stream=stream,
        cluster=((MC, 1, 1) if head_pipe else None),
    )


# (FlyDSL's triton pass was found to silently miscompile this kernel: check the results if this is changed.)
_launch_grouped_bf16_variable_k.compile_hints["llvm_options"] = {
    "amdgpu-expert-scheduling-mode": True,
}
