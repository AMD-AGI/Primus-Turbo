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

"""The device kernel of grouped_gemm/gfx1250/bf16_nt_grouped_m_tdm_flydsl: ``out[rows of g] = a[rows of g] @ b[g].T``
in bf16 or fp16, accumulated in fp32.

One output tile of ``tile_m x tile_n`` is computed by a workgroup of 2 x 2 wave32 waves. The K loop runs over k-tiles of
``tile_k``: the Tensor Data Mover loads the A and the B stage of a k-tile into one of ``num_buffers`` LDS buffers while
the waves multiply the previous one, 32 elements of k (a sub-step) at a time. ``arg_mtiles`` is the table of
``tables.py``: which expert and which rows an m-tile holds. Its tiles past the last expert's are dead: every load of
one has zero rows and its K loop is skipped.

FlyDSL keys its cache on this file and on the files next to it."""

from __future__ import annotations

import flydsl.compiler as flyc
import flydsl.expr as fx
from flydsl._mlir import ir
from flydsl._mlir.dialects import llvm as _llvm
from flydsl._mlir.dialects import vector as _vector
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
XCD_BAND = 32  # tiles of one XCD's band


def _make_lds_copy_ops(bits: int):
    if bits not in (32, 64, 128):
        raise ValueError(f"bits must be 32/64/128, got {bits}")
    elem_count = bits // fx.Int32.width
    layout = fx.make_layout(elem_count, 1)
    atom = fx.make_copy_atom(fx.UniversalCopy(bits), fx.Int32)
    ptr_ty = fx.PointerType.get(
        elem_ty=fx.Int32.ir_type,
        address_space=fx.AddressSpace.Shared,
        alignment=bits // 8,
    )

    def _view(lds_base_idx, byte_offset):
        addr_i32 = fx.Int32(lds_base_idx) + fx.Int32(byte_offset)
        return fx.Tensor(fx.make_view(fx.inttoptr(ptr_ty, addr_i32), layout))

    def load(lds_base_idx, byte_offset):
        rmem = fx.make_rmem_tensor(layout, fx.Int32)
        fx.copy_atom_call(atom, _view(lds_base_idx, byte_offset), rmem)
        return rmem.load()

    def store(lds_base_idx, byte_offset, data):
        rmem = fx.make_rmem_tensor(layout, fx.Int32)
        rmem.store(data)
        fx.copy_atom_call(atom, rmem, _view(lds_base_idx, byte_offset))

    return load, store


def _i32_table(arg):
    i32_ptr = fx.PointerType.get(elem_ty=fx.Int32.ir_type, address_space=fx.AddressSpace.Global, alignment=4)
    return fx.recast_iter(i32_ptr, arg)


def _workgroup_barrier():
    gpu.barrier()


def _pipeline_fence(outstanding: int = 0):
    tdm_ops.tensor_wait(outstanding)
    gpu.barrier()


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


def _tt_off(n_groups: int) -> int:
    """Word offset of the per-tile records behind ``[incl(G) | offs(G+1)]`` (32-byte aligned)."""
    return (2 * n_groups + 1 + 7) // 8 * 8


def _decode_m_tile_tt(mt, blk_m_idx, n_groups: int, m_tiles: int):
    """`_decode_m_tile_span` read from the per-tile records (`build_m_tile_tt`): one round of independent loads
    instead of a chain of dependent ones. The tile index is clamped to the table."""
    t = rocdl.readfirstlane(T.i32, blk_m_idx)
    t = (t < fx.Int32(0)).select(fx.Int32(0), t)
    t = (t > fx.Int32(m_tiles - 1)).select(fx.Int32(m_tiles - 1), t)
    b = fx.Int32(_tt_off(n_groups)) + t * fx.Int32(8)
    return tuple(rocdl.readfirstlane(T.i32, mt[b + fx.Int32(j)]) for j in range(5))


def _decode_m_tile_tt_issue(mt, blk_m_idx, n_groups: int, m_tiles: int):
    """The loads of `_decode_m_tile_tt`, left in vector registers (see `_decode_m_tile_tt_finish`)."""
    t = rocdl.readfirstlane(T.i32, blk_m_idx)
    t = (t < fx.Int32(0)).select(fx.Int32(0), t)
    t = (t > fx.Int32(m_tiles - 1)).select(fx.Int32(m_tiles - 1), t)
    b = fx.Int32(_tt_off(n_groups)) + t * fx.Int32(8)
    return tuple(mt[b + fx.Int32(j)] for j in range(5))


def _decode_m_tile_tt_finish(raw):
    return tuple(rocdl.readfirstlane(T.i32, v) for v in raw)


def _decode_m_tile_span_vec_issue(mt, blk_m_idx, n_groups: int, lane):
    """The per-lane loads of `_decode_m_tile_span_vec` (see `_decode_m_tile_span_vec_finish`)."""
    G = n_groups
    t = rocdl.readfirstlane(T.i32, blk_m_idx)
    li = (lane < fx.Int32(G - 1)).select(lane, fx.Int32(G - 1))
    return t, mt[li], mt[fx.Int32(G) + li], mt[fx.Int32(G + 1) + li]


def _decode_m_tile_span_vec_finish(issued, n_groups: int, block_m: int, lane):
    G = n_groups
    t, end_l, off0_l, off1_l = issued
    zero = t * fx.Int32(0)
    le = end_l <= t
    if G < 32:
        le = (lane < fx.Int32(G)).select(le, lane < zero)
    mask = fx.Int32(rocdl.ballot(T.i32, le))
    cnt = fx.Int32(_llvm.intr_ctpop(_raw(mask)))
    g_idx = rocdl.readfirstlane(T.i32, (cnt < fx.Int32(G)).select(cnt, fx.Int32(G - 1)))
    row_beg = fx.Int32(rocdl.readlane(T.i32, off0_l, g_idx))
    len_g = fx.Int32(rocdl.readlane(T.i32, off1_l, g_idx)) - row_beg
    end_g = fx.Int32(rocdl.readlane(T.i32, end_l, g_idx))
    blocks_g = (len_g + fx.Int32(block_m - 1)) // fx.Int32(block_m)
    first_g = end_g - blocks_g
    local = t - first_g
    raw = len_g - local * fx.Int32(block_m)
    rows = (raw < fx.Int32(block_m)).select(raw, fx.Int32(block_m))
    rows = (rows > zero).select(rows, zero)
    m_row = (rows > zero).select(row_beg + local * fx.Int32(block_m), zero)
    return (
        g_idx,
        rocdl.readfirstlane(T.i32, m_row),
        rocdl.readfirstlane(T.i32, rows),
        rocdl.readfirstlane(T.i32, first_g),
        rocdl.readfirstlane(T.i32, end_g),
    )


def _m_tile_search(mt, blk_m_idx, n_groups: int, block_m: int):
    """Binary search of ``[incl(G) | offs(G+1)]`` for the tile's expert."""
    G = n_groups
    steps = max(1, (max(2, G) - 1).bit_length() + 1)
    t = rocdl.readfirstlane(T.i32, blk_m_idx)
    zero = t * fx.Int32(0)
    lo, hi = zero, zero + fx.Int32(G)
    for _ in range_constexpr(steps):
        mid = (lo + hi) // fx.Int32(2)
        midc = (mid < fx.Int32(G - 1)).select(mid, fx.Int32(G - 1))
        go_right = mt[midc] <= t
        lo = go_right.select(mid + fx.Int32(1), lo)
        hi = go_right.select(hi, mid)
    g_idx = rocdl.readfirstlane(T.i32, (lo < fx.Int32(G)).select(lo, fx.Int32(G - 1)))
    o = fx.Int32(G) + g_idx
    row_beg = mt[o]
    len_g = mt[o + fx.Int32(1)] - row_beg
    blocks_g = (len_g + fx.Int32(block_m - 1)) // fx.Int32(block_m)
    end_g = mt[g_idx]
    return t, zero, g_idx, row_beg, len_g, end_g - blocks_g, end_g


def _m_tile_rows(t, zero, row_beg, len_g, first_g, block_m: int):
    """The tile's (first row, row count), both clamped: a dead tile decodes to 0 rows at row 0."""
    local = t - first_g
    raw = len_g - local * fx.Int32(block_m)
    rows = (raw < fx.Int32(block_m)).select(raw, fx.Int32(block_m))
    rows = (rows > zero).select(rows, zero)
    m_row = (rows > zero).select(row_beg + local * fx.Int32(block_m), zero)
    return rocdl.readfirstlane(T.i32, m_row), rocdl.readfirstlane(T.i32, rows)


def _decode_m_tile(mt, blk_m_idx, n_groups: int, block_m: int):
    t, zero, g_idx, row_beg, len_g, first_g, _end_g = _m_tile_search(mt, blk_m_idx, n_groups, block_m)
    return (g_idx, *_m_tile_rows(t, zero, row_beg, len_g, first_g, block_m))


def _decode_m_tile_span(mt, blk_m_idx, n_groups: int, block_m: int):
    """`_decode_m_tile` plus the m-tile span [first, end) of the tile's expert."""
    t, zero, g_idx, row_beg, len_g, first_g, end_g = _m_tile_search(mt, blk_m_idx, n_groups, block_m)
    return (
        g_idx,
        *_m_tile_rows(t, zero, row_beg, len_g, first_g, block_m),
        rocdl.readfirstlane(T.i32, first_g),
        rocdl.readfirstlane(T.i32, end_g),
    )


def _decode_m_tile_span_vec(mt, blk_m_idx, n_groups: int, block_m: int, lane):
    """`_decode_m_tile_span` with one load per lane instead of the binary search's dependent loads: lane i reads
    expert i's end tile and group offsets i and i + 1, a ballot counts the experts ending at or before the tile, and
    the expert's entries come back by readlane. Same results for every non-decreasing table (n_groups <= 32)."""
    G = n_groups
    t = rocdl.readfirstlane(T.i32, blk_m_idx)
    zero = t * fx.Int32(0)
    li = (lane < fx.Int32(G - 1)).select(lane, fx.Int32(G - 1))
    end_l = mt[li]
    off0_l = mt[fx.Int32(G) + li]
    off1_l = mt[fx.Int32(G + 1) + li]
    le = end_l <= t  # i1: rocdl.ballot's i32 -> i1 truncation path does not build on this FlyDSL
    if G < 32:
        le = (lane < fx.Int32(G)).select(le, lane < zero)
    mask = fx.Int32(rocdl.ballot(T.i32, le))
    cnt = fx.Int32(_llvm.intr_ctpop(_raw(mask)))
    g_idx = rocdl.readfirstlane(T.i32, (cnt < fx.Int32(G)).select(cnt, fx.Int32(G - 1)))
    row_beg = fx.Int32(rocdl.readlane(T.i32, off0_l, g_idx))
    len_g = fx.Int32(rocdl.readlane(T.i32, off1_l, g_idx)) - row_beg
    end_g = fx.Int32(rocdl.readlane(T.i32, end_l, g_idx))
    first_g = end_g - (len_g + fx.Int32(block_m - 1)) // fx.Int32(block_m)
    return (
        g_idx,
        *_m_tile_rows(t, zero, row_beg, len_g, first_g, block_m),
        rocdl.readfirstlane(T.i32, first_g),
        rocdl.readfirstlane(T.i32, end_g),
    )


@flyc.jit
def _launch_grouped_gemm_bf16_nt(
    arg_c: fx.Pointer,
    arg_a: fx.Pointer,
    arg_b: fx.Pointer,
    arg_mtiles: fx.Pointer,
    stream: fx.Stream,
    K: fx.Int32,
    i32_n: fx.Int32,
    i32_lda: fx.Int32,
    i32_ldb: fx.Int32,
    i32_ldc: fx.Int32,
    # Entries of the m-tile table and tiles along N; the expert count; the elements of one expert's B.
    M_TILES: Constexpr[int],
    N_GROUPS: Constexpr[int],
    N_BLOCKS_N: Constexpr[int],
    B_GRP_ELEMS: Constexpr[int],
    # The output tile, the k-tile and the LDS buffers of the pipeline.
    tile_m: Constexpr[int],
    tile_n: Constexpr[int],
    tile_k: Constexpr[int],
    num_buffers: Constexpr[int],
    is_f16: Constexpr[int],
    # The order of the tiles: groups of group_m m-tiles, dealt over the num_xcd XCDs in bands of XCD_BAND.
    group_m: Constexpr[int],
    num_xcd: Constexpr[int],
    # 1: four TDM jobs per k-tile, one per wave (A and B in two halves each), instead of two.
    tdm_balance: Constexpr[int],
    # K % tile_k of a K that ends inside a k-tile (0: none). The tail k-tile is backed off to end at K and skips
    # the sub-steps it shares with the one before. It cannot clamp its reads: k is dim 1 of A's load descriptor, whose
    # extent bounds a load's DATA but not its ADDRESSES.
    k_tail: Constexpr[int],
    # 1: the last sub-step of a k-tile runs between the signal and the wait of the k-tile's closing barrier.
    split_bar: Constexpr[int],
    # 1: the halves of A go to waves 0 and 3 and those of B to 1 and 2, instead of 0, 2 and 1, 3.
    tdm_assign: Constexpr[int],
    # 1: the next k-tile's load is issued ahead of the first fragment reads instead of behind them.
    issue_first: Constexpr[int],
    # The epilogue stages and stores C in this many bands of rows; it divides the fragment rows of a wave.
    epi_chunk: Constexpr[int],
    # 1: the waits of the sub-steps deferred into the barrier window are emitted after the body's
    #    closing fence, so the scheduler cannot hoist the stage-closing LDS drain above the last
    #    in-body sub-step's matrix ops.
    # 2: 1, and each sub-step's fragment reads are issued one per matrix op at the head of the
    #    previous sub-step's run, one scheduling region per sub-step. The running sub-step's
    #    fragments are held live to the end of its run: otherwise the allocator hands the reads
    #    registers that an in-flight WMMA still reads, and expert scheduling covers each such
    #    overwrite with a full `s_wait_alu depctr_va_vdst(0)`.
    # 3: 2 with SCHED_MODE bit 2 set (no arbitration stall after a WMMA), without which a read
    #    placed between two WMMAs cannot issue until the first has executed.
    lds_cosched: Constexpr[int],
    # Persistent workgroups. 0: one workgroup per output tile, no cluster. > 0: `persist` workgroups in clusters of
    # mc_m x mc_n walk the live prefix of the tile space, cluster c taking the cluster tiles c, c + persist / MC, ...; each
    # tile's epilogue issues the next tile's k-tile 0 into buffer 0, and the C staging sits at the top of the arena, clear
    # of it. The peers of a cluster multicast: those on one M tile share A, those on one N tile share B when their M tiles
    # are live and belong to one expert. They walk paired tiles, so they run the same trip count and issue the same loads.
    # It needs split_bar, 2 buffers, no k_tail, lds_cosched 3 and head_pipe.
    persist: Constexpr[int],
    mc_m: Constexpr[int],
    mc_n: Constexpr[int],
    # 1: the cluster meets at the start of every tile.
    mc_tile_sync: Constexpr[int],
    # > 0 (with persist): the next k-tile's sub-step-0 fragments are read inside this k-tile's barrier window, one per
    # matrix op, after the first `head_pipe` deferred matrix ops and the barrier wait, and carried into the next k-tile.
    # Every tile restarts the chain after its first fence. Slot addresses are computed once per tile, so the steady loop is
    # unrolled by whole ring rotations.
    head_pipe: Constexpr[int],
    # 1 (with persist): the epilogue's C-staging addresses are rebuilt every tile instead of being hoisted out of the
    # persistent loop, which frees their VGPRs inside the k-loop.
    hp_epi: Constexpr[int],
    # 1: the m-tile decode reads the table with one load per lane and a ballot instead of a binary search
    # of dependent loads (see `_decode_m_tile_span_vec`); needs at most 32 experts.
    vec_dec: Constexpr[int],
    # 1: it reads the tile's record behind the map (`_tt_off`) instead. Takes precedence over vec_dec.
    tt_dec: Constexpr[int],
    # 1 (with persist, four TDM jobs and vec_dec or tt_dec): the seam between two tiles of a persistent workgroup. When
    # the tile's k-tile count is even, the next tile's k-tile 0 is issued at the head of this tile's last k-tile (buffer 0 is
    # free once the fence before it has passed) instead of in the epilogue, so its latency overlaps the last k-tile and the
    # epilogue. Each tile's decode is carried over from the previous tile, which issues the table reads past its first
    # fence and consumes them ahead of its last k-tile: a barrier with a memory fence waits for every load in flight, so
    # issued at the top of the tile they would be waited for in the seam.
    nt_seam: Constexpr[int],
    # With nt_seam, 2 + s: the C staging is laid out in the LDS regions of the next tile's k-tile 1 jobs, one block of
    # rows per job, and each wave stores the block in the region of the job it issues itself. A wave's k-tile 1 job then only
    # overwrites what its own store read, so it is issued as soon as that store has drained, with no barrier: ahead of
    # sub-step s of the next tile's k-tile 0.
    nt_c1: Constexpr[int],
    # 1 (with nt_seam and an even count of fragment rows per wave): a live tile with m_rows <= tile_m / 2 runs a
    # half-height wave grid, where every wave takes half its rows of the tile's first tile_m / 2 rows and all of its columns,
    # so the matrix work of the rows past tile_m / 2 is skipped instead of run on zero-filled A rows. Loads, waits,
    # barriers and the C store are those of the full tile.
    nt_half: Constexpr[int],
    # The GPU's index: a compiled launcher runs on the GPU of its first launch only.
    device: Constexpr[int],
):
    WMMA_M = WMMA_N = 16
    WMMA_K = 32
    WAVE = 32
    EB = 2
    KB = tile_k * EB
    KSB = WMMA_K * EB
    K_WS = tile_k // WMMA_K
    warp_tile_m = tile_m // 2
    warp_tile_n = tile_n // 2
    wmma_m_rep = warp_tile_m // WMMA_M
    wmma_n_rep = warp_tile_n // WMMA_N
    n_acc = wmma_m_rep * wmma_n_rep
    block = 4 * WAVE
    tdm_parts = 2 if (tdm_balance) else 1
    A_ROWS, B_ROWS = tile_m // tdm_parts, tile_n // tdm_parts
    TDM_PW = max(1, (2 * tdm_parts) // 4)
    TOTAL_TILES = M_TILES * N_BLOCKS_N

    # The configurations below are the ones `config.py` hands out; the code is written for these combinations only.
    tdm4 = tdm_balance
    ok = [
        tile_k % WMMA_K == 0 and warp_tile_m % WMMA_M == 0 and warp_tile_n % WMMA_N == 0,
        num_buffers >= 2 and K_WS >= 2,
        lds_cosched in (0, 1, 2, 3) and (lds_cosched < 2 or 2 * (wmma_m_rep + wmma_n_rep) < n_acc),
        wmma_m_rep % epi_chunk == 0,
        bool(persist) == (head_pipe > 0) == (mc_m * mc_n > 1),
        bool(persist) or not nt_seam,
        bool(nt_seam) or not nt_half,
    ]
    if persist:
        ok += [
            bool(split_bar) and num_buffers == 2 and not k_tail and lds_cosched == 3,
            epi_chunk == 1,
            mc_m in (2, 4) and mc_n in (1, 2, 4),
            M_TILES % mc_m == 0 and N_BLOCKS_N % mc_n == 0 and persist % (mc_m * mc_n) == 0,
            group_m % mc_m == 0 and XCD_BAND % (mc_m * mc_n) == 0,
            head_pipe + 2 * (wmma_m_rep + wmma_n_rep) <= n_acc,
        ]
    if nt_seam:
        ok += [
            bool(tdm4),
            2 <= nt_c1 < K_WS + 2,
            bool(tt_dec) or bool(vec_dec),
            not nt_half or wmma_m_rep % 2 == 0,
        ]
    if not all(ok):
        raise ValueError(f"not a configuration of this kernel: check {ok.index(False)} failed")
    EPI_OPS = (epi_chunk * 2) if epi_chunk > 1 else 1
    MC = mc_m * mc_n

    LDS_PAD = 16
    LDS_ROW = KB + LDS_PAD
    STAGE_A = ((tile_m * LDS_ROW + 15) // 16) * 16
    LDS_B_ROW = LDS_ROW
    B_LDS_ROWS = tile_n
    STAGE_B = ((B_LDS_ROWS * LDS_B_ROW + 15) // 16) * 16
    PITCH = ((STAGE_A + STAGE_B + 1023) // 1024) * 1024
    elem_cls = fx.Float16 if is_f16 else fx.BFloat16
    C_ROW_E = tile_n + C_PAD_E
    C_STORE_B = ((tile_m * C_ROW_E * EB + 127) // 128) * 128
    BUF_STRIDE = PITCH
    B_DELTA = STAGE_A
    ARENA_B = max(num_buffers * PITCH, PITCH + C_STORE_B) if persist else max(num_buffers * PITCH, C_STORE_B)
    # C staging offset: the top of the arena under `persist`, so buffer 0 (the cross-tile
    # prefetch target) stays clear of it.
    C_OFF = (ARENA_B - C_STORE_B) if persist else 0
    # nt_c1: block r of C (rows [r * C1_RB, (r + 1) * C1_RB)) is staged at buffer 1 + r * C1_REG, the region of k-tile
    # job r in LDS order (A halves, then B halves), and stored by the wave that issues that job.
    C1_NREG = 2 * tdm_parts
    C1_RB = tile_m // C1_NREG
    C1_REG = A_ROWS * LDS_ROW
    C1_SLACK = C1_REG - C1_RB * C_ROW_E * EB
    # The issuing waves of `issue`'s jobs (and of `_deal_desc`'s): A half p on 3p | 2p, B half p on 1 + p | 2p + 1.
    C1_WAVES = (
        [0, (3 if tdm_assign else 2) % 4, 1, (2 if tdm_assign else 3) % 4] if tdm_parts == 2 else [0, 1]
    )
    GRID = persist if persist else TOTAL_TILES
    # The cluster-granular tile space: M_C x N_C cluster tiles, banded and group-decoded like the
    # tile space itself, so every band still covers the same M x N block of tiles.
    M_C = M_TILES // mc_m
    N_C = N_BLOCKS_N // mc_n
    TOTAL_C = TOTAL_TILES // MC
    C_STEP = persist // MC
    XCD_SPAN_C = (
        (XCD_BAND // MC) * num_xcd
        if (num_xcd > 1 and XCD_BAND // MC > 0 and TOTAL_C >= (XCD_BAND // MC) * num_xcd)
        else 0
    )

    if ARENA_B > LDS_BYTES:
        raise ValueError(f"the LDS arena of {ARENA_B} bytes exceeds the {LDS_BYTES} of a workgroup")

    @flyc.kernel(name="kernel_grouped_bf16_nt_gfx1250", known_block_size=[block, 1, 1])
    def kernel_grouped_nt(
        arg_c: fx.Pointer,
        arg_a: fx.Pointer,
        arg_b: fx.Pointer,
        arg_mtiles: fx.Pointer,
        i32_k: fx.Int32,
        i32_n: fx.Int32,
        i32_lda: fx.Int32,
        i32_ldb: fx.Int32,
        i32_ldc: fx.Int32,
    ):
        K_TILES = i32_k // tile_k + (1 if const_expr(k_tail) else 0)
        # Sub-steps the tail tile must SKIP: the back-off makes it overlap the last full tile by
        # exactly that much, and re-running them would double-count those K elements.
        KS_SKIP = (tile_k - k_tail) // WMMA_K if const_expr(k_tail) else 0
        lda_b = fx.Int64(i32_lda) * EB
        ldb_b = fx.Int64(i32_ldb) * EB
        ldc64 = fx.Int64(i32_ldc)

        tid = fx.Int32(fx.thread_idx.x)
        wave = rocdl.readfirstlane(T.i32, tid // WAVE)
        lane = tid % WAVE
        lane16 = lane % 16
        kgrp = lane // 16
        wave_m = wave // 2
        wave_n = wave % 2

        pid = fx.Int32(fx.block_idx.x)
        mc_cid = mc_lx = mc_ly = None
        if const_expr(persist):
            # The hardware's flat id in the cluster is lx + ly * mc_m.
            mc_cid = pid // fx.Int32(MC)
            mc_lid = pid - mc_cid * fx.Int32(MC)
            mc_lx = mc_lid % fx.Int32(mc_m)
            if const_expr(mc_n > 1):
                mc_ly = mc_lid // fx.Int32(mc_m)

        def _tile_coords(raw):
            # Under a cluster `raw` counts whole clusters and the peers take the adjacent tiles
            # of one cluster tile.
            if const_expr(persist):
                tc = _xcd_band_remap(raw, TOTAL_C, num_xcd, XCD_BAND // MC)
                mp, np_ = _group_m_tile_decode(tc, M_C, N_C, group_m // mc_m)
                bm = mp * fx.Int32(mc_m) + mc_lx
                bn = (np_ * fx.Int32(mc_n) + mc_ly) if const_expr(mc_n > 1) else np_
            else:
                tc = _xcd_band_remap(raw, TOTAL_TILES, num_xcd, XCD_BAND)
                bm, bn = _group_m_tile_decode(tc, M_TILES, N_BLOCKS_N, group_m)
            return bm, bn

        def _one_tile(tile_raw, carry=None):
            if const_expr(nt_seam and carry is not None):
                cv0 = carry.load()
                blk_m_idx, blk_n_idx = rocdl.readfirstlane(T.i32, cv0[5]), rocdl.readfirstlane(T.i32, cv0[6])
            else:
                blk_m_idx, blk_n_idx = _tile_coords(tile_raw)

            _dec = _decode_m_tile
            if const_expr(tt_dec):

                def _dec(mt_, bm_, g_, tm_):
                    return _decode_m_tile_tt(mt_, bm_, g_, M_TILES)[:3]

            def _dec_span(bm):
                # A B-sharing pair also needs the expert's m-tile span (see `_mc_masks`).
                if const_expr(tt_dec):
                    out = _decode_m_tile_tt(_i32_table(arg_mtiles), bm, N_GROUPS, M_TILES)
                    if const_expr(not persist):
                        out = out[:3] + (None, None)
                elif const_expr(vec_dec):
                    out = _decode_m_tile_span_vec(_i32_table(arg_mtiles), bm, N_GROUPS, tile_m, lane)
                    if const_expr(not persist):
                        out = out[:3] + (None, None)
                elif const_expr(persist):
                    out = _decode_m_tile_span(_i32_table(arg_mtiles), bm, N_GROUPS, tile_m)
                else:
                    out = _dec(_i32_table(arg_mtiles), bm, N_GROUPS, tile_m) + (None, None)
                return out

            if const_expr(carry is not None):
                # This tile's decode, done by the previous tile's `_decode_next_finish`.
                cv = carry.load()
                g_idx, m_row, m_rows = (rocdl.readfirstlane(T.i32, cv[j]) for j in range(3))
                g_first, g_end = (
                    (rocdl.readfirstlane(T.i32, cv[3]), rocdl.readfirstlane(T.i32, cv[4]))
                    if const_expr(persist)
                    else (None, None)
                )
            else:
                g_idx, m_row, m_rows, g_first, g_end = _dec_span(blk_m_idx)

            def _mc_masks(bm, g, rows, span_first, span_end):
                # Workgroup-uniform and symmetric: every peer a mask names computes the same mask,
                # so each multicast load has exactly one matching load per peer. Peers on one M tile
                # share its rows, hence its liveness.
                a_mask = None
                b_mask = None
                if const_expr(persist):
                    zero = fx.Int32(0)
                    if const_expr(mc_n > 1):
                        # The mc_n peers on one M tile: flat ids mc_lx + ly * mc_m.
                        a_pat = fx.Int32(sum(1 << (ly * mc_m) for ly in range(mc_n)))
                        a_pat = a_pat << mc_lx
                        a_mask = (rows > zero).select(a_pat, zero)
                    if const_expr(mc_m > 2):
                        # The mc_m peers on one N tile hold m-tiles [bm0, bm0 + mc_m). The live
                        # m-tiles of an expert are exactly its span, so they can share B iff that
                        # whole run lies inside [span_first, span_end). bm0 is the same for every
                        # peer of the run and, when the answer is yes, so is the span.
                        one = fx.Int32(1)
                        bm0 = bm - mc_lx
                        lo_in = (bm0 + one > span_first).select(one, zero)
                        hi_in = (bm0 + fx.Int32(mc_m - 1) < span_end).select(one, zero)
                        share = (lo_in > zero).select(hi_in, zero)
                        share = (rows > zero).select(share, zero)
                    elif const_expr(mc_m == 2):
                        # The live m-tiles of an expert are exactly its span, so the peer (bm ^ 1)
                        # is a live tile of the same expert iff it lies inside [span_first, span_end).
                        one = fx.Int32(1)
                        nxt_in = (bm + one < span_end).select(one, zero)
                        prv_in = (bm > span_first).select(one, zero)
                        share = (mc_lx > zero).select(prv_in, nxt_in)
                        share = (rows > zero).select(share, zero)
                    # The mc_m peers on one N tile: flat ids mc_ly * mc_m + lx, lx < mc_m.
                    b_pat = fx.Int32((1 << mc_m) - 1)
                    if const_expr(mc_n > 1):
                        b_pat = b_pat << (fx.Int32(mc_m) * mc_ly)
                    b_mask = (share > zero).select(b_pat, zero)
                return a_mask, b_mask

            mc_a_mask, mc_b_mask = _mc_masks(blk_m_idx, g_idx, m_rows, g_first, g_end)

            def _decode_next():
                # The index is clamped, not guarded: past the live prefix it decodes a dead tile,
                # whose loads have zero extents. Every peer of a cluster clamps alike, so even the
                # last (never consumed) prefetch still pairs.
                nxt_raw = tile_raw + fx.Int32(C_STEP)
                nxt_raw = (nxt_raw > fx.Int32(TOTAL_C - 1)).select(fx.Int32(TOTAL_C - 1), nxt_raw)
                bm2_idx, bn2_idx = _tile_coords(nxt_raw)
                g2, m_row2, m_rows2, g2_first, g2_end = _dec_span(bm2_idx)
                a_mask2, b_mask2 = _mc_masks(bm2_idx, g2, m_rows2, g2_first, g2_end)
                return g2, m_row2, m_rows2, bn2_idx, a_mask2, b_mask2

            def _dec_span_issue(bm):
                if const_expr(tt_dec):
                    return _decode_m_tile_tt_issue(_i32_table(arg_mtiles), bm, N_GROUPS, M_TILES)
                return _decode_m_tile_span_vec_issue(_i32_table(arg_mtiles), bm, N_GROUPS, lane)

            def _dec_span_finish(issued):
                if const_expr(tt_dec):
                    out = _decode_m_tile_tt_finish(issued)
                else:
                    out = _decode_m_tile_span_vec_finish(issued, N_GROUPS, tile_m, lane)
                return out

            # nt_seam: the next tile's decode in two halves; `nxt_hold[0]` is filled ahead of the last k-tile.
            # `nxt_st` = (m-tile, n-block, issued table loads) of the next tile.
            nxt_hold = [None]
            nxt_st = [None, None, None]

            def _decode_next_issue():
                nxt_raw0 = tile_raw + fx.Int32(C_STEP)
                nxt_raw0 = (nxt_raw0 > fx.Int32(TOTAL_C - 1)).select(fx.Int32(TOTAL_C - 1), nxt_raw0)
                nxt_st[0], nxt_st[1] = _tile_coords(nxt_raw0)
                nxt_st[2] = _dec_span_issue(nxt_st[0])

            def _decode_next_finish():
                nxt_bm, nxt_bn, nxt_iss = nxt_st
                g2, m_row2, m_rows2, g2_first, g2_end = _dec_span_finish(nxt_iss)
                a_mask2, b_mask2 = _mc_masks(nxt_bm, g2, m_rows2, g2_first, g2_end)
                if const_expr(carry is not None):
                    zero = fx.Int32(0)
                    carry.store(
                        Vec.from_elements(
                            [
                                g2,
                                m_row2,
                                m_rows2,
                                g2_first,
                                g2_end,
                                nxt_bm,
                                nxt_bn,
                                zero,
                            ],
                            fx.Int32,
                        )
                    )
                return g2, m_row2, m_rows2, nxt_bn, a_mask2, b_mask2

            nxt_dec = _decode_next() if const_expr(persist and not nt_seam) else None
            if const_expr(lds_cosched == 3):
                # After the table reads: emitted ahead of them, it turns their scalar loads into
                # vector loads. Still ahead of every matrix op.
                rocdl.disable_xdl_arb_stall()
            # Wave-uniform by construction -- m_rows comes back readfirstlane'd -- so whatever it
            # gates, all waves take the same path.
            live = m_rows > fx.Int32(0)

            blk_n = blk_n_idx * tile_n
            n_valid = i32_n - blk_n  # ragged N tail, clamped by the TDM extent
            n_valid_b = live.select(n_valid, fx.Int32(0))

            arena = fx.SharedAllocator(static=False)
            arena.allocate(ARENA_B)
            base_ptr = arena.base_ptr

            def _bidx(p):
                return fx.Int64(fx.ptrtoint(p))

            def _buf_ptr(s):
                return fx.add_offset(base_ptr, s * BUF_STRIDE)

            def _gv(base, off, shape, stride):
                return fx.Tensor(fx.make_view(fx.add_offset(base, off), fx.make_layout(shape, stride)))

            def _lv(ptr, shape, stride):
                return fx.Tensor(fx.make_view(ptr, fx.make_layout(shape, stride)))

            def _mcast(atom, mask):
                return atom if const_expr(mask is None) else fx.atom_set_value(atom, "workgroup_mask", mask)

            def _tdm(gt, outer, stride, mask=None):
                return _mcast(
                    fx.rocdl.make_tdm_atom(
                        gt,
                        [outer, None],
                        strides=[stride, None],
                        num_warps=1,
                        pad_interval=KB,
                        pad_amount=LDS_PAD,
                        cache_modifier=0,
                        early_timeout=True,
                    ),
                    mask,
                )

            gA_base = fx.recast_iter(fx.Int8, arg_a)
            gB_base = fx.recast_iter(fx.Int8, arg_b)
            gC_base = fx.recast_iter(fx.PointerType.get(elem_cls.ir_type, arg_c.address_space), arg_c)

            # A is rebased onto this tile's own rows so the K loop never walks past the expert's
            # last token; B onto expert g's weight slab. Both offsets are int64: g_idx * N * K * 2
            # overflows int32 for a large MoE.
            a_row0 = fx.Int64(m_row) * lda_b
            b_slab = fx.Int64(g_idx) * fx.Int64(B_GRP_ELEMS * EB)

            def _ext(v, p):
                return (v > fx.Int32(0)).select(v, fx.Int32(0)) if const_expr(p) else v

            a_jobs = [
                (
                    (3 * p) if const_expr(tdm_assign) else (2 * p),
                    p,
                    _gv(gA_base, a_row0 + fx.Int64(p * A_ROWS) * lda_b, (A_ROWS, KB), (KB, 1)),
                )
                for p in range_constexpr(tdm_parts)
            ]
            tdm_jobs = [
                (
                    w,
                    _tdm(gt, _ext(m_rows - p * A_ROWS, p), lda_b, mc_a_mask),
                    gt,
                    p * A_ROWS * LDS_ROW,
                    A_ROWS,
                )
                for w, p, gt in a_jobs
            ]
            b_waves = [
                ((1 + p) if const_expr(tdm_assign) else (2 * p + 1)) for p in range_constexpr(tdm_parts)
            ]
            b_jobs = [
                (
                    b_waves[p],
                    p,
                    _gv(gB_base, b_slab + fx.Int64(blk_n + p * B_ROWS) * ldb_b, (B_ROWS, KB), (KB, 1)),
                )
                for p in range_constexpr(tdm_parts)
            ]
            tdm_jobs = tdm_jobs + [
                (
                    w,
                    _tdm(gt, _ext(n_valid_b - p * B_ROWS, p), ldb_b, mc_b_mask),
                    gt,
                    B_DELTA + p * B_ROWS * LDS_ROW,
                    B_ROWS,
                )
                for w, p, gt in b_jobs
            ]

            def _deal_desc(g_, m_row_, m_rows_, bn_idx_, a_mask_, b_mask_):
                # This wave's job of the four (A halves on waves 3p | 2p, B halves on waves 1 + p | 2p + 1), with
                # the descriptor the copy atom builds for it: (global base, per-k-tile step, LDS offset, group 1).
                zero = fx.Int32(0)
                one = fx.Int32(1)
                w = wave
                is_b = ((w ^ (w >> one)) & one) if const_expr(tdm_assign) else (w & one)
                pp = w >> one
                live_ = m_rows_ > zero
                blk_n_ = bn_idx_ * tile_n
                n_valid_ = i32_n - blk_n_
                n_valid_b_ = live_.select(n_valid_, zero)
                a_ptr = fx.Int64(fx.ptrtoint(gA_base))
                b_ptr = fx.Int64(fx.ptrtoint(gB_base))
                a_gb = a_ptr + fx.Int64(m_row_) * lda_b + fx.Int64(pp * fx.Int32(A_ROWS)) * lda_b
                a_ext = m_rows_ - pp * fx.Int32(A_ROWS)
                a_lds = pp * fx.Int32(A_ROWS * LDS_ROW)
                b_slab_ = fx.Int64(g_) * fx.Int64(B_GRP_ELEMS * EB)
                b_gb = b_ptr + b_slab_ + fx.Int64(blk_n_ + pp * fx.Int32(B_ROWS)) * ldb_b
                b_ext = n_valid_b_ - pp * fx.Int32(B_ROWS)
                b_lds = fx.Int32(B_DELTA) + pp * fx.Int32(B_ROWS * LDS_ROW)
                a_ext = (a_ext > zero).select(a_ext, zero)
                b_ext = (b_ext > zero).select(b_ext, zero)

                sel = is_b != zero
                a_has, b_has = a_mask_ is not None, b_mask_ is not None
                # LDS padding, early timeout of the multicast
                cfg = fx.Int32((3 << 20) | (((KB // 4).bit_length() - 2) << 22) | ((LDS_PAD // 4 - 1) << 25))
                a_w0 = cfg | ((a_mask_ & fx.Int32(0xFFFF)) if a_has else zero)
                b_w0 = cfg | ((b_mask_ & fx.Int32(0xFFFF)) if b_has else zero)
                ext = sel.select(b_ext, a_ext)
                td1 = sel.select(fx.Int32(B_ROWS), fx.Int32(A_ROWS))
                stride = sel.select(ldb_b, lda_b)
                words1 = [
                    sel.select(b_w0, a_w0),
                    fx.Int32(-65536),  # the row is not clamped: a tensor of 2^31 - 1 bytes
                    fx.Int32(0x7FFF) | ((ext & fx.Int32(0xFFFF)) << fx.Int32(16)),
                    ((ext >> fx.Int32(16)) & fx.Int32(0xFFFF)) | fx.Int32(KB << 16),
                    td1,
                    fx.Int32(stride & fx.Int64(0xFFFFFFFF)),
                    fx.Int32((stride >> fx.Int64(32)) & fx.Int64(0xFFFF)),
                    zero,
                ]
                vec8 = ir.VectorType.get([8], ir.IntegerType.get_signless(32))
                g1 = _vector.from_elements(vec8, [_raw(rocdl.readfirstlane(T.i32, x)) for x in words1])
                gb = sel.select(b_gb, a_gb)
                return gb, fx.Int64(KB), sel.select(b_lds, a_lds), g1

            def _deal_issue(desc, s, kt):
                gb, step, lds_off, g1 = desc
                ga = gb + fx.Int64(kt) * step
                lds = fx.Int32(_bidx(_buf_ptr(s))) + lds_off
                g_lo = fx.Int32(ga & fx.Int64(0xFFFFFFFF))
                g_hi = fx.Int32((ga >> fx.Int64(32)) & fx.Int64(0xFFFFFFFF)) | fx.Int32(-0x80000000)
                vec4 = ir.VectorType.get([4], ir.IntegerType.get_signless(32))
                g0 = _vector.from_elements(
                    vec4, [_raw(rocdl.readfirstlane(T.i32, x)) for x in (fx.Int32(1), lds, g_lo, g_hi)]
                )
                tdm_ops.tensor_load_2d(tdm_ops.TDMDescriptor2D(dgroup0=g0, dgroup1=g1), cache_policy=0)

            deal_cur = (
                _deal_desc(g_idx, m_row, m_rows, blk_n_idx, mc_a_mask, mc_b_mask)
                if const_expr(nt_seam)
                else None
            )

            def issue(s, kt, is_tail=False):
                if const_expr(nt_seam):
                    _deal_issue(deal_cur, s, kt)
                    return
                pa = _buf_ptr(s)
                if const_expr(k_tail and is_tail):
                    koff = fx.Int64(i32_k - fx.Int32(tile_k)) * fx.Int64(EB)
                else:
                    koff = fx.Int64(kt) * fx.Int64(KB)
                for j in range_constexpr(len(tdm_jobs)):
                    w, atom, gt, lds_off, rows = tdm_jobs[j]
                    if wave == w % 4:
                        dst = pa if const_expr(lds_off == 0) else fx.add_offset(pa, lds_off)
                        fx.copy(atom, gt, _lv(dst, (rows, KB), (LDS_ROW, 1)), imm_offset=koff)

            def _issue_next(g2, m_row2, m_rows2, blk_n_idx2, a_mask2, b_mask2):
                # `issue(0, 0)` for another tile: the same jobs, waves, extents and clamps, built
                # from that tile's decode, into buffer 0.
                if const_expr(nt_seam):
                    _deal_issue(_deal_desc(g2, m_row2, m_rows2, blk_n_idx2, a_mask2, b_mask2), 0, 0)
                    return
                live2 = m_rows2 > fx.Int32(0)
                blk_n2 = blk_n_idx2 * tile_n
                n_valid2 = i32_n - blk_n2
                n_valid_b2 = live2.select(n_valid2, fx.Int32(0))
                a_row02 = fx.Int64(m_row2) * lda_b
                b_slab2 = fx.Int64(g2) * fx.Int64(B_GRP_ELEMS * EB)
                pa = _buf_ptr(0)
                koff = fx.Int64(0) * fx.Int64(KB)
                for p in range_constexpr(tdm_parts):
                    wa2 = (3 * p) if const_expr(tdm_assign) else (2 * p)
                    if wave == wa2 % 4:
                        gt_a2 = _gv(gA_base, a_row02 + fx.Int64(p * A_ROWS) * lda_b, (A_ROWS, KB), (KB, 1))
                        atom_a2 = _tdm(gt_a2, _ext(m_rows2 - p * A_ROWS, p), lda_b, a_mask2)
                        dst_a2 = pa if const_expr(p == 0) else fx.add_offset(pa, p * A_ROWS * LDS_ROW)
                        fx.copy(atom_a2, gt_a2, _lv(dst_a2, (A_ROWS, KB), (LDS_ROW, 1)), imm_offset=koff)
                for p in range_constexpr(tdm_parts):
                    if wave == b_waves[p] % 4:
                        gt_n2 = _gv(
                            gB_base,
                            b_slab2 + fx.Int64(blk_n2 + p * B_ROWS) * ldb_b,
                            (B_ROWS, KB),
                            (KB, 1),
                        )
                        atom_n2 = _tdm(gt_n2, _ext(n_valid_b2 - p * B_ROWS, p), ldb_b, b_mask2)
                        dst_n2 = fx.add_offset(pa, B_DELTA + p * B_ROWS * LDS_ROW)
                        fx.copy(atom_n2, gt_n2, _lv(dst_n2, (B_ROWS, KB), (LDS_ROW, 1)), imm_offset=koff)

            wmb = wave_m * warp_tile_m
            wnb = wave_n * warp_tile_n
            lds_load_b128, _ = _make_lds_copy_ops(128)

            def _frag(buf, b0):
                v0 = Vec(lds_load_b128(buf, b0))
                v1 = Vec(lds_load_b128(buf, b0 + 32))
                return v0.shuffle(v1, list(range(8)))

            def load_a(buf, wm, ks):
                row = wmb + wm * WMMA_M + lane16
                return _frag(buf, fx.Int64(row * LDS_ROW + ks * KSB + kgrp * 16))

            def load_b(buf, wn, ks):
                col = wnb + wn * WMMA_N + lane16
                return _frag(buf, fx.Int64(B_DELTA + col * LDS_ROW + ks * KSB + kgrp * 16))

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

            def _b_ref(buf):
                return buf

            def _load_ks(buf, b_ref, ks):
                act = [_rmem(load_a(buf, wm, ks)) for wm in range_constexpr(wmma_m_rep)]
                wt = [_rmem(load_b(b_ref, wn, ks)) for wn in range_constexpr(wmma_n_rep)]
                return act, wt

            def _mma_ks(state):
                act, wt = state
                for wm in range_constexpr(len(act)):
                    for wn_raw in range_constexpr(wmma_n_rep):
                        wn = (wmma_n_rep - 1 - wn_raw) if (wm % 2 == 1) else wn_raw
                        idx = wm * wmma_n_rep + wn
                        fx.gemm(wmma_atom, c_frags[idx], wt[wn], act[wm], c_frags[idx])

            def _hold_live(state):
                # `llvm.fake.use` emits nothing. An empty inline asm would do the same job but pins
                # its operands to v0-v255, which two sub-steps of fragments do not fit.
                act, wt = state
                for t in act + wt:
                    _llvm.call_intrinsic(None, "llvm.fake.use", [_raw(t.load())], [], [])

            def _compute_body(buf, prefetch_kt, defer_count=0, ks_lo=0, prefetch_tail=False):
                b_ref = _b_ref(buf)
                n_run = K_WS - ks_lo
                ring = [None] * 2
                n_pr = min(1, n_run)
                pf_at0 = True if const_expr(prefetch_kt is not None and not issue_first) else False
                if const_expr(prefetch_kt is not None and issue_first):
                    rocdl.sched_barrier(0)
                    issue(prefetch_kt % num_buffers, prefetch_kt, prefetch_tail)
                    rocdl.sched_barrier(0)
                for p in range_constexpr(n_pr):
                    ring[p] = _load_ks(buf, b_ref, ks_lo + p)
                dc = min(defer_count, n_run, 2)
                n_mma = n_run - dc
                if const_expr(lds_cosched >= 2):
                    rocdl.sched_dsrd(n_pr * KS_DS)
                    rocdl.sched_barrier(0)
                    for i in range_constexpr(n_run):
                        ks = i
                        load_ks = i + 2 - 1
                        # Only this sub-step's reads are in flight here (R = 2).
                        rocdl.s_wait_dscnt(0)
                        if const_expr(load_ks < n_run):
                            ring[load_ks % 2] = _load_ks(buf, b_ref, ks_lo + load_ks)
                        if const_expr(ks < n_mma):
                            _mma_ks(ring[ks % 2])
                            if const_expr(load_ks < n_run):
                                for _j in range_constexpr(KS_DS):
                                    rocdl.sched_dsrd(1)
                                    rocdl.sched_mfma(1)
                                rocdl.sched_mfma(n_acc - KS_DS)
                                # Must follow the group hints; placed before them, the hints are ignored.
                                _hold_live(ring[ks % 2])
                            else:
                                rocdl.sched_mfma(n_acc)
                        elif const_expr(load_ks < n_run):
                            rocdl.sched_dsrd(KS_DS)
                        rocdl.sched_barrier(0)
                    return [ring[(n_run - dc + t) % 2] for t in range_constexpr(dc)]
                late_waits = []
                for i in range_constexpr(n_run):
                    ks = i
                    load_ks = i + 2 - 1
                    if const_expr(load_ks < n_run):
                        ring[load_ks % 2] = _load_ks(buf, b_ref, ks_lo + load_ks)
                    inflight = min(n_run - 1 - i, 1)
                    if const_expr(lds_cosched == 1 and ks >= n_mma):
                        late_waits.append(inflight * KS_DS)
                    else:
                        rocdl.s_wait_dscnt(inflight * KS_DS)
                    if const_expr(ks == 0 and pf_at0 and wmma_m_rep > 1):
                        rocdl.sched_barrier(0)
                        issue(prefetch_kt % num_buffers, prefetch_kt, prefetch_tail)
                        rocdl.sched_barrier(0)
                    if const_expr(ks < n_mma):
                        _mma_ks(ring[ks % 2])
                    if const_expr(ks == 0 and pf_at0 and wmma_m_rep == 1):
                        rocdl.sched_barrier(0)
                        issue(prefetch_kt % num_buffers, prefetch_kt, prefetch_tail)
                        rocdl.sched_barrier(0)
                rocdl.sched_dsrd(n_pr * KS_DS)
                for _ks in range_constexpr(n_mma):
                    if const_expr(_ks + 2 - 1 < n_run):
                        rocdl.sched_dsrd(KS_DS)
                    rocdl.sched_mfma(n_acc)
                rocdl.sched_barrier(0)
                for w in late_waits:
                    rocdl.s_wait_dscnt(w)
                tails = []
                for t in range_constexpr(dc):
                    tails.append(ring[(n_run - dc + t) % 2])
                return tails

            def _split_fence(tails, outstanding):
                tdm_ops.tensor_wait(outstanding)
                rocdl.sched_barrier(0)
                rocdl.s_barrier_signal(_WG_BARRIER)
                rocdl.sched_barrier(0)
                for t in range_constexpr(len(tails)):
                    _mma_ks(tails[t])
                rocdl.sched_barrier(0)
                rocdl.s_barrier_wait(_WG_BARRIER)

            def compute_ktile(buf, prefetch_kt, defer_count=0, ks_lo=0, prefetch_tail=False):
                return _compute_body(buf, prefetch_kt, defer_count, ks_lo, prefetch_tail)

            if const_expr(persist):
                hp_a_lane = (wmb + lane16) * fx.Int32(LDS_ROW) + kgrp * fx.Int32(16)
                hp_b_lane = fx.Int32(B_DELTA) + (wnb + lane16) * fx.Int32(LDS_ROW) + kgrp * fx.Int32(16)
                MMA_ORDER = [
                    (wm, (wmma_n_rep - 1 - wn_raw) if (wm % 2 == 1) else wn_raw)
                    for wm in range_constexpr(wmma_m_rep)
                    for wn_raw in range_constexpr(wmma_n_rep)
                ]
            HL = None
            if const_expr(nt_half):
                # nt_half: (m reps, reads per sub-step, matrix ops per sub-step, head_pipe, op order, A lane offset,
                # first row) of the half-height wave grid; its accumulators are c_frags[: matrix ops].
                H_MREP = wmma_m_rep // 2
                H_KSDS = H_MREP * DS_A + wmma_n_rep * DS_B
                H_NACC = H_MREP * wmma_n_rep
                H_WMB = wave_m * (warp_tile_m // 2)
                HL = (
                    H_MREP,
                    H_KSDS,
                    H_NACC,
                    min(head_pipe, H_NACC - H_KSDS),
                    [
                        (wm, (wmma_n_rep - 1 - wn_raw) if (wm % 2 == 1) else wn_raw)
                        for wm in range_constexpr(H_MREP)
                        for wn_raw in range_constexpr(wmma_n_rep)
                    ],
                    (H_WMB + lane16) * fx.Int32(LDS_ROW) + kgrp * fx.Int32(16),
                    H_WMB,
                )

            def _opaque(v):
                # An asm result cannot be rematerialized, so the allocator keeps the address live
                # instead of recomputing it with a VALU add inside the loop.
                i32 = ir.IntegerType.get_signless(32)
                return fx.Int32(
                    _llvm.inline_asm(i32, [_raw(v)], "v_mov_b32 $0, $1", "=v,v", has_side_effects=True)
                )

            def _hp_addrs(s, pin=True, L=None):
                buf = fx.Int32(_bidx(_buf_ptr(s)))
                a_addr, b_addr = buf + (hp_a_lane if const_expr(L is None) else L[5]), buf + hp_b_lane
                return (_opaque(a_addr), _opaque(b_addr)) if const_expr(pin) else (a_addr, b_addr)

            def _hp_a(a_addr, wm, ks):
                return _frag(a_addr, wm * WMMA_M * LDS_ROW + ks * KSB)

            def _hp_b(b_addr, wn, ks):
                return _frag(b_addr, wn * WMMA_N * LDS_ROW + ks * KSB)

            def _hp_load(addrs, ks, L=None):
                m_rep = wmma_m_rep if const_expr(L is None) else L[0]
                act = [_rmem(_hp_a(addrs[0], wm, ks)) for wm in range_constexpr(m_rep)]
                wt = [_rmem(_hp_b(addrs[1], wn, ks)) for wn in range_constexpr(wmma_n_rep)]
                return act, wt

            def _hp_load_into(addrs, dst):
                act, wt = dst
                for wm in range_constexpr(len(act)):
                    act[wm].store(_hp_a(addrs[0], wm, 0))
                for wn in range_constexpr(wmma_n_rep):
                    wt[wn].store(_hp_b(addrs[1], wn, 0))

            def _mma_range(state, lo, hi, L=None):
                act, wt = state
                for wm, wn in (MMA_ORDER if const_expr(L is None) else L[4])[lo:hi]:
                    idx = wm * wmma_n_rep + wn
                    fx.gemm(wmma_atom, c_frags[idx], wt[wn], act[wm], c_frags[idx])

            def _hp_ktile(addrs, head, prefetch_kt=None, prefetch_slot=0, ovl=False, L=None):
                # `head` holds this k-tile's sub-step 0, read in the previous barrier window.
                # `ovl` replaces the prefetch at the head with one before sub-step K_WS // 2, behind a
                # wait-all (this wave's share of the previous tile's store) and a barrier (every wave's).
                # With nt_seam it comes before sub-step nt_c1 - 2, behind this wave's wait-all only.
                # `L`: the half-height wave grid (nt_half), None for the full one.
                ks_ds = KS_DS if const_expr(L is None) else L[1]
                nacc = n_acc if const_expr(L is None) else L[2]
                if const_expr(prefetch_kt is not None):
                    rocdl.sched_barrier(0)
                    issue(prefetch_slot, prefetch_kt)
                    rocdl.sched_barrier(0)
                ring = [head, None]
                for i in range_constexpr(K_WS):
                    load_ks = i + 1
                    if const_expr(ovl and nt_c1 >= 2 and i == nt_c1 - 2):
                        # nt_c1: this wave's job only overwrites the C block its own store read.
                        rocdl.sched_barrier(0)
                        tdm_ops.tensor_wait(0)
                        issue(1, 1)
                        rocdl.sched_barrier(0)
                    if const_expr(ovl and not nt_seam and i == K_WS // 2):
                        rocdl.sched_barrier(0)
                        tdm_ops.tensor_wait(0)
                        _workgroup_barrier()
                        issue(1, 1)
                        rocdl.sched_barrier(0)
                    rocdl.s_wait_dscnt(0)
                    if const_expr(load_ks < K_WS):
                        ring[load_ks % 2] = _hp_load(addrs, load_ks, L)
                    if const_expr(i < K_WS - 1):
                        _mma_ks(ring[i % 2])
                        if const_expr(load_ks < K_WS):
                            for _j in range_constexpr(ks_ds):
                                rocdl.sched_dsrd(1)
                                rocdl.sched_mfma(1)
                            rocdl.sched_mfma(nacc - ks_ds)
                            _hold_live(ring[i % 2])
                        else:
                            rocdl.sched_mfma(nacc)
                    elif const_expr(load_ks < K_WS):
                        rocdl.sched_dsrd(ks_ds)
                    rocdl.sched_barrier(0)
                return ring[(K_WS - 1) % 2]

            def _hp_fence(tail, nxt_addrs, head, L=None):
                ks_ds = KS_DS if const_expr(L is None) else L[1]
                nacc = n_acc if const_expr(L is None) else L[2]
                hp = head_pipe if const_expr(L is None) else L[3]
                tdm_ops.tensor_wait(TDM_PW * (num_buffers - 2))
                rocdl.sched_barrier(0)
                rocdl.s_barrier_signal(_WG_BARRIER)
                rocdl.sched_barrier(0)
                _mma_range(tail, 0, hp, L)
                rocdl.sched_mfma(hp)
                rocdl.sched_barrier(0)
                rocdl.s_barrier_wait(_WG_BARRIER)
                rocdl.sched_barrier(0)
                _hp_load_into(nxt_addrs, head)
                _mma_range(tail, hp, nacc, L)
                for _j in range_constexpr(ks_ds):
                    rocdl.sched_dsrd(1)
                    rocdl.sched_mfma(1)
                rocdl.sched_mfma(nacc - hp - ks_ds)
                _hold_live(tail)
                rocdl.sched_barrier(0)

            def _hp_kloop(n_loop, n_steady, kt_even=None, L=None):
                # Runs after the tile's first fence: k-tile 0 is in buffer 0.
                head = (
                    [
                        fx.make_rmem_tensor(8, fx.Int32)
                        for _ in range_constexpr(wmma_m_rep if const_expr(L is None) else L[0])
                    ],
                    [fx.make_rmem_tensor(8, fx.Int32) for _ in range_constexpr(wmma_n_rep)],
                )
                slots = [_hp_addrs(s, L=L) for s in range_constexpr(num_buffers)]
                _hp_load_into(slots[0], head)
                if const_expr(nt_seam):
                    # Past the tile's last barrier with a memory fence (whose wait would take these
                    # loads in), while the head reads are in flight.
                    _decode_next_issue()
                rocdl.sched_barrier(0)
                # n_loop >= 1 (a dead tile runs one steady k-tile under persist). k-tile kt sits in slot kt % 2.
                tail0 = _hp_ktile(slots[0], head, ovl=True, L=L)
                _hp_fence(tail0, slots[1], head, L)
                n_loop1 = n_loop - fx.Int32(1)
                n_rot1 = n_loop1 // fx.Int32(2)
                for it in range(n_rot1):
                    for r in range_constexpr(2):
                        rr = (r + 1) % 2
                        pf_r = it * fx.Int32(2) + fx.Int32(r + 2)
                        tail_r = _hp_ktile(slots[rr], head, pf_r, r, L=L)
                        _hp_fence(tail_r, slots[r], head, L)
                # At most one steady k-tile is left, at an odd index: slot 1.
                n_done1 = n_rot1 * fx.Int32(2)
                for kr in range(n_loop1 - n_done1):
                    tail_k = _hp_ktile(slots[1], head, n_done1 + kr + fx.Int32(2), 0, L=L)
                    _hp_fence(tail_k, slots[0], head, L)
                if const_expr(nt_seam):
                    nxt_hold[0] = _decode_next_finish()
                    # The second-to-last k-tile's fence has passed, so with an even k-tile count buffer 0 is free.
                    rocdl.sched_barrier(0)
                    if kt_even:
                        _issue_next(*nxt_hold[0])
                    rocdl.sched_barrier(0)
                tail_d = _hp_ktile(_hp_addrs(n_steady % fx.Int32(num_buffers), pin=False, L=L), head, L=L)
                _mma_ks(tail_d)

            def _tile_tail():
                if const_expr(persist and mc_tile_sync == 1):
                    _cluster.cluster_barrier()
                for i in range_constexpr(num_buffers - 1):
                    if const_expr(persist and i == 0):
                        # Workgroup-uniform: only the first tile of a workgroup issues its own
                        # k-tile 0, every later one was prefetched by the previous epilogue.
                        if tile_raw < fx.Int32(C_STEP):
                            issue(0, 0)
                    else:
                        issue(i, i)
                n_steady = K_TILES - (num_buffers - 1)
                # A dead tile runs no steady k-tile, so every fence below
                # sees the counts it always sees, and `live` is wave-uniform so every wave agrees on
                # the trip count. With a peeled tail one steady slot is kept so the peeled index is
                # 0 and never -1, which would address LDS outside the arena.
                n_steady = live.select(n_steady, fx.Int32(1 if const_expr(k_tail or persist) else 0))
                n_peel = 1 if const_expr(k_tail) else 0
                n_loop = (n_steady - 1) if const_expr(n_peel) else n_steady
                kt_even = kt_odd = None
                if const_expr(nt_seam):
                    kt_par = (n_steady + fx.Int32(num_buffers - 1)) % fx.Int32(2)
                    kt_even = kt_par == fx.Int32(0)
                    kt_odd = kt_par != fx.Int32(0)

                def _epi_front(L):
                    # nt_half: the epilogue up to and including the C staging, for the wave grid L (None = full
                    # height).
                    m_rep = wmma_m_rep if const_expr(L is None) else L[0]
                    wmb_ = wmb if const_expr(L is None) else L[6]
                    accs_ = [c_frags[idx].load() for idx in range_constexpr(m_rep * wmma_n_rep)]
                    if kt_even:
                        tdm_ops.tensor_wait(TDM_PW)
                    if kt_odd:
                        tdm_ops.tensor_wait(0)
                    gpu.barrier()
                    if kt_odd:
                        _issue_next(*nxt_hold[0])
                    el16 = _opaque(lane16) if const_expr(hp_epi) else lane16
                    ekg = _opaque(kgrp) if const_expr(hp_epi) else kgrp
                    for wmg in range_constexpr(m_rep):
                        row_rel = wmb_ + wmg * WMMA_M + el16
                        c1_off = (wmb_ + fx.Int32(wmg * WMMA_M)) // fx.Int32(C1_RB) * fx.Int32(C1_SLACK)
                        for wn in range_constexpr(wmma_n_rep):
                            col_rel = wnb + wn * WMMA_N + ekg * 8
                            h = accs_[wmg * wmma_n_rep + wn].to(elem_cls)
                            fx.ptr_store(
                                h.bitcast(fx.Int8),
                                base_ptr + ((row_rel * C_ROW_E + col_rel) * EB + c1_off + PITCH),
                            )

                if const_expr(persist):
                    # In flight: k-tile 0, then (past the first tile) this wave's EPI_OPS store ops of the previous
                    # tile. The first tile issued its k-tile 0 just above, with nothing behind it.
                    if tile_raw < fx.Int32(C_STEP):
                        tdm_ops.tensor_wait(0)
                    _pipeline_fence(outstanding=EPI_OPS)
                    if const_expr(nt_half):
                        # Workgroup-uniform (m_rows comes back readfirstlane'd); dead tiles keep the full grid.
                        hv = (m_rows <= fx.Int32(tile_m // 2)).select(fx.Int32(1), fx.Int32(0))
                        hv = (m_rows > fx.Int32(0)).select(hv, fx.Int32(0))
                        if hv > fx.Int32(0):
                            _hp_kloop(n_loop, n_steady, kt_even, HL)
                            _epi_front(HL)
                        else:
                            _hp_kloop(n_loop, n_steady, kt_even)
                            _epi_front(None)
                    else:
                        _hp_kloop(n_loop, n_steady, kt_even)
                elif const_expr(split_bar):
                    _pipeline_fence(outstanding=TDM_PW * (num_buffers - 2))
                    for kt in range(n_loop):
                        buf = _bidx(_buf_ptr(kt % num_buffers))
                        tails = compute_ktile(buf, kt + (num_buffers - 1), defer_count=1)
                        _split_fence(tails, TDM_PW * (num_buffers - 2))
                    if const_expr(n_peel):
                        kt = n_steady - 1
                        buf = _bidx(_buf_ptr(kt % num_buffers))
                        tails = compute_ktile(buf, kt + (num_buffers - 1), defer_count=1, prefetch_tail=True)
                        _split_fence(tails, TDM_PW * (num_buffers - 2))
                    for j in range_constexpr(num_buffers - 1):
                        kt = n_steady + j
                        buf = _bidx(_buf_ptr(kt % num_buffers))
                        lo = KS_SKIP if const_expr(j == num_buffers - 2) else 0
                        tails = compute_ktile(buf, None, defer_count=1, ks_lo=lo)
                        if const_expr(j < num_buffers - 2):
                            _split_fence(tails, TDM_PW * (num_buffers - 3 - j))
                        else:
                            for t in range_constexpr(len(tails)):
                                _mma_ks(tails[t])
                else:
                    for kt in range(n_loop):
                        buf = _bidx(_buf_ptr(kt % num_buffers))
                        _pipeline_fence(outstanding=TDM_PW * (num_buffers - 2))
                        compute_ktile(buf, kt + (num_buffers - 1))
                    if const_expr(n_peel):
                        kt = n_steady - 1
                        buf = _bidx(_buf_ptr(kt % num_buffers))
                        _pipeline_fence(outstanding=TDM_PW * (num_buffers - 2))
                        compute_ktile(buf, kt + (num_buffers - 1), prefetch_tail=True)
                    for j in range_constexpr(num_buffers - 1):
                        kt = n_steady + j
                        buf = _bidx(_buf_ptr(kt % num_buffers))
                        _pipeline_fence(outstanding=TDM_PW * (num_buffers - 2 - j))
                        compute_ktile(buf, None, ks_lo=KS_SKIP if const_expr(j == num_buffers - 2) else 0)

                # epilogue: accumulators -> LDS -> TDM store, clamped twice (under nt_half `_epi_front` has
                # staged C on the wave grid the tile ran)
                if const_expr(not nt_half):
                    accs = [c_frags[idx].load() for idx in range_constexpr(n_acc)]
                    if const_expr(nt_seam):
                        # The next tile's k-tile 0 (one TDM op per issuing wave) is the only load that may be in
                        # flight.
                        if kt_even:
                            tdm_ops.tensor_wait(TDM_PW)
                        if kt_odd:
                            tdm_ops.tensor_wait(0)
                        gpu.barrier()
                        if kt_odd:
                            _issue_next(*nxt_hold[0])
                    else:
                        _pipeline_fence(outstanding=0)
                    if const_expr(persist and not nt_seam):
                        # Every wave is past its last LDS read and every load has landed, so buffer 0
                        # is free.
                        _issue_next(*nxt_dec)

                    # hp_epi: per-tile opaque lane indices, so the staging addresses cannot be hoisted
                    # out of the persistent loop and held live across the k-loop.
                    e_lane16 = _opaque(lane16) if const_expr(hp_epi) else lane16
                    e_kgrp = _opaque(kgrp) if const_expr(hp_epi) else kgrp

                def _epi_stage(wm_lo, wm_hi):
                    for wm in range_constexpr(wm_hi - wm_lo):
                        wmg = wm_lo + wm
                        row_rel = wmb + wmg * WMMA_M + e_lane16
                        if const_expr(nt_seam):
                            # Workgroup-uniform: a 16-row run never straddles a block.
                            c1_off = (wmb + fx.Int32(wmg * WMMA_M)) // fx.Int32(C1_RB) * fx.Int32(C1_SLACK)
                        for wn in range_constexpr(wmma_n_rep):
                            col_rel = wnb + wn * WMMA_N + e_kgrp * 8
                            h = accs[wmg * wmma_n_rep + wn].to(elem_cls)
                            if const_expr(nt_seam):
                                fx.ptr_store(
                                    h.bitcast(fx.Int8),
                                    base_ptr + ((row_rel * C_ROW_E + col_rel) * EB + c1_off + PITCH),
                                )
                            elif const_expr(C_OFF):
                                fx.ptr_store(
                                    h.bitcast(fx.Int8),
                                    base_ptr + ((row_rel * C_ROW_E + col_rel) * EB + C_OFF),
                                )
                            else:
                                fx.ptr_store(
                                    h.bitcast(fx.Int8), base_ptr + (row_rel * C_ROW_E + col_rel) * EB
                                )

                def _epi_store(r0, rows):
                    if const_expr(r0):
                        ext0 = m_rows - fx.Int32(r0)
                        ext0 = (ext0 > fx.Int32(0)).select(ext0, fx.Int32(0))
                        row0 = fx.Int64(m_row) + fx.Int64(r0)
                    else:
                        ext0, row0 = m_rows, fx.Int64(m_row)
                    gts = _gv(gC_base, row0 * ldc64 + fx.Int64(blk_n), (rows, C_ROW_E), (C_ROW_E, 1))
                    atom = fx.rocdl.make_tdm_atom(
                        gts,
                        [ext0, (n_valid < fx.Int32(tile_n)).select(n_valid, fx.Int32(tile_n))],
                        strides=[ldc64, None],
                        num_warps=4,
                        cache_modifier=0,
                        early_timeout=False,
                    )
                    src = (
                        fx.recast_iter(elem_cls, base_ptr)
                        if const_expr(r0 == 0 and C_OFF == 0)
                        else fx.recast_iter(elem_cls, fx.add_offset(base_ptr, C_OFF + r0 * C_ROW_E * EB))
                    )
                    fx.copy(atom, _lv(src, (rows, C_ROW_E), (C_ROW_E, 1)), gts)

                def _epi_c1():
                    # Block r, from its job region, by the wave that issues job r.
                    n_cols = (n_valid < fx.Int32(tile_n)).select(n_valid, fx.Int32(tile_n))
                    for r in range_constexpr(C1_NREG):
                        if wave == C1_WAVES[r]:
                            r0 = r * C1_RB
                            if const_expr(r0):
                                ext_r = m_rows - fx.Int32(r0)
                                ext_r = (ext_r > fx.Int32(0)).select(ext_r, fx.Int32(0))
                            else:
                                ext_r = m_rows
                            gts = _gv(
                                gC_base,
                                (fx.Int64(m_row) + fx.Int64(r0)) * ldc64 + fx.Int64(blk_n),
                                (C1_RB, C_ROW_E),
                                (C_ROW_E, 1),
                            )
                            atom = fx.rocdl.make_tdm_atom(
                                gts,
                                [ext_r, n_cols],
                                strides=[ldc64, None],
                                num_warps=1,
                                cache_modifier=0,
                                early_timeout=False,
                            )
                            src = fx.recast_iter(elem_cls, fx.add_offset(base_ptr, PITCH + r * C1_REG))
                            fx.copy(atom, _lv(src, (C1_RB, C_ROW_E), (C_ROW_E, 1)), gts)

                if const_expr(nt_half):
                    _workgroup_barrier()
                    _epi_c1()
                elif const_expr(epi_chunk > 1):
                    EPI_REP = wmma_m_rep // epi_chunk
                    EPI_ROWS = EPI_REP * WMMA_M
                    for ch in range_constexpr(epi_chunk):
                        _epi_stage(ch * EPI_REP, (ch + 1) * EPI_REP)
                        _workgroup_barrier()
                        for i in range_constexpr(2):
                            _epi_store(i * warp_tile_m + ch * EPI_ROWS, EPI_ROWS)
                elif const_expr(nt_seam):
                    _epi_stage(0, wmma_m_rep)
                    _workgroup_barrier()
                    _epi_c1()
                else:
                    _epi_stage(0, wmma_m_rep)
                    _workgroup_barrier()
                    _epi_store(0, tile_m)  # one band covering the whole tile
                if const_expr(not persist):
                    tdm_ops.tensor_wait(0)

            _tile_tail()

        def _first_carry(raw0):
            # The decode of a workgroup's first tile, as the carry of `_one_tile`.
            bm0, bn0 = _tile_coords(raw0)
            if const_expr(tt_dec):
                d0 = _decode_m_tile_tt_finish(
                    _decode_m_tile_tt_issue(_i32_table(arg_mtiles), bm0, N_GROUPS, M_TILES)
                )
            else:
                d0 = _decode_m_tile_span_vec_finish(
                    _decode_m_tile_span_vec_issue(_i32_table(arg_mtiles), bm0, N_GROUPS, lane),
                    N_GROUPS,
                    tile_m,
                    lane,
                )
            c = fx.make_rmem_tensor(8, fx.Int32)
            zero = fx.Int32(0)
            c.store(Vec.from_elements([*d0[:5], bm0, bn0, zero], fx.Int32))
            return c

        if const_expr(persist):
            # Workgroup-uniform trip count over the prefix [0, L) of the tile space that holds
            # every live tile: L is the live m-tile count rounded up to a whole `group_m` group
            # and then to a whole XCD span, so the group decode and the band remap both map the
            # prefix onto itself. Tiles of the prefix that are still dead skip their K loop.
            mt0 = _i32_table(arg_mtiles)
            nlm = rocdl.readfirstlane(T.i32, mt0[pid * fx.Int32(0) + fx.Int32(N_GROUPS - 1)])
            nlm = (nlm > fx.Int32(M_TILES)).select(fx.Int32(M_TILES), nlm)
            nlm = (nlm < fx.Int32(0)).select(fx.Int32(0), nlm)
            # The same prefix in the cluster tile space, walked a whole cluster at a time:
            # every peer of a cluster derives the trip count from `mc_cid` alone.
            nlm = (nlm + fx.Int32(mc_m - 1)) // fx.Int32(mc_m)
            if const_expr(group_m // mc_m > 1):
                nlm = (
                    (nlm + fx.Int32(group_m // mc_m - 1))
                    // fx.Int32(group_m // mc_m)
                    * fx.Int32(group_m // mc_m)
                )
                nlm = (nlm > fx.Int32(M_C)).select(fx.Int32(M_C), nlm)
            n_live_c = nlm * fx.Int32(N_C)
            if const_expr(XCD_SPAN_C):
                n_live_c = (
                    (n_live_c + fx.Int32(XCD_SPAN_C - 1)) // fx.Int32(XCD_SPAN_C) * fx.Int32(XCD_SPAN_C)
                )
                n_live_c = (n_live_c > fx.Int32(TOTAL_C)).select(fx.Int32(TOTAL_C), n_live_c)
            n_t = (n_live_c - mc_cid + fx.Int32(C_STEP - 1)) // fx.Int32(C_STEP)
            carry = _first_carry(mc_cid) if const_expr(nt_seam) else None
            for _t in range(n_t):
                _one_tile(mc_cid + _t * fx.Int32(C_STEP), carry)
            tdm_ops.tensor_wait(0)
        else:
            _one_tile(pid)

    # The cluster geometry must reach both the kernel and the launch, or the cluster never forms.
    kernel_grouped_nt(
        arg_c,
        arg_a,
        arg_b,
        arg_mtiles,
        K,
        i32_n,
        i32_lda,
        i32_ldb,
        i32_ldc,
        value_attrs=({"rocdl.cluster_dims": f"{MC},1,1"} if persist else None),
    ).launch(
        grid=(GRID, 1, 1),
        block=(block, 1, 1),
        stream=stream,
        cluster=((MC, 1, 1) if persist else None),
    )


_launch_grouped_gemm_bf16_nt.compile_hints["llvm_options"] = {
    "amdgpu-expert-scheduling-mode": True,
}
