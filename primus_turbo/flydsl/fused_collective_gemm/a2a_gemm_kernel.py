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

"""A2AGemm: an all-to-all from head-sharded to sequence-sharded rows fused into the GEMM that
consumes them (push mode), with an optional residual epilogue.

Every rank holds rows of the full sequence for its ``K_r`` columns (its heads), as up to three
tensors (``q``, ``k``, ``v`` grads ``[n * M, h_x, d]``) whose heads interleave in ``G`` groups of
``(nq, nk, nv) / G`` heads, the weight's row order; the output projection is ``G = 1``,
``nk = nv = 0``. Push work moves the rows of destination ``dst``'s sequence slice into ``dst``'s symmetric
recv bank at column block ``rank`` and raises ``dst``'s flag ``(m_tile, rank)``. The recv bank is
row-major ``[M, n * K_r]``: the GEMM's ``A``. A GEMM tile walks K one source segment at a time in
the order the segments land, waiting for each segment's flag before its first load of it; the order
is fixed per (m-tile, rank), so the accumulation is bitwise deterministic.

The first ``num_push`` blocks claim push units (m-major, so early m-tiles complete first) until none
are left, then compute the last tiles. A block only waits once every unit is claimed by a running
block, so the launch cannot deadlock whatever the grid size.
"""

import functools

import flydsl.compiler as flyc
import flydsl.expr as fx
import torch
from flydsl.compiler.ast_rewriter import ASTRewriter
from flydsl.expr import arith, const_expr, range_constexpr
from flydsl.expr.typing import Vector as Vec

from primus_turbo.flydsl.deep_ep.common import _asm, ld_lds, st_lds
from primus_turbo.flydsl.deep_ep.launch_cache import run_launcher
from primus_turbo.flydsl.fused_collective_gemm.common import (
    BLOCK_THREADS,
    NUM_XCDS,
    SPIN_TIMEOUT,
    STATE_ASSIST,
    STATE_TILE,
    STATE_XCD_TILE,
    SYS_NT,
    VEC_BF16,
    VEC_I32,
    WARP,
    _all_reached,
    claim_unit,
    copy_rows,
    exit_and_bump_epoch,
    i64_base,
    opaque_tid,
    read_clock,
    spin_flags,
)
from primus_turbo.flydsl.fused_collective_gemm.workspace import (
    FLAG_BYTES,
    FLAG_REGION_BYTES,
    FLAGS_PER_REGION,
)
from primus_turbo.flydsl.grouped_gemm.grouped_gemm_bf16_kernel import (
    grouped_gemm_bf16_variable_k_tile,
)
from primus_turbo.flydsl.mega.bf16.gemm_bf16_kernel import (
    _make_shared_storage,
    gemm_bf16_tile,
)
from primus_turbo.flydsl.utils.buffer_ops import (
    buffer_load,
    buffer_store,
    create_buffer_resource,
    create_buffer_resource_from_addr,
    extract_base_index,
)
from primus_turbo.flydsl.utils.gemm_helper import (
    StoreCBf16,
    _pack_out_pair,
    emit_if_then,
    make_bf16_fp16_tile_tensor,
    make_row_band_resource,
    make_value_attrs,
)
from primus_turbo.flydsl.utils.prims import (
    _readfirstlane_i32,
    _wave_count_le_i32,
    atomic_add,
    cast,
    ceildiv,
    ld,
    memory_fence,
    spin_timed_out,
    st,
)

# K chunk of the variable-K wgrad tile (CHUNK x BLOCK_K rows) and its LDS chunk stride
_WGRAD_CHUNK_ROWS = 256
_WGRAD_LDS_CHUNK_STRIDE = 1152
# m-tile flags a wgrad tile polls at its start
_LOOKAHEAD = 16
# rows of one piece of the own-row copy, and the flag slot of the first m-tile's piece counter (the
# flags of every launch stay below it)
_SELF_ROWS = 32
_SELF_COUNTERS_AT = FLAGS_PER_REGION // 2
# rows of one unit of the gathered copy made after the tiles (_og_loop)
_OG_ROWS = 16
# A rows of a GEMM tile up to which its gathered copy stays inside the tile (a2a_gemm)
_OG_TILE_BYTES = 4 << 20


def _residual_store_c(residual):
    """A ``StoreCBf16`` writing ``C = acc + residual``. Defined in a function so the kernel cache key
    (which hashes the source of functions the launcher reaches) covers the class body."""

    class _StoreCBf16Residual(StoreCBf16):
        """``C = acc + R`` with the add in fp32 before the one bf16 rounding (an unfused ``+ residual``
        after a bf16 GEMM output rounds twice). Only the paired-column store of a full ``BLOCK_N = 256``
        tile is implemented: the GEMM asserts ``N % BLOCK_N == 0``."""

        def __init__(self, C, c_rows, c_cols, out_ty, cache_modifier=0):
            super().__init__(C, c_rows, c_cols, out_ty, cache_modifier=cache_modifier)
            self.r_base = extract_base_index(residual)

        def store_band_pair16(self, frag_even, frag_odd, base_row, base_col, n_tiles_b, mask_cols=True):
            rsrc = make_row_band_resource(self.c_base, base_row, self.c_rows, self.c_cols, 2)
            res_rsrc = make_row_band_resource(self.r_base, base_row, self.c_rows, self.c_cols, 2)
            n_tiles_a = len(frag_even) // n_tiles_b
            lane_col = self.lane_id % 16
            row_bytes = self.c_cols * 2
            col_ok = [
                (base_col + (j * 16 + lane_col) * 2 < self.c_cols) if mask_cols else None
                for j in range_constexpr(n_tiles_b)
            ]
            base_off = ((self.lane_id // 16) * 4) * row_bytes + (base_col + lane_col * 2) * 2
            for ti in range_constexpr(n_tiles_a):
                offs = [base_off + (ti * 16 + r) * row_bytes for r in range_constexpr(4)]
                res = [
                    [
                        Vec.from_elements(
                            [
                                buffer_load(
                                    res_rsrc, (off + j * 64) // 4, vec_width=1, dtype=fx.T.i32, mask=col_ok[j]
                                )
                            ],
                            fx.Int32,
                        ).bitcast(fx.BFloat16)
                        for j in range_constexpr(n_tiles_b)
                    ]
                    for off in offs
                ]
                for r in range_constexpr(4):
                    for j in range_constexpr(n_tiles_b):
                        t = ti * n_tiles_b + j
                        packed = _pack_out_pair(
                            Vec(frag_even[t])[r] + res[r][j][0].to(fx.Float32),
                            Vec(frag_odd[t])[r] + res[r][j][1].to(fx.Float32),
                            self.out_ty,
                        )
                        buffer_store(
                            Vec.from_elements([packed], fx.Int32).bitcast(self.out_ty),
                            rsrc,
                            offs[r] + j * 64,
                            mask=col_ok[j],
                            cache_modifier=self.cache_modifier,
                            offset_is_bytes=True,
                        )

        def _unsupported(self, *args, **kwargs):
            raise NotImplementedError("the residual epilogue only covers full 256-wide column tiles")

        store = store_band16 = store_trans16 = _unsupported

    return _StoreCBf16Residual


def _wgrad_slice_store_c(PART, DW, N, S, p, tile, num_peer):
    """Stores of a weight-gradient tile cut into ``S`` slices over M (``StoreCBf16.store_band16``):
    ``(partial, last)``. Slices ``0 .. S - 2`` keep their fp32 accumulators unrounded in ``PART`` (256 x 256 slot ``s * num_peer +
    tile`` for slice ``s``; this one is slice ``p``), as the waves hold them: a store per vector of 4, the
    lanes of a wave side by side (1 KB a store; row-major they are 128 scalar stores a thread, ~25 us
    of a tile, and with each thread's vectors back to back a store scatters over 64 lines: +20 %). The
    last slice adds them to its own in slice order (deterministic) and rounds once into the bf16
    ``DW``. System-scope traffic: the slices of a tile run on any XCD. Defined in a function so the
    kernel cache key covers the class bodies (see ``_residual_store_c``)."""
    part_bytes = (S - 1) * num_peer * 256 * 256 * 4

    class _Slots:
        def __init__(self):
            self.rsrc = create_buffer_resource(PART, num_records_bytes=part_bytes)
            self.calls = 0

        def offsets(self, slots, count):
            """dword index of this thread's next ``count`` vectors in each of ``slots``."""
            lane, wave = fx.thread_idx.x % fx.Int32(WARP), fx.thread_idx.x // fx.Int32(WARP)
            first = (wave * fx.Int32(32) + fx.Int32(self.calls * count)) * fx.Int32(
                WARP * 4
            ) + lane * fx.Int32(4)
            self.calls += 1
            return [
                [sl * fx.Int32(256 * 256) + first + fx.Int32(v * WARP * 4) for v in range(count)]
                for sl in slots
            ]

    class _Partial(_Slots):
        def store_band16(
            self, c_frags, base_row, base_col, col_step, n_tiles_a, n_tiles_b, row_bound, mask_n=False
        ):
            assert not mask_n and len(c_frags) * n_tiles_a * n_tiles_b == 16
            vecs = [f for frags in c_frags for f in frags]
            for off, v in zip(self.offsets([p * fx.Int32(num_peer) + tile], 16)[0], vecs):
                buffer_store(Vec(v).bitcast(fx.Int32), self.rsrc, off, cache_modifier=SYS_NT)

    class _Last(_Slots):
        def __init__(self):
            super().__init__()
            self.c_base = extract_base_index(DW)
            self.lane_id = fx.thread_idx.x % 64

        def store_band16(
            self, c_frags, base_row, base_col, col_step, n_tiles_a, n_tiles_b, row_bound, mask_n=False
        ):
            assert not mask_n and len(c_frags) * n_tiles_a * n_tiles_b == 16
            rsrc = make_row_band_resource(self.c_base, base_row, row_bound, N, 2)
            offs = self.offsets([tile + fx.Int32(s * num_peer) for s in range(S - 1)], 16)
            # every partial of the band before its stores
            parts = [
                [
                    Vec(
                        buffer_load(self.rsrc, offs[s][v], vec_width=4, dtype=fx.T.i32, cache_modifier=SYS_NT)
                    )
                    for s in range_constexpr(S - 1)
                ]
                for v in range_constexpr(16)
            ]
            row_bytes = N * 2
            base_off = ((self.lane_id // 16) * 4) * row_bytes + (base_col + self.lane_id % 16) * 2
            for q in range_constexpr(len(c_frags)):
                for t in range_constexpr(n_tiles_a * n_tiles_b):
                    ti, j = t // n_tiles_b, t % n_tiles_b
                    v = q * n_tiles_a * n_tiles_b + t
                    acc = parts[v][0].bitcast(fx.Float32)
                    for s in range_constexpr(1, S - 1):
                        acc = acc + parts[v][s].bitcast(fx.Float32)
                    acc = acc + Vec(c_frags[q][t])
                    for r in range_constexpr(4):
                        buffer_store(
                            acc[r].to(fx.BFloat16),
                            rsrc,
                            base_off + (ti * 16 + r) * row_bytes + q * col_step * 2 + j * 32,
                            offset_is_bytes=True,
                        )

    return _Partial, _Last


def _claim(thread_index, state_base, claim_slot, counter):
    """``claim_unit`` evaluating ``thread_index == 0`` anew, for the claim loops below that claim once at
    the top of every pass. The usual ``claim; while: ...; claim`` shape lost its loop structure after
    the own-row copy loop: the two claims merged into one shared ``thread_index == 0`` diamond entered
    from both the entry and the latch, and the irreducible loop ran lanes 1-63 of wave 0 through the
    barriers without lane 0's claim (stale claims, no tile claimed, a hang). The opaque lane index
    keeps jump threading from carrying an earlier ``thread_index == 0`` across the back edge."""
    return claim_unit(opaque_tid(thread_index), state_base, claim_slot, counter)


@ASTRewriter.transform
def _claim_xcd_tile(thread_index, state_base, claim_slot, **c):
    """Next claim position (``_run_tile``) of the block's XCD group (block ``i`` runs on XCD
    ``i % NUM_XCDS``), the tile count when none is left. The XCDs form ``xcd_groups`` groups (XCD ``x`` in group ``x % xcd_groups``), each
    owning as many tile columns: a group walks the m-tiles in landing order over its columns, and once
    its tiles are claimed its blocks take from the other groups' in turn.

    The tile's loads bound it, not its MFMAs (a 128-row tile costs a third more per row than a 256-row
    one for reloading the same weights). Claimed m-major off one counter, the tiles of a weight
    column block spread over all the XCDs and each fetches it again; kept on few XCDs, the tiles of a
    wave walk K together and share those lines in an L2 (32K n = 4 o_proj: Qwen3-235B 793 -> 730 us,
    Llama3.1-8B 415 -> 386 us; an XCD taking whole m-tiles instead: +3..+14 %). Equal shares keep every
    group at the same m-tile, so none runs ahead of the rows.

    The weight-gradient tiles sit in the same claim order, ``n_tiles`` columns wide as well (their
    column: the ``XB`` column block they reduce), so a group keeps its columns through them (32K n = 4
    bwd QKV +dW: Llama3.1-8B 862 -> 821 us, Llama3.1-70B 2342 -> 2305 us)."""
    n_tiles, total, G = c["n_tiles"], c["num_claims"], c["xcd_groups"]
    cols, claim_rows = n_tiles // G, total // n_tiles
    if thread_index == fx.Int32(0):
        block_index, _b, _c = fx.block_idx
        group = block_index % fx.Int32(G)
        s = fx.Int32(0)
        unit = fx.Int32(total)
        while s < fx.Int32(G):
            v = (group + s) % fx.Int32(G)
            i = cast(
                atomic_add(state_base, fx.Int32(STATE_XCD_TILE) + v, fx.Int64(1), scope="agent"), fx.T.i32
            )
            row = i // fx.Int32(cols)
            found = row < fx.Int32(claim_rows)
            unit = arith.select(
                found, row * fx.Int32(n_tiles) + v * fx.Int32(cols) + i % fx.Int32(cols), unit
            )
            s = arith.select(found, fx.Int32(G), s + fx.Int32(1))
        st_lds(claim_slot, 0, unit)
    # s_barrier does not wait for LDS traffic: drain the store, then the reads
    fx.rocdl.s_waitcnt(0)
    fx.gpu.barrier()
    unit = _readfirstlane_i32(ld_lds(claim_slot, 0))
    fx.rocdl.s_waitcnt(0)
    fx.gpu.barrier()
    return unit


def _o_resources(tensors, rows, **c):
    """Buffer resources of the ``q``, ``k``, ``v`` row tensors (``rows`` rows each)."""
    return [
        create_buffer_resource(t, num_records_bytes=max(rows * h * c["head_dim"] * 2, 4))
        for t, h in zip(tensors, (c["nq"], c["nk"], c["nv"]))
    ]


def _o_row(t, dst, M, seq_local, num_ranks, is_bshd):
    """Row of ``O`` (full sequence) holding token ``t`` of ``dst``'s sequence slice."""
    if is_bshd:
        bi = t // fx.Int32(seq_local)
        return t + bi * fx.Int32(seq_local * (num_ranks - 1)) + dst * fx.Int32(seq_local)
    return dst * fx.Int32(M) + t


@ASTRewriter.transform
def _copy_rows_to(thread_index, t0, rows, dst, dst_heap, bank_offset, o_res, **c):
    """Rows ``[t0, t0 + rows)`` of ``dst``'s sequence slice into ``dst``'s recv bank, retired on return."""
    M, K, K_r, rank, num_ranks = c["M"], c["K"], c["K_r"], c["rank"], c["num_ranks"]
    G, d = c["G"], c["head_dim"]
    recv_res = create_buffer_resource_from_addr(dst_heap + bank_offset, num_records_bytes=c["M_pad"] * K * 2)
    heads = (c["nq"], c["nk"], c["nv"])
    vecs_per_head = d // VEC_BF16
    group_vecs = sum(heads) // G * vecs_per_head
    for x in range_constexpr(3):
        h_x = heads[x]
        if const_expr(h_x > 0):
            vecs_per_row = h_x * vecs_per_head
            per_group = h_x // G
            head_off = sum(heads[:x]) // G

            def coords(v, vecs_per_row=vecs_per_row, per_group=per_group, head_off=head_off):
                r = v // fx.Int32(vecs_per_row)
                col = v % fx.Int32(vecs_per_row)
                head = col // fx.Int32(vecs_per_head)
                dst_col = (
                    (head // fx.Int32(per_group)) * fx.Int32(group_vecs)
                    + (head % fx.Int32(per_group) + fx.Int32(head_off)) * fx.Int32(vecs_per_head)
                    + col % fx.Int32(vecs_per_head)
                )
                t = t0 + r
                o_row = _o_row(t, dst, M, c["seq_local"], num_ranks, c["is_bshd"])
                src_word = (o_row * fx.Int32(vecs_per_row) + col) * fx.Int32(VEC_I32)
                dst_word = t * fx.Int32(K // 2) + (fx.Int32(rank * K_r // VEC_BF16) + dst_col) * fx.Int32(
                    VEC_I32
                )
                return src_word, dst_word, (r < fx.Int32(rows)) & (t < fx.Int32(M))

            copy_rows(thread_index, rows * vecs_per_row, coords, o_res[x], recv_res, 0, SYS_NT)
    fx.rocdl.s_waitcnt(0)
    fx.gpu.barrier()


@ASTRewriter.transform
def _push_unit(thread_index, m_sub, dst, dst_heap, bank_offset, o_res, epoch, **c):
    """Rows of sub-tile ``m_sub`` of ``dst``'s sequence slice into ``dst``'s recv bank, then ``dst``'s flag."""
    rows = c["BM"] // c["push_split"]
    _copy_rows_to(thread_index, m_sub * fx.Int32(rows), rows, dst, dst_heap, bank_offset, o_res, **c)
    if thread_index == fx.Int32(0):
        flag_base = dst_heap + fx.Int64(c["flag_region"] * FLAG_REGION_BYTES)
        # no release (an L2 writeback per unit): the bank stores are system scope (SYS_NT), and the
        # wait above retired them before the flag goes out
        st(
            flag_base,
            m_sub * fx.Int32(c["num_ranks"]) + fx.Int32(c["rank"]),
            epoch,
            scope="sys",
            order="relaxed",
        )


@ASTRewriter.transform
def _self_copy(thread_index, state_base, claim_slot, flag_base, my_base, bank_offset, o_res, epoch, **c):
    """This rank's own rows into its recv bank, in ``_SELF_ROWS``-row pieces claimed by every block
    before its first tile; the block finishing an m-tile's last piece raises its flag. Spread over
    all the CUs the local copy is short, so the own-source wgrad tiles claimed next start on landed
    rows, and the pushers keep to the peers."""
    rank, num_ranks = c["rank"], c["num_ranks"]
    per_tile = c["BM"] // _SELF_ROWS
    num_pieces = fx.Int32(c["M"] // _SELF_ROWS)
    more = fx.Int32(1)
    while more == fx.Int32(1):
        piece = _claim(thread_index, state_base, claim_slot, STATE_ASSIST)
        if piece < num_pieces:
            _copy_rows_to(
                thread_index,
                piece * fx.Int32(_SELF_ROWS),
                _SELF_ROWS,
                fx.Int32(rank),
                my_base,
                bank_offset,
                o_res,
                **c,
            )
            if thread_index == fx.Int32(0):
                m_tile = piece // fx.Int32(per_tile)
                counter = fx.Int32(_SELF_COUNTERS_AT) + m_tile
                # every piece retired its stores before its count, as _push_unit before its flag
                done = atomic_add(flag_base, counter, fx.Int64(1), scope="agent")
                if done == fx.Int64(per_tile - 1):
                    st(flag_base, counter, fx.Int64(0))
                    st(
                        flag_base,
                        m_tile * fx.Int32(num_ranks) + fx.Int32(rank),
                        epoch,
                        scope="sys",
                        order="relaxed",
                    )
        more = arith.select(piece < num_pieces, fx.Int32(1), fx.Int32(0))


@ASTRewriter.transform
def _push_loop(thread_index, state_base, claim_slot, peers_base, bank_offset, o_res, epoch, trace_base, **c):
    """Claim ``(m_sub, dst = rank + i)`` units (``m_sub``: a ``BM / push_split``-row sub-tile) until
    none are left and push each one. Rank ``r`` walks the m-tiles from ``r * stagger`` on, so the
    sources of one m-tile land at ``n`` different times (see ``_arrival_k_seg``). With ``self_first``
    the own rows are copied by the tile blocks (``_self_copy``): only the peers' units."""
    num_ranks, S, skip = c["num_ranks"], c["push_split"], int(c["self_first"])
    m_tiles = ceildiv(c["M"], c["BM"])
    dsts = num_ranks - skip
    num_units = dsts * m_tiles * S
    unit = claim_unit(thread_index, state_base, claim_slot)
    while unit < fx.Int32(num_units):
        pos = unit // fx.Int32(dsts)
        m_tile = (pos // fx.Int32(S) + fx.Int32(c["rank"] * c["stagger"])) % fx.Int32(m_tiles)
        m_sub = m_tile * fx.Int32(S) + pos % fx.Int32(S)
        dst = (fx.Int32(c["rank"] + skip) + unit % fx.Int32(dsts)) % fx.Int32(num_ranks)
        dst_heap = ld(peers_base, dst, dtype=fx.T.i64)
        if const_expr(trace_base is not None):
            if thread_index == fx.Int32(0):
                st(trace_base, fx.Int32(c["trace_units_at"]) + unit * fx.Int32(2), read_clock())
        _push_unit(thread_index, m_sub, dst, dst_heap, bank_offset, o_res, epoch, **c)
        if const_expr(trace_base is not None):
            if thread_index == fx.Int32(0):
                st(trace_base, fx.Int32(c["trace_units_at"]) + unit * fx.Int32(2) + 1, read_clock())
        unit = claim_unit(thread_index, state_base, claim_slot)


def _arrival_k_seg(flag_base, tile_m, epoch, trace_base=None, trace_idx=None, landed=False, **c):
    """The K walk of an m-tile: one segment per source, in the order the sources' rows land.

    Source ``s`` pushes m-tile ``i`` at position ``(i - s * D) mod m_tiles`` of its walk, so the
    earliest source of ``i`` is ``first = min(i // D, n - 1)`` and the rest follow ``first - 1, ...``
    cyclically. In step (``D = 0``) every source pushes ``i`` to itself first, then to ``s + 1, ...``,
    so this rank's own rows land first and source ``rank - j`` lands ``j``-th. The order depends on
    ``i`` and the rank only: the accumulation stays bitwise deterministic. Each wave waits for a
    segment's flags itself before its first load of it; ``landed`` (every flag already checked) walks
    the same order without the waits."""
    num_ranks, D, S, rank = c["num_ranks"], c["stagger"], c["push_split"], c["rank"]

    class _ArrivalKSeg:
        seg_len = c["K_r"] // 64

        def __init__(self):
            if D > 0:
                lead = tile_m // fx.Int32(D)
                self.first = arith.select(lead < fx.Int32(num_ranks - 1), lead, fx.Int32(num_ranks - 1))
            else:
                self.first = fx.Int32(rank)

        def src(self, seg):
            return (self.first + fx.Int32(num_ranks) - seg) % fx.Int32(num_ranks)

        def chunk_base(self, seg):
            return self.src(seg) * fx.Int32(self.seg_len)

        def wait(self, seg):
            if const_expr(landed):
                return
            src = self.src(seg)
            slots = [(tile_m * fx.Int32(S) + fx.Int32(sub)) * fx.Int32(num_ranks) + src for sub in range(S)]
            spin_flags(flag_base, slots, epoch, rank, src, "a2a_gemm", report=False)
            # recv rows are rewritten by peers every 2 epochs: the tile's first wait drops what this CU /
            # XCD still caches of them. No block reads a row before its flag, so later segments only
            # need their loads ordered after the flag.
            memory_fence(order="acquire", scope="sys" if seg == 0 else "wavefront")
            if const_expr(trace_base is not None and seg == num_ranks - 1):
                emit_if_then(fx.thread_idx.x == fx.Int32(0), lambda: st(trace_base, trace_idx, read_clock()))

    return _ArrivalKSeg()


def _wgrad_k_hook(flag_base, src, epoch, horizon_slot, **c):
    """Waits of a weight-gradient tile, whose ``A`` columns all come from source ``src``: before the
    loads of K chunk ``k`` (``_WGRAD_CHUNK_ROWS`` rows, two 64-row steps prefetched past it), the
    m-tiles those loads reach; only ``src``'s flags. Returns ``(hook, k_hook_from)``.

    A wait drains the wave's prefetches and costs a system-scope round trip, and a hook in the chunk
    loop slows it even when it does not wait (a wgrad tile ran 2.4x as long). So the tile first polls
    the flags of its first ``_LOOKAHEAD`` m-tiles at once, and of all of them: the chunks they cover
    run a loop without the hook (all of them once the exchange is done). Past them each wave keeps a
    horizon in LDS (``horizon_slot``), every m-tile below which has landed: the prologue polls the next
    ``_LOOKAHEAD`` m-tiles without blocking and moves it past them when all have landed, and chunks
    below the horizon skip the wait. A wait itself does not poll ahead: with the rows still in
    flight that only costs (Qwen3-30B bwd QKV 8K +3 %)."""
    num_ranks, S, rank, BM = c["num_ranks"], c["push_split"], c["rank"], c["BM"]
    m_tiles = ceildiv(c["M"], BM)
    per_chunk = _WGRAD_CHUNK_ROWS // BM
    # last row a chunk loads: (k + 1) * CHUNK_ROWS + 2 * 64 - 1
    lead = (_WGRAD_CHUNK_ROWS + 2 * 64 - 1) // BM
    look = max(1, _LOOKAHEAD // S)
    wave_slot = fx.Int32(1) + fx.thread_idx.x // fx.Int32(WARP)

    def clip(t):
        return arith.select(t < fx.Int32(m_tiles), t, fx.Int32(m_tiles - 1))

    def slots(tiles):
        return [
            (t * fx.Int32(S) + fx.Int32(sub)) * fx.Int32(num_ranks) + src for t in tiles for sub in range(S)
        ]

    def wait(tiles):
        spin_flags(flag_base, slots(tiles), epoch, rank, src, "a2a_gemm wgrad", report=False)

    def advance(nxt):
        """m-tiles below ``nxt`` have landed: the horizon is ``nxt``, or ``nxt + look`` if those have too."""
        ahead = _all_reached(flag_base, slots([clip(nxt + fx.Int32(i)) for i in range(look)]), epoch)
        st_lds(horizon_slot, wave_slot, arith.select(ahead, nxt + fx.Int32(look), nxt))

    # m-tiles [0, landed) have landed; ordered before the loads by the prologue's acquire
    first = min(look, m_tiles)
    first_landed = _all_reached(flag_base, slots([fx.Int32(t) for t in range(first)]), epoch)
    landed = arith.select(first_landed, fx.Int32(first), fx.Int32(0))
    if m_tiles > first:
        # Started after the exchange (most wgrad tiles): the whole walk without the hook. Past the
        # horizon every chunk would wait, and each wait drains the prefetches (GLM-4.7 128K: ~100
        # per tile, 1230 vs 790 us). One flag per lane and m-tile, one ballot.
        lane = fx.thread_idx.x % fx.Int32(WARP)
        ok = None
        for j in range(ceildiv(m_tiles, WARP)):
            t = lane + fx.Int32(j * WARP)
            r = _all_reached(
                flag_base, slots([arith.select(t < fx.Int32(m_tiles), t, fx.Int32(m_tiles - 1))]), epoch
            )
            ok = r if ok is None else ok & r
        missing = arith.select(ok, fx.Int32(0), fx.Int32(1))
        all_landed = _wave_count_le_i32(missing, fx.Int32(0)) == fx.Int32(WARP)
        landed = arith.select(all_landed, fx.Int32(m_tiles), landed)
    # first chunk whose loads reach m-tile ``landed``: hi(k) = k * per_chunk + lead >= landed
    k_hook_from = arith.select(
        landed >= fx.Int32(m_tiles),
        fx.Int32(2**30),
        arith.select(
            landed > fx.Int32(lead),
            (landed - fx.Int32(lead - per_chunk + 1)) // fx.Int32(per_chunk),
            fx.Int32(0),
        ),
    )

    def hook(k):
        if const_expr(isinstance(k, int)):
            # prologue: the first two 64-row steps; see _arrival_k_seg.wait for the sys scope
            wait([fx.Int32(0)])
            advance(arith.select(landed > fx.Int32(1), landed, fx.Int32(1)))
            memory_fence(order="acquire", scope="sys")
        else:
            hi = k * fx.Int32(per_chunk) + fx.Int32(lead)

            def wait_chunk():
                wait([clip(hi - fx.Int32(i)) for i in range(per_chunk)])
                st_lds(horizon_slot, wave_slot, hi + fx.Int32(1))
                memory_fence(order="acquire", scope="wavefront")

            horizon = _readfirstlane_i32(ld_lds(horizon_slot, wave_slot))
            emit_if_then(clip(hi) >= horizon, wait_chunk)

    return hook, k_hook_from


def _claimed_tile(q, **c):
    """Tile of claim ``q``: m-tiles in the order their last source lands (equal ``i mod D`` together)."""
    num_ranks, D, n_tiles = c["num_ranks"], c["stagger"], c["n_tiles"]
    q_m = q // fx.Int32(n_tiles)
    tile_m = q_m
    if D > 0:
        tile_m = arith.select(
            q_m < fx.Int32(num_ranks * D),
            (q_m % fx.Int32(num_ranks)) * fx.Int32(D) + q_m // fx.Int32(num_ranks),
            q_m,
        )
    return tile_m, q % fx.Int32(n_tiles)


@ASTRewriter.transform
def _all_landed(thread_index, flag_base, claim_slot, tile_m, epoch, **c):
    """1 when every source's rows of ``tile_m`` have landed (all its sub-tiles), else 0; one poll by
    thread 0, broadcast so the whole block takes the same tile body."""
    num_ranks, S = c["num_ranks"], c["push_split"]
    if thread_index == fx.Int32(0):
        slots = [tile_m * fx.Int32(S * num_ranks) + fx.Int32(i) for i in range(S * num_ranks)]
        ok = _all_reached(flag_base, slots, epoch)
        st_lds(claim_slot, 0, arith.select(ok, fx.Int32(1), fx.Int32(0)))
    fx.rocdl.s_waitcnt(0)
    fx.gpu.barrier()
    landed = _readfirstlane_i32(ld_lds(claim_slot, 0))
    fx.rocdl.s_waitcnt(0)
    fx.gpu.barrier()
    return landed


@ASTRewriter.transform
def _wait_all(thread_index, flag_base, tile_m, epoch, **c):
    """Every source's rows of ``tile_m`` have landed (all its sub-tiles)."""
    num_ranks, S = c["num_ranks"], c["push_split"]
    if thread_index == fx.Int32(0):
        slots = [tile_m * fx.Int32(S * num_ranks) + fx.Int32(i) for i in range(S * num_ranks)]
        spin_flags(flag_base, slots, epoch, c["rank"], -1, "a2a_gemm", report=False)
    fx.rocdl.s_waitcnt(0)
    fx.gpu.barrier()
    # recv rows are rewritten by peers every 2 epochs: drop what this CU / XCD still caches of them
    memory_fence(order="acquire", scope="sys")


@ASTRewriter.transform
def _wait_src_rows(flag_base, src, epoch, **c):
    """Every m-tile of source ``src`` has landed (step: one flag each); each lane spins on its own."""
    num_ranks, m_tiles = c["num_ranks"], ceildiv(c["M"], c["BM"])
    lane = fx.thread_idx.x % fx.Int32(WARP)
    for j in range_constexpr(ceildiv(m_tiles, WARP)):
        t = lane + fx.Int32(j * WARP)
        t = arith.select(t < fx.Int32(m_tiles), t, fx.Int32(m_tiles - 1))
        spin_flags(
            flag_base,
            [t * fx.Int32(num_ranks) + src],
            epoch,
            c["rank"],
            src,
            "a2a_gemm own wgrad",
            report=False,
        )


@ASTRewriter.transform
def _wgrad_tile(thread_index, w, flag_base, recv_addr, XB, DW, lds, horizon_slot, epoch, trace_base, **c):
    """``DW[tile] = A[:, tile rows]^T @ XB[:, tile cols]`` over all of M (the variable-K wgrad tile),
    in row order, each chunk after the m-tiles it reads have landed (``_wgrad_k_hook``). With
    ``self_first`` the claims start at this rank's own columns, whose rows all land within the
    own-row copy: those tiles wait for all of them and run without the hook."""
    M, K, N, BMw, BN = c["M"], c["K"], c["N"], c["BMw"], c["BN"]
    wn_tiles = N // BN
    tile_k, tile_n = w // fx.Int32(wn_tiles), w % fx.Int32(wn_tiles)
    if const_expr(c["self_first"]):
        tile_k = (tile_k + fx.Int32(c["rank"] * c["K_r"] // BMw)) % fx.Int32(K // BMw)
    w = tile_k * fx.Int32(wn_tiles) + tile_n
    if const_expr(trace_base is not None):
        if thread_index == fx.Int32(0):
            st(trace_base, fx.Int32(c["trace_wgrad_at"]) + w * fx.Int32(2), read_clock())
    src = tile_k * fx.Int32(BMw) // fx.Int32(c["K_r"])
    if const_expr(c["self_first"]):
        if src == fx.Int32(c["rank"]):
            _wait_src_rows(flag_base, src, epoch, **c)
    k_hook, k_hook_from = _wgrad_k_hook(flag_base, src, epoch, horizon_slot, **c)
    grouped_gemm_bf16_variable_k_tile(
        None,
        XB,
        DW,
        fx.Int32(0),
        tile_k,
        tile_n,
        fx.Int32(0),
        fx.Int32(M),
        lds,
        fx.Int32(K),
        fx.Int32(N),
        G=1,
        OUT_M=K,
        OUT_N=N,
        BLOCK_M=BMw,
        BLOCK_N=BN,
        persistent="staggered",
        lds_chunk_stride=_WGRAD_LDS_CHUNK_STRIDE,
        a_base=recv_addr,
        k_hook=k_hook,
        k_hook_from=k_hook_from,
    )
    if const_expr(trace_base is not None):
        fx.rocdl.s_waitcnt(0)
        if thread_index == fx.Int32(0):
            st(trace_base, fx.Int32(c["trace_wgrad_at"]) + w * fx.Int32(2) + 1, read_clock())


@ASTRewriter.transform
def _wgrad_slice_tile(thread_index, w, p, flag_base, recv_addr, XB, DW, PART, CNT, lds, epoch, **c):
    """Weight-gradient tile ``w`` (own-source tiles first, as in ``_wgrad_tile``) with the peers' tiles
    cut into ``wgrad_split`` slices over M: slice ``p`` reduces the rows of its ``m_tiles / S`` m-tiles
    once its source has landed them, so the slices run while the exchange goes on instead of holding a
    CU at the pace of the rows. Slices ``0 .. S - 2`` leave fp32 partials in ``PART`` and count in
    ``CNT[w]``; the last waits for them, adds its own in slice order and stores ``DW`` (``CNT[w]`` back
    to zero). Own-source tiles run whole after the own-row copy."""
    M, K, N, BMw, BN, S = c["M"], c["K"], c["N"], c["BMw"], c["BN"], c["wgrad_split"]
    num_ranks, m_tiles = c["num_ranks"], ceildiv(c["M"], c["BM"])
    wn_tiles = N // BN
    tile_k = (w // fx.Int32(wn_tiles) + fx.Int32(c["rank"] * c["K_r"] // BMw)) % fx.Int32(K // BMw)
    tile_n = w % fx.Int32(wn_tiles)
    src = tile_k * fx.Int32(BMw) // fx.Int32(c["K_r"])
    num_peer = c["num_wtiles"] - c["wgrad_head"]
    partial_cls, last_cls = _wgrad_slice_store_c(PART, DW, N, S, p, w - fx.Int32(c["wgrad_head"]), num_peer)
    cnt_base = i64_base(CNT)

    def run(group, m_start, m_end, store_c):
        grouped_gemm_bf16_variable_k_tile(
            None,
            XB,
            DW,
            group,
            tile_k,
            tile_n,
            m_start,
            m_end,
            lds,
            fx.Int32(K),
            fx.Int32(N),
            G=1,
            OUT_M=K,
            OUT_N=N,
            BLOCK_M=BMw,
            BLOCK_N=BN,
            persistent="staggered",
            lds_chunk_stride=_WGRAD_LDS_CHUNK_STRIDE,
            a_base=recv_addr,
            store_c=store_c,
        )

    if src == fx.Int32(c["rank"]):
        _wait_src_rows(flag_base, src, epoch, **c)
        memory_fence(order="acquire", scope="sys")
        run(fx.Int32(0), fx.Int32(0), fx.Int32(M), None)
    else:
        # the slice's m-tiles of this source (step: one flag each); each lane spins on its own
        per = m_tiles // S
        lane = fx.thread_idx.x % fx.Int32(WARP)
        for j in range_constexpr(ceildiv(per, WARP)):
            t = lane + fx.Int32(j * WARP)
            t = p * fx.Int32(per) + arith.select(t < fx.Int32(per), t, fx.Int32(per - 1))
            spin_flags(
                flag_base,
                [t * fx.Int32(num_ranks) + src],
                epoch,
                c["rank"],
                src,
                "a2a_gemm wgrad",
                report=False,
            )
        memory_fence(order="acquire", scope="sys")
        m_start = p * fx.Int32(M // S)
        if p < fx.Int32(S - 1):
            run(fx.Int32(0), m_start, m_start + fx.Int32(M // S), partial_cls())
            # every wave's partial stores retired (system scope) before the count goes out
            fx.rocdl.s_waitcnt(0)
            fx.gpu.barrier()
            if thread_index == fx.Int32(0):
                atomic_add(cnt_base, w, fx.Int32(1), scope="agent")
            fx.gpu.barrier()
        else:
            if thread_index == fx.Int32(0):
                spin_start = read_clock()
                while ld(cnt_base, w, scope="agent") < fx.Int32(S - 1):
                    fx.rocdl.s_sleep(fx.Int32(1))
                    if spin_timed_out(spin_start, SPIN_TIMEOUT):
                        _asm("s_trap 2")
                st(cnt_base, w, fx.Int32(0))
            fx.rocdl.s_waitcnt(0)
            fx.gpu.barrier()
            # the partial loads bypass the caches; this only keeps them below the wait
            memory_fence(order="acquire", scope="workgroup")
            run(fx.Int32(0), m_start, fx.Int32(M), last_cls())


@ASTRewriter.transform
def _tile_loop(
    thread_index,
    state_base,
    claim_slot,
    flag_base,
    recv_addr,
    W,
    Y,
    RES,
    OG,
    XB,
    DW,
    PART,
    CNT,
    lds,
    epoch,
    trace_base,
    **c,
):
    """Claim tiles until none are left (``_run_tile``)."""
    total = fx.Int32(c["num_claims"])
    if const_expr(c["xcd_groups"] > 1):
        more = fx.Int32(1)
        while more == fx.Int32(1):
            q = _claim_xcd_tile(opaque_tid(thread_index), state_base, claim_slot, **c)
            if q < total:
                _run_tile(
                    thread_index,
                    q,
                    flag_base,
                    claim_slot,
                    recv_addr,
                    W,
                    Y,
                    RES,
                    OG,
                    XB,
                    DW,
                    PART,
                    CNT,
                    lds,
                    epoch,
                    trace_base,
                    **c,
                )
            more = arith.select(q < total, fx.Int32(1), fx.Int32(0))
    elif const_expr(c["self_first"]):
        more = fx.Int32(1)
        while more == fx.Int32(1):
            q = _claim(thread_index, state_base, claim_slot, STATE_TILE)
            if q < total:
                _run_tile(
                    thread_index,
                    q,
                    flag_base,
                    claim_slot,
                    recv_addr,
                    W,
                    Y,
                    RES,
                    OG,
                    XB,
                    DW,
                    PART,
                    CNT,
                    lds,
                    epoch,
                    trace_base,
                    **c,
                )
            more = arith.select(q < total, fx.Int32(1), fx.Int32(0))
    else:
        q = claim_unit(thread_index, state_base, claim_slot, STATE_TILE)
        while q < total:
            _run_tile(
                thread_index,
                q,
                flag_base,
                claim_slot,
                recv_addr,
                W,
                Y,
                RES,
                OG,
                XB,
                DW,
                PART,
                CNT,
                lds,
                epoch,
                trace_base,
                **c,
            )
            q = claim_unit(thread_index, state_base, claim_slot, STATE_TILE)


@ASTRewriter.transform
def _og_loop(thread_index, state_base, claim_slot, flag_base, recv_addr, OG, epoch, **c):
    """The gathered rows out of the recv bank, in ``_OG_ROWS``-row units claimed by the blocks that find
    no tile left (``og_tail``), each after its m-tile has landed.

    Inside the GEMM tile the copy shares the tile's code: its cost moves between 2 and 12 % of a launch
    with what the compiler makes of the two together. When the GEMM bounds the launch the blocks also
    idle half a tile each at the end, waiting for the last tiles; the copy needs none of the GEMM and
    fills that."""
    M, M_pad, K = c["M"], c["M_pad"], c["K"]
    vecs_per_row = K // VEC_BF16
    recv_res = create_buffer_resource_from_addr(recv_addr, num_records_bytes=M_pad * K * 2)
    og_res = create_buffer_resource(OG, num_records_bytes=M * K * 2)
    num_units = fx.Int32(ceildiv(M, _OG_ROWS))
    more = fx.Int32(1)
    while more == fx.Int32(1):
        u = _claim(thread_index, state_base, claim_slot, STATE_ASSIST)
        if u < num_units:
            _wait_all(thread_index, flag_base, u * fx.Int32(_OG_ROWS) // fx.Int32(c["BM"]), epoch, **c)
            row0 = u * fx.Int32(_OG_ROWS)

            def coords(v, row0=row0):
                word = row0 * fx.Int32(K // 2) + v * fx.Int32(VEC_I32)
                return word, word, row0 + v // fx.Int32(vecs_per_row) < fx.Int32(M)

            copy_rows(opaque_tid(thread_index), _OG_ROWS * vecs_per_row, coords, recv_res, og_res, SYS_NT, 0)
            fx.rocdl.s_waitcnt(0)
            fx.gpu.barrier()
        more = arith.select(u < num_units, fx.Int32(1), fx.Int32(0))


@ASTRewriter.transform
def _run_tile(
    thread_index,
    q,
    flag_base,
    claim_slot,
    recv_addr,
    W,
    Y,
    RES,
    OG,
    XB,
    DW,
    PART,
    CNT,
    lds,
    epoch,
    trace_base,
    **c,
):
    """Tile of claim ``q``: the ``num_wtiles`` weight-gradient tiles sit at claim positions
    ``[wgrad_at, wgrad_at + num_wtiles)``, the GEMM tiles around them; the first ``wgrad_head`` of them
    (the own-source ones, ``self_first``) go before everything.

    With ``wgrad_split = S > 1`` the claims past the head come in ``S`` phases: the GEMM tiles of the
    next ``m_tiles / S`` m-tiles, then slice ``p`` of every peer-source weight-gradient tile, whose rows
    those m-tiles hold (``_wgrad_slice_tile``)."""
    num_wtiles, w_at, H = c["num_wtiles"], c["wgrad_at"], c["wgrad_head"]
    if const_expr(c["wgrad_split"] > 1):
        g_phase = c["num_tiles"] // c["wgrad_split"]
        phase = g_phase + num_wtiles - H
        qh = arith.select(q < fx.Int32(H), fx.Int32(0), q - fx.Int32(H))
        p, r = qh // fx.Int32(phase), qh % fx.Int32(phase)
        if (q < fx.Int32(H)) | (r >= fx.Int32(g_phase)):
            w = arith.select(q < fx.Int32(H), q, r + fx.Int32(H - g_phase))
            _wgrad_slice_tile(thread_index, w, p, flag_base, recv_addr, XB, DW, PART, CNT, lds, epoch, **c)
        else:
            _gemm_tile(
                thread_index,
                p * fx.Int32(g_phase) + r,
                flag_base,
                claim_slot,
                recv_addr,
                W,
                Y,
                RES,
                OG,
                lds,
                epoch,
                trace_base,
                **c,
            )
    elif const_expr(num_wtiles > 0):
        qh = q - fx.Int32(H)
        if const_expr(H > 0):
            w = arith.select(q < fx.Int32(H), q, qh - fx.Int32(w_at - H))
            is_w = (q < fx.Int32(H)) | ((qh >= fx.Int32(w_at)) & (qh < fx.Int32(w_at + num_wtiles - H)))
        else:
            w = q - fx.Int32(w_at)
            is_w = (w >= fx.Int32(0)) & (w < fx.Int32(num_wtiles))
        if is_w:
            _wgrad_tile(
                thread_index, w, flag_base, recv_addr, XB, DW, lds, claim_slot, epoch, trace_base, **c
            )
        else:
            qd = arith.select(qh < fx.Int32(w_at), qh, qh - fx.Int32(num_wtiles - H))
            _gemm_tile(
                thread_index, qd, flag_base, claim_slot, recv_addr, W, Y, RES, OG, lds, epoch, trace_base, **c
            )
    else:
        _gemm_tile(
            thread_index, q, flag_base, claim_slot, recv_addr, W, Y, RES, OG, lds, epoch, trace_base, **c
        )


@ASTRewriter.transform
def _gemm_tile(thread_index, q, flag_base, claim_slot, recv_addr, W, Y, RES, OG, lds, epoch, trace_base, **c):
    """GEMM tile of claim ``q``. With whole K chunks per source it walks K by arrival
    (``_arrival_k_seg``); otherwise it waits for the whole m-tile, copies it out, then runs.

    The arrival walk first polls all of the m-tile's flags: once its rows have landed (most tiles
    when the GEMM outweighs the exchange) it runs the same K order without the per-segment waits.
    A wait inside the unrolled K loop costs even when the flag is set: it drains the prefetches and
    spills accumulators around the poll (DeepSeek-V3 o_proj n=4 128K: ~18 % of the kernel)."""
    M, M_pad, K, N, BM, BN = c["M"], c["M_pad"], c["K"], c["N"], c["BM"], c["BN"]
    n_tiles, progressive = c["n_tiles"], c["progressive"]
    gemm_tile = functools.partial(gemm_bf16_tile, c["layout"], pair_n=True)
    epilogue = {}
    if const_expr(c["has_residual"]):
        epilogue["store_c_cls"] = _residual_store_c(RES)
    og_vecs_per_row = K // VEC_BF16
    og_chunk = ceildiv(og_vecs_per_row, n_tiles)

    def copy_o(tile_m, tile_n):
        recv_res = create_buffer_resource_from_addr(recv_addr, num_records_bytes=M_pad * K * 2)
        og_res = create_buffer_resource(OG, num_records_bytes=M * K * 2)

        def og_coords(v):
            r = v // fx.Int32(og_chunk)
            t = tile_m * fx.Int32(BM) + r
            col = tile_n * fx.Int32(og_chunk) + v % fx.Int32(og_chunk)
            word = t * fx.Int32(K // 2) + col * fx.Int32(VEC_I32)
            valid = (r < fx.Int32(BM)) & (t < fx.Int32(M)) & (col < fx.Int32(og_vecs_per_row))
            return word, word, valid

        copy_rows(thread_index, BM * og_chunk, og_coords, recv_res, og_res, SYS_NT, 0)

    tile_m, tile_n = _claimed_tile(q, **c)
    tile_index = tile_m * fx.Int32(n_tiles) + tile_n
    if const_expr(trace_base is not None):
        if thread_index == fx.Int32(0):
            st(trace_base, tile_index * fx.Int32(3), read_clock())

    def run(k_seg):
        gemm_tile(
            make_bf16_fp16_tile_tensor(recv_addr, fx.Int64(0), M_pad * K),
            make_bf16_fp16_tile_tensor(i64_base(W), fx.Int64(0), K * N),
            make_bf16_fp16_tile_tensor(i64_base(Y), fx.Int64(0), M * N),
            fx.Int32(M),
            fx.Int32(N),
            lds,
            tile_m,
            tile_n,
            K=K,
            BLOCK_M=BM,
            BLOCK_N=BN,
            out_fp16=False,
            nt_vmcnt=c["nt_vmcnt"],
            n_tail=N % BN,
            persistent="staggered",
            k_seg=k_seg,
            **epilogue,
        )

    if const_expr(progressive):
        landed = _all_landed(thread_index, flag_base, claim_slot, tile_m, epoch, **c)
        if landed != fx.Int32(0):
            # see _arrival_k_seg.wait for the sys scope
            memory_fence(order="acquire", scope="sys")
            if const_expr(trace_base is not None):
                if thread_index == fx.Int32(0):
                    st(trace_base, tile_index * fx.Int32(3) + 1, read_clock())
            run(_arrival_k_seg(flag_base, tile_m, epoch, landed=True, **c))
        else:
            run(_arrival_k_seg(flag_base, tile_m, epoch, trace_base, tile_index * fx.Int32(3) + 1, **c))
    else:
        _wait_all(thread_index, flag_base, tile_m, epoch, **c)
        if const_expr(trace_base is not None):
            if thread_index == fx.Int32(0):
                st(trace_base, tile_index * fx.Int32(3) + 1, read_clock())
        if const_expr(c["save_o"] and not c["og_tail"]):
            copy_o(tile_m, tile_n)
        run(None)
    if const_expr(progressive and c["save_o"] and not c["og_tail"]):
        # every wave has waited for all of the m-tile's sources inside the K walk
        copy_o(tile_m, tile_n)
    if const_expr(trace_base is not None):
        fx.rocdl.s_waitcnt(0)
        if thread_index == fx.Int32(0):
            st(trace_base, tile_index * fx.Int32(3) + 2, read_clock())


@functools.lru_cache(maxsize=64)
def _make_kernel(
    M,
    K,
    N,
    BM,
    BN,
    rank,
    num_ranks,
    seq_local,
    is_bshd,
    has_residual,
    save_o,
    num_push,
    push_split,
    flag_region,
    bank_bytes,
    nt_vmcnt,
    layout,
    head_dim,
    G,
    nq,
    nk,
    nv,
    num_cus,
    BMw=0,
    wgrad_at=0,
    trace=False,
    own_copy=False,
    xcd_claim=False,
    og_tail=False,
    wgrad_split=1,
):
    assert K % num_ranks == 0 and N % VEC_BF16 == 0 and head_dim % VEC_BF16 == 0
    K_r = K // num_ranks
    assert K_r == (nq + nk + nv) * head_dim and nq % G == 0 and nk % G == 0 and nv % G == 0
    assert layout in ("nt", "nn") and not (has_residual and layout == "nn")
    m_tiles = ceildiv(M, BM)
    M_pad = m_tiles * BM
    n_tiles = ceildiv(N, BN)
    num_tiles = m_tiles * n_tiles
    assert BM % push_split == 0 and m_tiles * push_split * num_ranks <= FLAGS_PER_REGION, (
        "too many m-tiles for one flag region"
    )
    assert M_pad * K < 2**31 and M * N < 2**31 and K * N < 2**31, "i32 element offsets overflow"
    assert M_pad * K * 2 <= bank_bytes
    assert not has_residual or (N % BN == 0 and BN == 256), "the residual epilogue needs N % 256 == 0"
    num_wtiles = 0
    if BMw:
        # recv pad rows are never written: the M walk needs whole m-tiles, and a tile's A columns
        # must come from one source
        assert M == M_pad and K_r % BMw == 0 and N % BN == 0 and BN == 256 and _WGRAD_CHUNK_ROWS % BM == 0
        num_wtiles = K // BMw * (N // BN)
        assert 0 <= wgrad_at <= num_tiles
    grid = min(num_tiles + num_wtiles + num_push, num_cus)
    num_push = min(num_push, grid)
    # Staggered sources only pay off when every tile has a block from the start: a tile claimed late
    # would walk most of its K after the last arrival. Otherwise all sources push m-major in step.
    stagger = m_tiles // num_ranks if num_tiles + num_wtiles <= grid - num_push else 0
    # in step, one m-tile per pusher unit: sub-tiles only pace the staggered arrivals
    push_split = push_split if stagger else 1
    assert not stagger or K_r % 64 == 0, "a staggered K walk needs whole K chunks per source"
    assert m_tiles * push_split * num_ranks <= _SELF_COUNTERS_AT
    progressive = K_r % 64 == 0
    # In step with the GEMM tiles before the wgrad ones, the CUs mostly wait for rows during the
    # exchange, and the own source's wgrad tiles need none but this rank's: copied first by all the
    # blocks, those rows let them fill the wait.
    self_first = bool(BMw) and wgrad_at > 0 and not stagger
    # peer-source wgrad tiles in slices over M (_wgrad_slice_tile): in step only, whole m-tiles and K
    # chunks per slice
    if not (
        self_first
        and num_ranks > 1
        and M == M_pad
        and m_tiles % wgrad_split == 0
        and (M // wgrad_split) % _WGRAD_CHUNK_ROWS == 0
    ):
        wgrad_split = 1
    wgrad_head = num_wtiles // num_ranks if self_first else 0
    num_claims = num_tiles + wgrad_head + wgrad_split * (num_wtiles - wgrad_head)
    if self_first:
        assert BM % _SELF_ROWS == 0 and m_tiles <= FLAGS_PER_REGION - _SELF_COUNTERS_AT
    elif own_copy and not BMw and not stagger:
        # Without wgrad tiles the tile blocks can take the own rows off the pushers all the same (the
        # caller's choice, see a2a_gemm); the own-row copy needs whole m-tiles.
        self_first = M == M_pad and BM % _SELF_ROWS == 0 and m_tiles <= FLAGS_PER_REGION - _SELF_COUNTERS_AT
    # the gathered copy after the tiles shares the own-row copy's claim counter
    og_tail = og_tail and save_o and not self_first
    # i32 slots: the block-wide broadcast of a claimed unit, then each wave's wgrad horizon
    SharedStorage = _make_shared_storage(
        max(BM, BMw),
        BN,
        chunk_stride=_WGRAD_LDS_CHUNK_STRIDE if BMw else 1024,
        num_lds_row_idx_entries=1 + BLOCK_THREADS // WARP,
    )
    consts = dict(
        M=M,
        M_pad=M_pad,
        K=K,
        K_r=K_r,
        BM=BM,
        push_split=push_split,
        rank=rank,
        num_ranks=num_ranks,
        seq_local=seq_local,
        is_bshd=is_bshd,
        flag_region=flag_region,
        G=G,
        head_dim=head_dim,
        nq=nq,
        nk=nk,
        nv=nv,
        trace_units_at=3 * num_tiles,
        trace_wgrad_at=3 * num_tiles + 2 * num_ranks * m_tiles * push_split,
        BMw=BMw,
        num_wtiles=num_wtiles,
        wgrad_at=wgrad_at,
        self_first=self_first,
        # per-XCD tile claims: in step, with whole rows of tiles before and between the wgrad ones. As
        # many groups of XCDs as divide both the XCDs and the tile columns, with two columns or more
        # each: a group with one reaches twice as many m-tiles ahead of the pushers in its first wave
        # as the shared m-major order (1: that order)
        xcd_groups=(
            max(g for g in (1, 2, 4, 8) if NUM_XCDS % g == 0 and n_tiles % g == 0 and n_tiles >= 2 * g)
            if xcd_claim
            and not stagger
            and wgrad_at % n_tiles == 0
            and (num_wtiles // num_ranks) % n_tiles == 0
            else 1
        ),
        wgrad_head=wgrad_head,
        wgrad_split=wgrad_split,
        num_claims=num_claims,
        stagger=stagger,
        progressive=progressive,
        N=N,
        BN=BN,
        n_tiles=n_tiles,
        num_tiles=num_tiles,
        layout=layout,
        nt_vmcnt=nt_vmcnt,
        has_residual=has_residual,
        save_o=save_o,
        og_tail=og_tail,
    )

    @flyc.kernel(name="a2a_gemm_kernel", known_block_size=[BLOCK_THREADS, 1, 1])
    def kernel(
        OQ: fx.Tensor,
        OK: fx.Tensor,
        OV: fx.Tensor,
        W: fx.Tensor,
        RES: fx.Tensor,
        Y: fx.Tensor,
        OG: fx.Tensor,
        XB: fx.Tensor,
        DW: fx.Tensor,
        PART: fx.Tensor,
        CNT: fx.Tensor,
        PEER_PTRS: fx.Tensor,
        STATE: fx.Tensor,
        TRACE: fx.Tensor,
    ):
        thread_index = fx.thread_idx.x
        block_index, _b, _c = fx.block_idx
        lds = fx.SharedAllocator().allocate(SharedStorage).peek()
        claim_slot = fx.Int32(fx.ptrtoint(lds.lds_row_idx.ptr))
        state_base = i64_base(STATE)
        peers_base = i64_base(PEER_PTRS)
        epoch = ld(state_base, fx.Int32(0), dtype=fx.T.i64)
        bank_offset = fx.Int64(FLAG_BYTES) + (epoch & fx.Int64(1)) * fx.Int64(bank_bytes)
        my_base = ld(peers_base, fx.Int32(rank), dtype=fx.T.i64)
        # debug timeline (s_memrealtime): [start, ready, end] per GEMM tile, then [start, end] per push unit
        trace_base = i64_base(TRACE) if trace else None

        if block_index < fx.Int32(num_push):
            _push_loop(
                thread_index,
                state_base,
                claim_slot,
                peers_base,
                bank_offset,
                _o_resources((OQ, OK, OV), num_ranks * M, **consts),
                epoch,
                trace_base,
                **consts,
            )
        flag_base = my_base + fx.Int64(flag_region * FLAG_REGION_BYTES)
        if const_expr(self_first):
            o_res = _o_resources((OQ, OK, OV), num_ranks * M, **consts)
            _self_copy(
                thread_index, state_base, claim_slot, flag_base, my_base, bank_offset, o_res, epoch, **consts
            )
        _tile_loop(
            thread_index,
            state_base,
            claim_slot,
            flag_base,
            my_base + bank_offset,
            W,
            Y,
            RES,
            OG,
            XB,
            DW,
            PART,
            CNT,
            lds,
            epoch,
            trace_base,
            **consts,
        )
        if const_expr(og_tail):
            _og_loop(
                thread_index, state_base, claim_slot, flag_base, my_base + bank_offset, OG, epoch, **consts
            )
        exit_and_bump_epoch(
            thread_index,
            state_base,
            epoch,
            grid,
            order="relaxed",
            extra_counters=((STATE_ASSIST,) if self_first or og_tail else ())
            + (
                tuple(range(STATE_XCD_TILE, STATE_XCD_TILE + consts["xcd_groups"]))
                if consts["xcd_groups"] > 1
                else ()
            ),
        )

    return kernel, grid


@flyc.jit
def _launch(
    OQ,
    OK,
    OV,
    W,
    RES,
    Y,
    OG,
    XB,
    DW,
    PART,
    CNT,
    PEER_PTRS,
    STATE,
    TRACE,
    M: fx.Constexpr[int],
    K: fx.Constexpr[int],
    N: fx.Constexpr[int],
    BM: fx.Constexpr[int],
    BN: fx.Constexpr[int],
    rank: fx.Constexpr[int],
    num_ranks: fx.Constexpr[int],
    seq_local: fx.Constexpr[int],
    is_bshd: fx.Constexpr[bool],
    has_residual: fx.Constexpr[bool],
    save_o: fx.Constexpr[bool],
    num_push: fx.Constexpr[int],
    push_split: fx.Constexpr[int],
    flag_region: fx.Constexpr[int],
    bank_bytes: fx.Constexpr[int],
    nt_vmcnt: fx.Constexpr[int],
    layout: fx.Constexpr[str],
    head_dim: fx.Constexpr[int],
    G: fx.Constexpr[int],
    nq: fx.Constexpr[int],
    nk: fx.Constexpr[int],
    nv: fx.Constexpr[int],
    num_cus: fx.Constexpr[int],
    BMw: fx.Constexpr[int],
    wgrad_at: fx.Constexpr[int],
    trace: fx.Constexpr[bool],
    own_copy: fx.Constexpr[bool],
    xcd_claim: fx.Constexpr[bool],
    og_tail: fx.Constexpr[bool],
    wgrad_split: fx.Constexpr[int],
    stream: fx.Stream,
):
    kernel, grid = _make_kernel(
        M,
        K,
        N,
        BM,
        BN,
        rank,
        num_ranks,
        seq_local,
        is_bshd,
        has_residual,
        save_o,
        num_push,
        push_split,
        flag_region,
        bank_bytes,
        nt_vmcnt,
        layout,
        head_dim,
        G,
        nq,
        nk,
        nv,
        num_cus,
        BMw,
        wgrad_at,
        trace,
        own_copy,
        xcd_claim,
        og_tail,
        wgrad_split,
    )
    kernel(
        OQ,
        OK,
        OV,
        W,
        RES,
        Y,
        OG,
        XB,
        DW,
        PART,
        CNT,
        PEER_PTRS,
        STATE,
        TRACE,
        value_attrs=make_value_attrs(2, 0, "512,512"),
    ).launch(grid=(grid, 1, 1), block=(BLOCK_THREADS, 1, 1), stream=stream)


_WGRAD_SCRATCH: dict = {}


def _wgrad_scratch(device, part_elems, tiles):
    """Scratch of the sliced weight-gradient tiles (``_wgrad_slice_tile``), per device: the fp32
    partials and the tiles' slice counters, zero between launches (the last slice resets its tile's)."""
    part, cnt = _WGRAD_SCRATCH.get(device, (None, None))
    if part is None or part.numel() < part_elems:
        part = torch.empty(part_elems, dtype=torch.float32, device=device)
    if cnt is None or cnt.numel() < tiles:
        cnt = torch.zeros(max(tiles, 1024), dtype=torch.int32, device=device)
    _WGRAD_SCRATCH[device] = (part, cnt)
    return part, cnt


def a2a_gemm_bank_bytes(M, K, BM=256):
    return ceildiv(M, BM) * BM * K * 2


def a2a_gemm(
    o,
    w,
    residual,
    y,
    o_gathered,
    workspace,
    *,
    seq_local,
    qkv_format,
    flag_region,
    layout="nt",
    head_dim=None,
    groups=1,
    BM=None,
    BN=256,
    num_push=None,
    push_split=8,
    wgrad=None,
    BMw=256,
    wgrad_at=None,
    trace=None,
    own_copy=None,
    xcd_claim=None,
    og_tail=None,
    wgrad_split=None,
):
    """``o`` this rank's heads over the full sequence (``qkv_format`` row order): one ``[n * M, K_r]``
    tensor, or ``(dq, dk, dv)`` ``[n * M, h_x, d]`` whose heads interleave in ``groups`` groups per
    rank (the weight's row order). ``y = A @ w^T`` (``layout="nt"``, ``w`` ``[N, K]``) or ``A @ w``
    (``"nn"``, ``w`` ``[K, N]``), ``+ residual`` (nt only), where ``A`` is the gathered ``[M, K]``,
    ``K = n * K_r``; ``A`` is also copied to ``o_gathered`` unless it is ``None``.

    ``workspace`` is the group's ``CollectiveGemmWorkspace`` with banks of at least
    ``a2a_gemm_bank_bytes(M, K, BM)``; ``flag_region`` is this call site's flag region (see
    ``workspace.py``).

    ``wgrad=(x, dw)`` (``nn`` only) also computes ``dw = A^T @ x`` (``x`` ``[M, N]``, ``dw``
    ``[K, N]``) in the same kernel, from ``BMw x 256`` tiles placed at claim position ``wgrad_at``
    (default: by shape, see below).

    ``own_copy`` (default: by shape, see below; launches without ``wgrad``): this rank's own rows are
    copied by the tile blocks before their first tile, not by the pushers. ``xcd_claim`` (default: on):
    groups of XCDs claim the tiles of their own columns (``_claim_xcd_tile``).
    ``og_tail`` (default: by shape, see below): ``o_gathered`` is copied by the blocks after their last
    tile (``_og_loop``), not inside the GEMM tiles. ``wgrad_split`` (default: by shape, see below): the
    weight-gradient tiles of the peers' columns reduce M in that many slices (``_wgrad_slice_tile``),
    with fp32 partials in a per-device scratch of 256 KB per tile and slice but the last."""
    num_ranks = workspace.num_ranks
    if isinstance(o, torch.Tensor):
        head_dim = head_dim or o.shape[-1]
        parts = (o.view(o.shape[0], -1, head_dim), None, None)
    else:
        parts = tuple(o)
        head_dim = parts[0].shape[-1]
    heads = tuple(0 if p is None else p.shape[1] for p in parts)
    rows = parts[0].shape[0]
    K, N = (w.shape[1], w.shape[0]) if layout == "nt" else w.shape
    M = rows // num_ranks
    assert K == num_ranks * sum(heads) * head_dim and tuple(y.shape) == (M, N)
    assert all(p is None or (p.is_contiguous() and p.shape[0] == rows) for p in parts)
    assert w.is_contiguous() and y.is_contiguous()
    assert residual is None or (residual.is_contiguous() and residual.shape == y.shape)
    assert o_gathered is None or (o_gathered.is_contiguous() and tuple(o_gathered.shape) == (M, K))
    oq, ok, ov = (parts[0] if p is None else p for p in parts)
    num_cus = torch.cuda.get_device_properties(y.device).multi_processor_count
    num_wtiles = 0
    if wgrad is not None:
        xb, dw = wgrad
        assert layout == "nn" and o_gathered is None
        assert (
            xb.is_contiguous()
            and tuple(xb.shape) == (M, N)
            and dw.is_contiguous()
            and tuple(dw.shape) == (K, N)
        )
        num_wtiles = K // BMw * (N // BN)
    # Weight-gradient tiles reduce over all of M, so taken first they hold their CUs at the pace the
    # rows land. That pays while the exchange dominates (Qwen3-30B n = 4: 15-23 % slower otherwise);
    # once the GEMM outweighs it the GEMM tiles go first, in 128-row tiles, and the wgrad tiles run
    # on landed rows. The GEMM / exchange ratio grows with N * n / (n - 1) up to n = 4 (see
    # gemm_bound below) and with N * n past it, as each rank's exchange spreads over n - 1 links
    # (MiniMax-M2.5 n = 8: 590 -> 497 us; 256-row tiles 536 us; n = 4: 1018 -> 988 us with 128 rows).
    # Over two waves of wgrad tiles (GLM-4.7: 1120) they always go last, after 256-row GEMM tiles,
    # and get 32 pushers (GLM-4.7 16 pushers: +16 %).
    many_wtiles = num_wtiles > 2 * num_cus
    wgrad_last = wgrad is not None and (many_wtiles or N * num_ranks >= 4096 * min(num_ranks - 1, 3))
    # GEMM / exchange time grows with N * n / (n - 1): ~1.1 for Llama-70B (hidden 8192, n = 4), 0.55
    # for Llama3.1-8B, 0.3 for Qwen3-30B. Past ~1 the CUs, not the links, bound the launch: 128-row
    # tiles cost 35 % more GEMM time than 256-row ones and pushers beyond what keeps ahead of the K walk
    # take CUs from it (Llama-70B o_proj 4K: 844 -> 748 us, 8K: 1506 -> 1252 us). Not with in-kernel
    # wgrad: its tiles read the recv bank too, and fewer pushers starve them (Llama-70B bwd QKV 8K
    # +12 %). From 8192 rows, 8 pushers suffice for a single peer but fall behind three or more once
    # landed tiles skip the per-segment waits (DeepSeek-V3 32K n = 4: 2130 -> 2003 us with 16; n = 2:
    # 4801 -> 5030 us).
    gemm_bound = wgrad is None and N * num_ranks >= 8192 * (num_ranks - 1)
    # From 2.5 waves of 256-row tiles on the CUs 32 pushers leave, their last-wave tail costs less than
    # the ~25 % slower 128-row tiles; they need 32 pushers to stay ahead of the K walk (GLM-4.7 o_proj
    # n = 4 32K: 1536 -> 1350 us, 128K: 5870 -> 4455 us; with 16 pushers 1716 us).
    many_tiles = wgrad is None and 2 * ceildiv(M, 256) * ceildiv(N, BN) >= 5 * (num_cus - 32)
    if num_push is None:
        if wgrad is None and num_ranks > 4:
            # seven peers: the exchange ends a third into the launch with 32 pushers, and more move its
            # first rows earlier for the first wave of tiles (32K n = 8: GLM-4.7 723 -> 706 us; the
            # GEMM-bound Llama3.1-70B shape 703 -> 671 us with 48, 16 pushers fall behind seven links)
            num_push = 48
        elif gemm_bound:
            # a single peer from 8192 rows: 8 pushers keep ahead of the K walk only while the GEMM is
            # well past the exchange (hidden 7168 / 8192, see gemm_bound); nearer the threshold they
            # bound the launch (GLM-4.7, hidden 5120, 32K n = 2: 4533 -> 3712 us with 16; no change
            # at hidden 4096)
            num_push = 8 if M >= 8192 and num_ranks == 2 and N >= 6144 else 16
        elif wgrad is None and not many_tiles and num_ranks <= 4 and N * num_ranks >= 4096 * (num_ranks - 1):
            # 128-row tiles: up to three peers' links fill with 16 pushers, and the GEMM is large enough
            # to use the CUs (n = 4 32K: Qwen3-235B 903 -> 802 us, MiniMax-M2.5 591 -> 573 us; n = 2:
            # MiniMax-M2.5 1900 -> 1815 us). Seven peers need 32 (GLM-4.7 n = 8: 16 pushers +4 %), and an
            # exchange-dominated launch keeps them (Qwen3-30B n = 4: +3 %).
            num_push = 16
        elif wgrad is not None and num_ranks == 2:
            # a single peer with wgrad: its one link fills with 16 pushers whatever the number of
            # wgrad tiles, and with 8 once the GEMM is well past the exchange, as without wgrad (32K
            # n = 2 bwd QKV +dW: Llama3.1-70B 5580 -> 4523 us, 16 pushers 4753; GLM-4.7 5927 -> 5338 us)
            num_push = 8 if M >= 8192 and N >= 6144 else 16
        else:
            # with wgrad, 16 pushers fill up to three peers' links while the wgrad tiles make at most three
            # waves (Qwen3-235B n = 4, 576 tiles: 1260 -> 1194 us); GLM-4.7's 1120 need 32 (n = 8 16
            # pushers: +6 %), and so do seven peers (MiniMax-M2.5 n = 8: 478 -> 465 us)
            num_push = 32 if wgrad is None or num_wtiles > 3 * num_cus or num_ranks > 4 else 16
    if own_copy is None:
        # While the exchange bounds the launch its pushers are short of CU time, not of links: a fourth of
        # what they copy at n = 4 is the own rows, which need no link. Copied by the tile blocks before
        # their first tile instead (_self_copy), the peers' rows land sooner (32K n = 4 o_proj:
        # MiniMax-M2.5 575 -> 556 us, Llama3.1-8B 421 -> 415 us). Not once the GEMM bounds it: there
        # the CUs are the scarce side and the own rows are best pushed just before their tiles read
        # them (DeepSeek-V3 +1.5 %, GLM-4.7 +0.9 %).
        own_copy = wgrad is None and not gemm_bound and not many_tiles
    if xcd_claim is None:
        xcd_claim = True
    if BM is None:
        # 256-row tiles while every tile has a CU (the staggered K walk), the GEMM dominates, the tiles
        # make enough waves or over two waves of wgrad tiles follow them; otherwise 128 rows halve the
        # tail of the m-tile that lands last. Before the wgrad tiles that tail is covered by them once
        # the 256-row tiles fill a wave of CUs (Llama3.1-8B bwd 32K: n = 4 811 -> 772 us, n = 8
        # 428 -> 406 us, n = 2 2108 -> 1978 us; half a wave, 8K n = 4: 244 -> 252 us). From hidden 4096:
        # narrower, the 256-row tiles lose to the 128-row ones again (MiniMax-M2.5 bwd 32K, hidden
        # 3072: n = 4 903 -> 868 us, n = 2 2674 -> 2612 us; Qwen3-30B n = 2, hidden 2048: 1535 -> 1512 us).
        gemm_256 = ceildiv(M, 256) * ceildiv(N, BN)
        fits = gemm_256 + num_wtiles + num_push <= num_cus
        wave_256 = wgrad_last and gemm_256 >= num_cus and N >= 4096
        BM = 256 if fits or many_wtiles or gemm_bound or many_tiles or wave_256 else 128
    if wgrad_at is None:
        # wgrad tiles reduce over the M rows, GEMM tiles over K: past M > K the wgrad tiles are the long
        # ones and their last partial wave idles most CUs. One wave of GEMM tiles (of the m-tiles that
        # land last) after them drains the launch on short tiles (GLM-4.7 n = 4 128K: 8410 -> 8050 us)
        num_tiles = ceildiv(M, BM) * ceildiv(N, BN)
        wgrad_at = num_tiles - (min(num_cus, num_tiles // 2) if M > K else 0) if wgrad_last else 0
    if og_tail is None:
        # The gathered copy after the tiles (_og_loop) while the GEMM bounds the launch and a tile's A
        # rows are past 4 MB (32K o_proj: DeepSeek-V3 n = 4 1935 -> 1863 us, n = 8 1087 -> 1018 us;
        # GLM-4.7 n = 4 1312 -> 1243 us). Up to 4 MB the copy inside the tile is the cheaper one
        # (Llama3.1-70B: +1.4..+1.9 % after the tiles), and under the exchange the tiles wait for rows
        # anyway (no difference either way).
        og_tail = (gemm_bound or many_tiles) and BM * K * 2 > _OG_TILE_BYTES
    og_tail = bool(og_tail) and o_gathered is not None and wgrad is None and not own_copy
    if wgrad_split is None:
        # Peer-source wgrad tiles in two slices over M (_wgrad_slice_tile) where the tiles would wait
        # for rows: the wgrad tiles after the GEMM ones, three peers at most, and the GEMM + wgrad
        # work not far past the exchange (32K n = 4 bwd QKV +dW: Qwen3-235B 1216 -> 1132 us,
        # MiniMax-M2.5 950 -> 904 us, Llama3.1-8B 779 -> 747 us; hidden 5120 / 8192: +1.6 % / +0.3 %).
        # A slice costs ~10 us over its rows (the fp32 partial out and back in), which 4096 rows
        # carry (64K: Llama3.1-8B 1662 -> 1466 us) and 2048 do not (16K: +2..+5 %, 8K: +10..+20 %;
        # n = 8 32K: +2..+4 %; four slices at 32K: +3 % over two). A single peer's launches go
        # either way (32K n = 2: GLM-4.7 -9.5 %, Llama3.1-8B +6 %) and keep whole tiles.
        wgrad_split = (
            2
            if wgrad_last and 2 < num_ranks <= 4 and M >= 8192 and N * num_ranks < 6144 * (num_ranks - 1)
            else 1
        )
    part = cnt = y
    if wgrad is not None and wgrad_split > 1:
        part, cnt = _wgrad_scratch(y.device, (wgrad_split - 1) * num_wtiles * 256 * 256, num_wtiles)
    run_launcher(
        _launch,
        oq,
        ok,
        ov,
        w,
        y if residual is None else residual,
        y,
        y if o_gathered is None else o_gathered,
        y if wgrad is None else wgrad[0],
        y if wgrad is None else wgrad[1],
        part,
        cnt,
        workspace.peer_ptrs,
        workspace.state,
        workspace.state if trace is None else trace,
        M,
        K,
        N,
        BM,
        BN,
        workspace.rank,
        num_ranks,
        seq_local,
        qkv_format == "bshd",
        residual is not None,
        o_gathered is not None,
        num_push,
        push_split,
        flag_region,
        workspace.bank_bytes,
        # Loads the GEMM tile's K loop leaves in flight at the end of an iteration (nt_vmcnt of
        # dense_mma_pipeline_bf16): half of the BM / 64 + BN / 64 it issues. 3 of a 128-row tile's 6,
        # as in the dense GEMM; 4 of a 256-row tile's 8 (32K n = 4 o_proj, 3 -> 4: Llama3.1-70B 1131
        # -> 1104 us, DeepSeek-V3 1917 -> 1895 us; 2: +3 %; 4 on 128-row tiles: +1 %).
        (BM + BN) // 128,
        layout,
        head_dim,
        groups,
        *heads,
        num_cus,
        BMw if wgrad is not None else 0,
        wgrad_at if wgrad is not None else 0,
        trace is not None,
        own_copy,
        xcd_claim,
        og_tail,
        wgrad_split if wgrad is not None else 1,
        torch.cuda.current_stream(),
    )
