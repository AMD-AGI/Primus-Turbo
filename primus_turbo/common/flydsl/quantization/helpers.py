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

"""Pieces the quantizers of this component share: the row tables of the experts, the order in which workgroups take
the row tiles, buffer resources over a band of rows, and the bytes of the packed MXFP4 scales."""

import flydsl.expr as fx
from flydsl.expr import arith, range_constexpr
from flydsl.expr.typing import T

from primus_turbo.common.flydsl.buffer_ops import buffer_ops as _buffer_ops
from primus_turbo.common.flydsl.prims.prims import (
    _as_index,
    _lane_load_i32,
    _readfirstlane_i32,
    _readlane_i32,
    _wave_count_le_i32,
    _wave_prefix_add_i32,
    ceildiv,
    floordiv_pow2,
    udiv,
    umod,
)


# Lane-resident int32 table (entry i in lane i%64 of chunk i//64): avoids SGPR overflow past
# ~64 entries and an LDS publish barrier; lookup = one v_readlane, prefix sum = one wave scan.
def _lane_tbl_load(rsrc, lane, n_entries, stride=1, first=0):
    """Gather entries [0, n_entries) of an i32 buffer view into lane-resident chunks. Entry i
    is read from i32 element ``(i + first) * stride``; lanes past the buffer bound read 0."""
    n_chunk = ceildiv(n_entries, 64)
    return [_lane_load_i32(rsrc, (lane + 64 * c + first) * stride) for c in range_constexpr(n_chunk)]


def _lane_tbl_scan(tbl):
    """Inclusive add-scan across a lane-resident table (chunk totals carried forward)."""
    out = []
    base = fx.Int32(0)
    for v in tbl:
        s = _wave_prefix_add_i32(v) + base
        out.append(s)
        base = _readlane_i32(s, 63)
    return out


def _lane_tbl_get(tbl, idx):
    """Entry ``idx`` (wave-uniform, or a Python int) of a lane-resident table."""
    if isinstance(idx, int):
        return _readlane_i32(tbl[idx // 64], idx % 64)
    v = _readlane_i32(tbl[0], idx)
    for c in range(1, len(tbl)):
        hit = idx >= fx.Int32(64 * c)
        v = arith.select(hit, _readlane_i32(tbl[c], idx - fx.Int32(64 * c)), v)
    return v


def _lane_tbl_count_le(tbl, bound):
    """Number of table entries <= ``bound``."""
    n = _wave_count_le_i32(tbl[0], bound)
    for c in range(1, len(tbl)):
        n = n + _wave_count_le_i32(tbl[c], bound)
    return n


def xcd_remap_pid(pid, total_pids, num_xcd):
    """Remap the tile id so same-XCD workgroups gather into one contiguous
    block, keeping each XCD's L2 reuse within that XCD. Bijection over
    [0, total_pids); identity when num_xcd <= 1."""
    if num_xcd <= 1:
        return pid
    per_xcd = total_pids // num_xcd  # floor
    rem = total_pids - per_xcd * num_xcd
    xcd = pid % num_xcd
    local = pid // num_xcd
    offset = xcd * per_xcd + arith.select(xcd < rem, xcd, rem)
    return offset + local


def group_m_tile_decode(tile, n_blocks_m, n_blocks_n, group_m):
    """Decode a tile id to (block_m, block_n), walking ``group_m`` row blocks before advancing
    the column block so co-resident workgroups share B column blocks. Shrunk to a divisor of
    n_blocks_m so the last super-tile is not ragged; group_m <= 1 is the plain row-major decode."""
    while group_m > 1 and n_blocks_m % group_m:
        group_m //= 2  # shrink to a divisor so the last super-tile is not ragged
    if group_m <= 1:
        return tile // n_blocks_n, tile % n_blocks_n
    in_group = tile % (group_m * n_blocks_n)
    block_m = group_m * (tile // (group_m * n_blocks_n)) + in_group % group_m
    return block_m, in_group // group_m


def xcd_remap_pid_blocked(pid, total_pids, num_xcd, blk):
    """Hand each XCD whole ``blk``-tile runs round-robin instead of one contiguous
    1/num_xcd slice of the id space (``xcd_remap_pid``).

    Same per-XCD L2 reuse as long as ``blk`` covers the reuse window, but any work
    imbalance that is CONCENTRATED in one part of the id space -- a grid whose trailing
    tiles are cheap padding, say -- is spread over all the dies instead of landing on the
    last one, which otherwise runs dry while the others still carry the whole kernel.
    Bijection over [0, total_pids); the tail that does not fill a whole num_xcd*blk round
    keeps the identity map. Identity when num_xcd <= 1."""
    if num_xcd <= 1 or blk <= 1:
        return xcd_remap_pid(pid, total_pids, num_xcd)
    step = num_xcd * blk
    full = (total_pids // step) * step
    if full == 0:
        return xcd_remap_pid(pid, total_pids, num_xcd)
    xcd = pid % num_xcd
    local = pid // num_xcd
    mapped = ((local // blk) * num_xcd + xcd) * blk + local % blk
    return mapped if full == total_pids else arith.select(pid < fx.Int32(full), mapped, pid)


def make_row_band_resource(c_base, base_row, c_rows, c_cols, elem_bytes, span_rows=None):
    """Buffer resource re-based at this workgroup's row band [base_row, c_rows) in 64-bit index
    arith, so a 32-bit offset only spans the band (handles M*N > 2^31). base/num_records are
    pinned to SGPRs via ``_readfirstlane_i32`` to stop the SRD waterfalling every buffer_store.

    ``span_rows`` clips num_records to the rows the caller actually writes. The bound is the
    same either way, but it puts a known ceiling on the in-range offsets, which is what lets
    a caller drop a lane by sending its offset past that ceiling instead of masking."""
    elem = arith.index(elem_bytes)
    cols_i = _as_index(c_cols)
    row_i = _as_index(base_row)
    rows_i = _as_index(c_rows)
    row_c = arith.minui(row_i, rows_i)
    band_base = c_base + row_c * cols_i * elem
    # cap at 0x7FFFFFFF so a masked-out buffer_store (voffset=0x7FFFFFFF) is always OOB
    _live = rows_i - row_c
    if span_rows is not None:
        _live = arith.minui(_live, arith.index(span_rows))
    nrec = arith.minui(_live * cols_i * elem, arith.index(0x7FFFFFFF))
    band_base_i64 = _readfirstlane_i32(arith.index_cast(T.i64, band_base))
    nrec_pinned = arith.index_cast(T.index, _readfirstlane_i32(arith.index_cast(T.i64, nrec)))
    return _buffer_ops.create_buffer_resource_from_addr(band_base_i64, num_records_bytes=nrec_pinned)


def make_row_band_resource_div(c_base, base_row, c_rows, c_cols, elem_bytes):
    """Divergent-``base_row`` variant of ``make_row_band_resource`` (each lane owns a distinct
    row): same 64-bit re-base but the SRD base is a VGPR so the buffer op WATERFALLS. Use only
    when ``base_row`` is genuinely per-lane; base_row past c_rows -> 0 records (drop)."""
    elem = arith.index(elem_bytes)
    cols_i = _as_index(c_cols)
    row_i = _as_index(base_row)
    rows_i = _as_index(c_rows)
    row_c = arith.minui(row_i, rows_i)
    band_base = c_base + row_c * cols_i * elem
    nrec = arith.minui((rows_i - row_c) * cols_i * elem, arith.index(0x7FFFFFFF))
    band_base_i64 = arith.index_cast(T.i64, band_base)
    return _buffer_ops.create_buffer_resource_from_addr(band_base_i64, num_records_bytes=nrec)


def xcd_band_remap_pid(pid, total_pids, num_xcd, band):
    """Band-cyclic variant of ``xcd_remap_pid``: an XCD owns every ``num_xcd``-th run of
    ``band`` tiles, keeping intra-run L2 reuse while every XCD samples the full tile range.
    That balances a non-uniform per-tile cost the contiguous remap would strand on one XCD."""
    if num_xcd <= 1 or band <= 0:
        return pid
    assert num_xcd & (num_xcd - 1) == 0
    span = num_xcd * band
    local = floordiv_pow2(pid, num_xcd)
    xcd = pid - local * num_xcd
    rnd = local // band
    mapped = (rnd * num_xcd + xcd) * band + (local - rnd * band)
    return arith.select(pid < (total_pids // span) * span, mapped, pid)


_MXFP4_PRESHUF_BLK = 256
_MXFP4_PRESHUF_NG = 4  # g bytes packed by one thread
_MXFP4_PRESHUF_ND = 4  # (r_region, K sub-block) cells packed by one thread
# Adjacent packed cells (same rows, next 256-K block) repacked together: batching KU
# of them turns KU narrow reads into one wide one, cutting read sectors by KU for the
# same bytes. The store side is untouched and the grid still covers every CU.
_MXFP4_PRESHUF_KU = 2


def _mxfp4_preshuf_geom(k128):
    """``(cells per thread, block size)`` for the scale preshuffle. The batched cells are
    adjacent 256-K blocks of one row set, so K/256 has to divide by KU; a K the host does
    not know keeps the single-cell form.

    KU only moves work between threads: the packed byte map is invariant under it, because
    ``kh * KU + u`` collapses to ``kdw // n_sub`` for either value."""
    ku = _MXFP4_PRESHUF_KU
    if k128 is None or ku < 2 or (k128 // 2) % ku:
        return 1, _MXFP4_PRESHUF_BLK
    return ku, max(_MXFP4_PRESHUF_BLK // ku, 64)


def mxfp4_packed_scale_byte(row, kblk, *, k128, b_ilv, is_b, kk=None, b_nt=4, a_nt=4):
    """Byte offset of a canonical E8M0 scale (``row``, ``kblk`` = k // 32) in the packed layout.

    The scatter counterpart of the gather in ``_build_mxfp4_preshuffle_kernel_ab``, which is a
    pure byte permutation, so a producer holding one scale byte can store it straight into its
    packed slot and skip the repack. Accepts Python ints or traced values; the divisors are all
    compile-time.

    ``b_nt`` is how many 16-column n-fragments B's tile packs into one dword (BLOCK_N // 64),
    ``a_nt`` the same for A's 16-row m-fragments (BLOCK_M // 64). A narrower tile groups fewer
    rows/columns and leaves the dword's high bytes unused; the dword index itself is unchanged,
    so the slab keeps its extent.
    """
    n_sub, nd, ng = 2, _MXFP4_PRESHUF_ND, _MXFP4_PRESHUF_NG
    ku, _ = _mxfp4_preshuf_geom(k128)
    # `kk` may be handed in as a traced value: it is the only term that varies with the
    # shape's contraction, and keeping it out of the emitted constants lets one compiled
    # kernel serve every shape rather than one per K.
    nw = n_sub * ku
    if kk is None:
        kk = k128 // n_sub
    lit = isinstance(row, int) and isinstance(kblk, int)
    _d = (lambda a, b: a // b) if lit else udiv
    _m = (lambda a, b: a % b) if lit else umod

    kdw, g = _d(kblk, ng), _m(kblk, ng)
    kh, rem = _d(kdw, nw), _m(kdw, nw)
    u, lo = _d(rem, n_sub), _m(rem, n_sub)
    gspan = 16 * (b_nt if is_b else a_nt)  # rows one packed dword's bytes cover
    grp, loc = _d(row, gspan), _m(row, gspan)
    if is_b:
        # grp = 4 * (wi // 2) + (wi % 2) + 2 * r_region
        blk, off = _d(grp, 4), _m(grp, 4)
        r_region, wi_lo = _d(off, 2), _m(off, 2)
        wi = blk * 2 + wi_lo
    else:
        wi, r_region = _d(grp, 2), _m(grp, 2)
    if b_ilv:
        r, t = _d(loc, b_ilv), _m(loc, b_ilv)
    else:
        t, r = _d(loc, 16), _m(loc, 16)
    last = r_region * n_sub + lo
    base = ((wi * kk + kh * ku) * 64 + r) * nd
    return (base + u * (64 * nd) + g * 64 + last) * 4 + t
