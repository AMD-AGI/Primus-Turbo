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

"""gfx1250 grouped-GEMM NT m-tile decoder cluster (used only by the NT kernel). Same directory as
the kernels for FlyDSL's same-directory dependency hashing. Split out in W3 Phase 2, Stage 2."""

from __future__ import annotations

import flydsl.compiler as flyc
import flydsl.expr as fx
import torch
from flydsl._mlir import ir
from flydsl._mlir.dialects import llvm as _llvm
from flydsl._mlir.dialects import rocdl as _rocdl
from flydsl._mlir.dialects import vector as _vector
from flydsl.expr import const_expr, gpu, range_constexpr, rocdl
from flydsl.expr.arith import _to_raw as _raw
from flydsl.expr.rocdl import cluster as _cluster
from flydsl.expr.rocdl import tdm_ops
from flydsl.expr.typing import Constexpr, T
from flydsl.expr.typing import Vector as Vec

from ._consts import *  # noqa: F401,F403
from ._device_helpers import *  # noqa: F401,F403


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


def _decode_m_tile_scan(mt, blk_m_idx, n_groups: int, block_m: int):
    G = n_groups
    t = rocdl.readfirstlane(T.i32, blk_m_idx)
    zero = t * fx.Int32(0)
    one = zero + fx.Int32(1)
    acc = zero
    found = zero
    g_idx = zero
    first_g = zero
    len_g = zero
    row_beg = zero
    prev = mt[zero]
    for i in range_constexpr(G):
        nxt = mt[zero + fx.Int32(i + 1)]
        li = nxt - prev
        bi = (li + fx.Int32(block_m - 1)) // fx.Int32(block_m)
        acc2 = acc + bi
        take = (t < acc2).select(one, zero) * (one - found)
        g_idx = g_idx + take * (fx.Int32(i) - g_idx)
        first_g = first_g + take * (acc - first_g)
        len_g = len_g + take * (li - len_g)
        row_beg = row_beg + take * (prev - row_beg)
        found = found + take
        acc = acc2
        prev = nxt
    len_g = len_g * found
    row_beg = row_beg * found
    local = t - first_g
    raw = len_g - local * fx.Int32(block_m)
    rows = (raw < fx.Int32(block_m)).select(raw, fx.Int32(block_m))
    rows = (rows > zero).select(rows, zero)
    m_row = (rows > zero).select(row_beg + local * fx.Int32(block_m), zero)
    return (
        rocdl.readfirstlane(T.i32, g_idx),
        rocdl.readfirstlane(T.i32, m_row),
        rocdl.readfirstlane(T.i32, rows),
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


def _decode_m_tile_span_mvec_issue(mt, blk_m_idx, n_groups: int, lane):
    """The per-lane loads of `_decode_m_tile_span_mvec_finish`, for any n_groups: entry e of the map's two
    halves sits in slot e // 32 of lane e % 32. One round of independent loads: ceil(G / 32) end tiles and
    ceil((G + 1) / 32) group offsets per lane, indices clamped to the map."""
    G = n_groups
    t = rocdl.readfirstlane(T.i32, blk_m_idx)
    ends = []
    for j in range((G + 31) // 32):
        e = lane + fx.Int32(32 * j)
        ends.append(mt[(e < fx.Int32(G - 1)).select(e, fx.Int32(G - 1))])
    offs = []
    for j in range((G + 32) // 32):
        e = lane + fx.Int32(32 * j)
        offs.append(mt[fx.Int32(G) + (e < fx.Int32(G)).select(e, fx.Int32(G))])
    return t, ends, offs


def _decode_m_tile_span_mvec_finish(issued, n_groups: int, block_m: int, lane):
    """`_decode_m_tile_span` from `_decode_m_tile_span_mvec_issue`'s slots: one ballot per slot counts the
    experts ending at or before the tile, and the expert's entries come back by a uniform slot select and a
    readlane. Same results for every non-decreasing table."""
    G = n_groups
    t, ends, offs = issued
    zero = t * fx.Int32(0)
    cnt = zero
    for j in range(len(ends)):
        le = ends[j] <= t
        if G < 32 * (j + 1):
            le = (lane < fx.Int32(G - 32 * j)).select(le, lane < zero)
        mask = fx.Int32(rocdl.ballot(T.i32, le))
        cnt = cnt + fx.Int32(_llvm.intr_ctpop(_raw(mask)))
    g_idx = rocdl.readfirstlane(T.i32, (cnt < fx.Int32(G)).select(cnt, fx.Int32(G - 1)))

    def _entry(slots, i):
        hi = i >> fx.Int32(5)
        v = slots[0]
        for j in range(1, len(slots)):
            v = (hi == fx.Int32(j)).select(slots[j], v)
        return fx.Int32(rocdl.readlane(T.i32, v, i & fx.Int32(31)))

    end_g = _entry(ends, g_idx)
    row_beg = _entry(offs, g_idx)
    len_g = _entry(offs, g_idx + fx.Int32(1)) - row_beg
    first_g = end_g - (len_g + fx.Int32(block_m - 1)) // fx.Int32(block_m)
    return (
        g_idx,
        *_m_tile_rows(t, zero, row_beg, len_g, first_g, block_m),
        rocdl.readfirstlane(T.i32, first_g),
        rocdl.readfirstlane(T.i32, end_g),
    )


__all__ = [
    "_decode_m_tile_tt",
    "_decode_m_tile_tt_issue",
    "_decode_m_tile_tt_finish",
    "_decode_m_tile_span_vec_issue",
    "_decode_m_tile_span_vec_finish",
    "_decode_m_tile_scan",
    "_m_tile_search",
    "_m_tile_rows",
    "_decode_m_tile",
    "_decode_m_tile_span",
    "_decode_m_tile_span_vec",
    "_decode_m_tile_span_mvec_issue",
    "_decode_m_tile_span_mvec_finish",
]
