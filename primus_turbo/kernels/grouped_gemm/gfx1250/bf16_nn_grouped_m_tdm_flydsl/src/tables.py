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

"""The m-tile table of grouped_gemm/gfx1250/bf16_nn_grouped_m_tdm_flydsl: which expert and which rows each m-tile holds.

The rows of an expert are cut into m-tiles of ``tile_m``, its last one short. As int32 words, for ``G`` experts:
``[incl(G) | offs(G + 1)]``, ``incl[g]`` the tiles of experts 0 to g; and, where the kernel decodes from records
(``tt_dec``), from word ``_tt_off(G)`` on 8 words per m-tile: the expert, its first row, its row count, the first and the end
m-tile of the expert, and three zeros. A tile past the last expert's has no rows."""

from __future__ import annotations

import flydsl.compiler as flyc
import flydsl.expr as fx
import torch
from flydsl.expr import const_expr, gpu, range_constexpr
from flydsl.expr.typing import Constexpr

from .kernel import _i32_table, _tt_off

_TBL_BLOCK = 256


@flyc.jit
def _launch_m_tile_tables(
    arg_out: fx.Pointer,
    arg_offs: fx.Pointer,
    stream: fx.Stream,
    i32_upper: fx.Int32,
    i32_grid: fx.Int32,
    n_groups: Constexpr[int],
    block_m: Constexpr[int],
    tt: Constexpr[int],
    device: Constexpr[int],  # the GPU's index: a compiled launcher runs on the GPU of its first launch only
):
    """Every workgroup stages the offsets (the low words of int64) and the inclusive scan of the per-expert tile counts
    in LDS; workgroup 0 writes the map (and the zero pad up to ``_tt_off``), and, with ``tt``, thread t of the grid the
    record of m-tile t < ``i32_upper``."""
    G = n_groups
    BLK = _TBL_BLOCK
    CH = -(-G // BLK)
    ROUNDS = (-(-G // CH) - 1).bit_length()
    HEAD = _tt_off(G) if tt else 2 * G + 1
    # LDS words: offs[G + 1] | incl[G] | two buffers of per-thread partial sums | a sink for the idle threads
    S_INCL, S_PART = G + 1, 2 * G + 1
    S_SINK = S_PART + 2 * BLK

    @flyc.kernel(name="kernel_grouped_bf16_m_tile_tables_gfx1250", known_block_size=[BLK, 1, 1])
    def kernel_m_tile_tables(arg_out: fx.Pointer, arg_offs: fx.Pointer, i32_upper: fx.Int32):
        tid = fx.Int32(fx.thread_idx.x)
        pid = fx.Int32(fx.block_idx.x)
        zero = tid * fx.Int32(0)
        out = _i32_table(arg_out)
        offs = _i32_table(arg_offs)
        arena = fx.SharedAllocator(static=False)
        arena.allocate(4 * (S_SINK + 1))
        lds = fx.recast_iter(fx.Int32, arena.base_ptr)

        for r in range_constexpr(-(-(G + 1) // BLK)):
            i = tid + fx.Int32(r * BLK)
            i = (i < fx.Int32(G)).select(i, fx.Int32(G))
            lds[i] = offs[i * fx.Int32(2)]
        gpu.barrier()

        # Thread i owns experts [i * CH, i * CH + CH): their tile counts, scanned in registers, then the per-thread
        # totals scanned across the workgroup (Hillis-Steele, one LDS buffer read and the other written per round).
        run = []
        acc = zero
        for j in range_constexpr(CH):
            e = tid * fx.Int32(CH) + fx.Int32(j)
            live = e < fx.Int32(G)
            e = live.select(e, fx.Int32(G - 1))
            n = lds[e + fx.Int32(1)] - lds[e]
            acc = acc + live.select((n + fx.Int32(block_m - 1)) // fx.Int32(block_m), zero)
            run.append(acc)
        lds[fx.Int32(S_PART) + tid] = acc
        gpu.barrier()
        incl = acc
        for r in range_constexpr(ROUNDS):
            far = tid >= fx.Int32(1 << r)
            prev = lds[fx.Int32(S_PART + (r % 2) * BLK) + far.select(tid - fx.Int32(1 << r), zero)]
            incl = far.select(incl + prev, incl)
            lds[fx.Int32(S_PART + (r + 1) % 2 * BLK) + tid] = incl
            gpu.barrier()
        for j in range_constexpr(CH):
            e = tid * fx.Int32(CH) + fx.Int32(j)
            lds[(e < fx.Int32(G)).select(fx.Int32(S_INCL) + e, fx.Int32(S_SINK))] = incl - acc + run[j]
        gpu.barrier()

        for r in range_constexpr(-(-HEAD // BLK)):
            w = tid + fx.Int32(r * BLK)
            in_map = w < fx.Int32(2 * G + 1)
            slot = (w < fx.Int32(G)).select(fx.Int32(S_INCL) + w, in_map.select(w - fx.Int32(G), zero))
            v = in_map.select(lds[slot], zero)
            if (pid == zero) & (w < fx.Int32(HEAD)):
                out[w] = v

        if const_expr(tt):
            # torch.searchsorted(incl, t, right=True), clamped to G - 1, then the record.
            t = pid * fx.Int32(BLK) + tid
            lo, hi = zero, zero + fx.Int32(G)
            for _ in range_constexpr(G.bit_length()):
                mid = (lo + hi) // fx.Int32(2)
                v = lds[fx.Int32(S_INCL) + (mid < fx.Int32(G - 1)).select(mid, fx.Int32(G - 1))]
                open_ = lo < hi
                lo, hi = (open_ & (v <= t)).select(mid + fx.Int32(1), lo), (open_ & (v > t)).select(mid, hi)
            g = (lo < fx.Int32(G - 1)).select(lo, fx.Int32(G - 1))
            end = lds[fx.Int32(S_INCL) + g]
            row_beg = lds[g]
            n = lds[g + fx.Int32(1)] - row_beg
            first = end - (n + fx.Int32(block_m - 1)) // fx.Int32(block_m)
            local = t - first
            raw = n - local * fx.Int32(block_m)
            rows = (raw < fx.Int32(block_m)).select(raw, fx.Int32(block_m))
            rows = (rows > zero).select(rows, zero)
            m_row = (rows > zero).select(row_beg + local * fx.Int32(block_m), zero)
            rec = (g, m_row, rows, first, end, zero, zero, zero)
            b = fx.Int32(HEAD) + t * fx.Int32(8)
            if t < i32_upper:
                for j in range_constexpr(8):
                    out[b + fx.Int32(j)] = rec[j]

    kernel_m_tile_tables(arg_out, arg_offs, i32_upper).launch(
        grid=(i32_grid, 1, 1), block=(BLK, 1, 1), stream=stream
    )


_COMPILED: dict = {}  # constexprs -> compiled launcher


def m_tile_table(group_offs: torch.Tensor, tile_m: int, records: int, device: int) -> torch.Tensor:
    """The m-tile table of a call, from one launch on the current stream, for ``records`` m-tiles (0: the map only)."""
    g = group_offs.numel() - 1
    size = _tt_off(g) + 8 * records if records else 2 * g + 1
    out = torch.empty(size, dtype=torch.int32, device=group_offs.device)
    const = (g, tile_m, 1 if records else 0, device)
    args = (
        flyc.from_c_void_p(fx.Int8, out.data_ptr(), assumed_align=16),
        flyc.from_c_void_p(fx.Int8, group_offs.data_ptr(), assumed_align=8),
        torch.cuda.current_stream(),
        records,
        max(1, -(-records // _TBL_BLOCK)),
        *const,
    )
    fn = _COMPILED.get(const)
    if fn is not None:
        fn(*args)
    else:  # compiles and runs this call (None: compile only)
        fn = flyc.compile(_launch_m_tile_tables, *args)
        if fn is not None:
            _COMPILED[const] = fn
    return out
