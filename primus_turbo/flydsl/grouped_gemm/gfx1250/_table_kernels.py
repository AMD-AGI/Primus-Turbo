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

"""gfx1250 grouped-GEMM one-launch table kernels (@flyc.jit _launch_m_tile_tables /
_launch_expert_table). Split out of grouped_gemm_bf16_kernel_gfx1250.py in W3 Phase 2, Stage 2."""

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


@flyc.jit
def _launch_m_tile_tables(
    arg_out: fx.Pointer,
    arg_offs: fx.Pointer,
    stream: fx.Stream,
    i32_upper: fx.Int32,
    i32_grid: fx.Int32,
    n_groups: Constexpr[int],
    block_m: Constexpr[int],
    offs_words: Constexpr[int],
    tt: Constexpr[int],
):
    """``build_m_tile_map`` and, with ``tt``, ``build_m_tile_tt`` of it for ``i32_upper`` m-tiles. Every workgroup
    stages the offsets and the inclusive scan of the per-expert tile counts in LDS; workgroup 0 writes the map (and
    the zero pad up to ``_tt_off``), and thread t of the grid the record of m-tile t. ``offs_words`` is 2 for int64
    offsets, of which the kernel reads the low word."""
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
            lds[i] = offs[i * fx.Int32(offs_words)]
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
            # torch.searchsorted(incl, t, right=True), clamped to G - 1, then `build_m_tile_tt`'s record.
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


@flyc.jit
def _launch_expert_table(
    arg_out: fx.Pointer,
    arg_offs: fx.Pointer,
    arg_len: fx.Pointer,
    stream: fx.Stream,
    i32_grid: fx.Int32,
    n_groups: Constexpr[int],
    offs_words: Constexpr[int],
    len_words: Constexpr[int],
):
    """``build_expert_table``: (offs[g], masked_k[g]) per expert, offs[g + 1] - offs[g] for ``len_words`` = 0; one
    thread per expert. A word count of 2 reads the low word of an int64."""
    G = n_groups
    BLK = _TBL_BLOCK

    @flyc.kernel(name="kernel_grouped_bf16_expert_table_gfx1250", known_block_size=[BLK, 1, 1])
    def kernel_expert_table(arg_out: fx.Pointer, arg_offs: fx.Pointer, arg_len: fx.Pointer):
        e = fx.Int32(fx.block_idx.x) * fx.Int32(BLK) + fx.Int32(fx.thread_idx.x)
        live = e < fx.Int32(G)
        e = live.select(e, fx.Int32(G - 1))
        out = _i32_table(arg_out)
        offs = _i32_table(arg_offs)
        start = offs[e * fx.Int32(offs_words)]
        if const_expr(len_words):
            length = _i32_table(arg_len)[e * fx.Int32(len_words)]
        else:
            length = offs[(e + fx.Int32(1)) * fx.Int32(offs_words)] - start
        if live:
            out[e * fx.Int32(2)] = start
            out[e * fx.Int32(2) + fx.Int32(1)] = length

    kernel_expert_table(arg_out, arg_offs, arg_len).launch(
        grid=(i32_grid, 1, 1), block=(BLK, 1, 1), stream=stream
    )


__all__ = [
    "_launch_m_tile_tables",
    "_launch_expert_table",
]
