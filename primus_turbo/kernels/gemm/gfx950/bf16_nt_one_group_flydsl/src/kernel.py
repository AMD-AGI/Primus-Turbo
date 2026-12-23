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

"""The grouped NT forward kernel of the FlyDSL bf16 GEMM, as this Cell launches it.

Copied from ``primus_turbo/flydsl/grouped_gemm/grouped_gemm_bf16_kernel.py`` (see ``provenance`` in
the manifest), reduced to what the NT forward needs: the M tile table, the kernel that maps a
workgroup to one tile, and its launch. The variable-K, wgrad and NN kernels of the original are
not part of this Cell. The tile itself is ``tile_gemm.py``; this file decides which tile a
workgroup computes and how many workgroups are launched.
"""

import flydsl.compiler as flyc
import flydsl.expr as fx
import torch
from flydsl._mlir import ir
from flydsl._mlir.dialects import arith as _std_arith
from flydsl._mlir.dialects import llvm as _llvm
from flydsl.expr import const_expr
from flydsl.expr.primitive import get_iter as _get_iter
from flydsl.expr.primitive import ptrtoint as _ptrtoint
from flydsl.expr.utils.arith import ArithValue

from primus_turbo.common.flydsl.buffer_ops.buffer_ops import create_llvm_ptr
from primus_turbo.common.flydsl.prims.prims import _i64

from .gemm_helper import (
    _readfirstlane_i32,
    group_m_tile_decode,
    make_bf16_fp16_tile_tensor,
    make_value_attrs,
    xcd_band_remap_pid,
)
from .tile_gemm import _make_shared_storage, gemm_bf16_nt_tile


def _load_i32(base, offset):
    """Scalar i32 table read at element `offset` off an int64 base pointer."""
    ptr = create_llvm_ptr(base + _i64(offset) * _std_arith.constant(fx.T.i64, 4))
    return ArithValue(_llvm.load(ir.IntegerType.get_signless(32), ptr))


# bf16 and fp16 run the same pipeline; only the mfma operand format differs.
_F16 = (torch.bfloat16, torch.float16)


def _ab_ty(dtype: torch.dtype):
    """Operand format for the mfma atom. Cf. the fp8 kernels' _ea/_eb: the format is a type
    the tile carries, not a boolean it has to re-derive."""
    return fx.Float16 if dtype == torch.float16 else fx.BFloat16


def _grid_x(total_tiles: int, cap_cu: int) -> int:
    """WGs to launch: one per tile unless a CU budget caps it, in which case a fixed grid of
    that many strides the tile space. Both operands are host ints, so this is a plain min --
    the fp8 kernel needs arith.select only because its tile count is a runtime value."""
    if cap_cu <= 0:
        return total_tiles
    ncus = torch.cuda.get_device_properties(torch.cuda.current_device()).multi_processor_count
    return min(total_tiles, int(cap_cu), ncus)


def m_tile_upper_bound(total_m: int, block_m: int, groups: int) -> int:
    """Tiles the M axis can need, from the shape alone: cutting at expert boundaries costs at
    most one short tile per expert, so this holds for any group lengths."""
    return (total_m + block_m - 1) // block_m + groups


def build_m_tile_table(group_lens, group_offs, block_m: int, upper: int) -> torch.Tensor:
    """(expert, first row, row count) per M tile, one expert per tile, built on device."""
    lens = group_lens.to(torch.int64)
    offs = group_offs.to(torch.int64)
    blocks = (lens + (block_m - 1)) // block_m
    first = torch.cumsum(blocks, 0) - blocks
    total = first[-1] + blocks[-1]
    idx = torch.arange(upper, device=lens.device, dtype=torch.int64)
    g = (torch.searchsorted(first, idx, right=True) - 1).clamp_(min=0, max=lens.numel() - 1)
    local = idx - first[g]
    live = idx < total
    rows = torch.where(live, (lens[g] - local * block_m).clamp_(min=0, max=block_m), torch.zeros_like(idx))
    start = torch.where(live, offs[g] + local * block_m, torch.zeros_like(idx))
    return torch.stack([g, start, rows], dim=1).to(torch.int32).contiguous()


def _ptr_only_view(t: torch.Tensor) -> torch.Tensor:
    return t.contiguous().view(torch.int32)


def _compile_grouped_bf16_nt(
    M_TILES,
    N,
    K,
    G,
    BLOCK_M=256,
    BLOCK_N=256,
    GROUP_M=1,
    num_xcd=8,
    xcd_band=32,
    waves_per_eu=2,
    agpr_alloc=0,
    nt_vmcnt=3,
    ab_ty=fx.BFloat16,
    out_fp16=False,
    cap_cu=0,
):
    # cap_cu > 0 reserves CUs for a co-running kernel: a fixed grid of cap_cu WGs strides the
    # tile space instead of one WG per tile. cap_cu = 0 keeps the one-tile-per-WG launch the
    # full-device path was tuned on, byte for byte.
    persistent = cap_cu > 0
    # Tiles are cut per expert (build_m_tile_table), so none straddles two whatever the lengths.
    N_BLOCKS_M = M_TILES
    N_BLOCKS_N = (N + BLOCK_N - 1) // BLOCK_N
    TOTAL_TILES = N_BLOCKS_M * N_BLOCKS_N
    B_GRP = N * K  # elements of one expert's weight slab
    assert GROUP_M >= 1 and GROUP_M & (GROUP_M - 1) == 0, "GROUP_M must be a power of two"
    SharedStorage = _make_shared_storage(BLOCK_M, BLOCK_N)

    @flyc.kernel(name="kernel_grouped_bf16_nt", known_block_size=[512, 1, 1])
    def kernel_grouped_nt(
        A: fx.Tensor,
        B: fx.Tensor,
        C: fx.Tensor,
        m_tiles: fx.Tensor,
        c_n: fx.Int32,
    ):
        _ = str(fx.thread_idx.x)
        lds = fx.SharedAllocator().allocate(SharedStorage).peek()
        mt_base = fx.Int64(_ptrtoint(_get_iter(m_tiles)))

        # Free function, not inlined at the call: the ast-rewriter would otherwise collect the
        # loaders built inside it as scf.for iter_args. Same reason as the fp8 kernel's _do_tile.
        def _do_tile(pid):
            tile = xcd_band_remap_pid(pid, TOTAL_TILES, num_xcd, xcd_band)
            block_m, block_n = group_m_tile_decode(tile, N_BLOCKS_M, N_BLOCKS_N, GROUP_M)
            _e = block_m * fx.Int32(3)
            g_idx = _load_i32(mt_base, _e)
            m_row = _load_i32(mt_base, _e + fx.Int32(1))
            # Wave-uniform: these three feed SRD bases and record counts, and a buffer descriptor
            # built from a per-lane value is garbage -- which is how the row count first showed up,
            # as a non-deterministic wrong answer rather than a fault.
            m_rows = _readfirstlane_i32(_load_i32(mt_base, _e + fx.Int32(2)))

            a_base = fx.Int64(_ptrtoint(_get_iter(A)))
            b_base = fx.Int64(_ptrtoint(_get_iter(B)))
            c_base = fx.Int64(_ptrtoint(_get_iter(C)))
            # Sized by the tile's own rows: the last tile of a run is short, and a fixed BLOCK_M
            # window would read past the end of A for the final expert.
            a_tile = make_bf16_fp16_tile_tensor(a_base, _i64(m_row) * fx.Int64(K * 2), m_rows * fx.Int32(K))
            b_tile = make_bf16_fp16_tile_tensor(b_base, _i64(g_idx) * fx.Int64(B_GRP * 2), B_GRP)
            c_tile = make_bf16_fp16_tile_tensor(
                c_base, _i64(m_row) * fx.Int64(2) * _i64(c_n), m_rows * fx.Int32(N)
            )

            gemm_bf16_nt_tile(
                a_tile,
                b_tile,
                c_tile,
                m_rows,  # a short run ends in a tile that stores fewer than BLOCK_M rows
                c_n,
                lds,
                fx.Int32(0),  # A/C are already rebased onto this tile's rows
                block_n,
                K=K,
                BLOCK_M=BLOCK_M,
                BLOCK_N=BLOCK_N,
                n_blocks=N_BLOCKS_N,
                GROUP_M=GROUP_M,
                num_xcd=num_xcd,
                ab_ty=ab_ty,
                out_fp16=out_fp16,
                nt_vmcnt=nt_vmcnt,
                pair_n=N % 2 == 0 and not out_fp16,
                n_tail=N % BLOCK_N,
                persistent=persistent,
            )

        if const_expr(persistent):
            for t in range(fx.block_idx.x, TOTAL_TILES, fx.grid_dim.x):
                _do_tile(t)
        else:
            _do_tile(fx.block_idx.x)

    @flyc.jit
    def launch_grouped_nt(
        A: fx.Tensor,
        B: fx.Tensor,
        C: fx.Tensor,
        m_tiles: fx.Tensor,
        c_n: fx.Int32,
        stream: fx.Stream,
    ):
        kernel_grouped_nt(
            A,
            B,
            C,
            m_tiles,
            c_n,
            value_attrs=make_value_attrs(waves_per_eu, agpr_alloc, "512,512"),
        ).launch(grid=(_grid_x(TOTAL_TILES, cap_cu), 1, 1), block=(512, 1, 1), stream=stream)

    return launch_grouped_nt
