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

"""Dense BF16 GEMM for gfx1250 (MI455X): ``out = a @ b.T`` (NT), ``a`` ``[M, K]``, ``b`` ``[N, K]``.

One launch, one ``tile_m x tile_n`` tile of ``out`` per workgroup in GROUP_M super-tiles (``group_m``
m-blocks share each run of n-blocks, so a B panel is reused from L2). Each tile is Mega MoE's GEMM
tile ``nt_gemm_tile`` in its dense mode: TDM loads into two LDS buffers, WMMA 16x16x32, a split
barrier with one deferred sub-step, a two-deep fragment ring, the next k-tile's loads issued ahead of
the fragment reads (``issue_first``) and those reads co-scheduled with the matrix ops
(``lds_cosched``), then an LDS-staged epilogue of 16-byte buffer stores.

Tails: the last m-block's TDM extent and stores stop at ``M`` (any ``M``), the last n-block's at
``N`` (a multiple of 8: the epilogue keeps or drops 8-column chunks). ``K`` is a whole number of
k-tiles, at least two: a multiple of 64 and at least 128 (128-wide k-tiles where 128 divides it,
from 256 on).
"""

import flydsl.compiler as flyc
import flydsl.expr as fx
import torch
from flydsl.expr import rocdl
from flydsl.expr.typing import Constexpr, T

from primus_turbo.flydsl.grouped_gemm.grouped_gemm_bf16_kernel_gfx1250 import (
    _as_ptr,
    _require_gfx1250,
)
from primus_turbo.flydsl.mega.gfx1250.bf16.gemm_nt_tile import (
    EB,
    GFX1250_LDS_BYTES,
    NUM_BUFFERS,
    WAVE,
    nt_gemm_tile,
    resolve_lds_cosched,
    tile_geometry,
)

__all__ = ["gemm_bf16_nt_gfx1250", "gemm_bf16_nt_gfx1250_supported"]

# the epilogue keeps or drops whole 8-column (16-byte) chunks of a row
N_ALIGN = 8
K_TILE_MIN = 64


def _tile_mn(pid, m_blocks: int, n_blocks: int, group_m: int):
    """(m-block, n-block) of tile ``pid``: GROUP_M super-tiles over the m-blocks in launch order."""
    num_pid_in_group = fx.Int32(group_m * n_blocks)
    first_m = (pid // num_pid_in_group) * fx.Int32(group_m)
    rest_m = fx.Int32(m_blocks) - first_m
    group_size_m = (rest_m < fx.Int32(group_m)).select(rest_m, fx.Int32(group_m))
    pid_in_group = pid % num_pid_in_group
    lm = rocdl.readfirstlane(T.i32, first_m + pid_in_group % group_size_m)
    nb = rocdl.readfirstlane(T.i32, pid_in_group // group_size_m)
    return lm, nb


@flyc.jit
def _launch_gemm_bf16_nt(
    arg_c: fx.Pointer,
    arg_a: fx.Pointer,
    arg_b: fx.Pointer,
    stream: fx.Stream,
    i32_m: fx.Int32,
    M_BLOCKS: Constexpr[int],
    N: Constexpr[int],
    K: Constexpr[int],
    tile_m: Constexpr[int],
    tile_n: Constexpr[int],
    tile_k: Constexpr[int],
    m_warp: Constexpr[int],
    n_warp: Constexpr[int],
    group_m: Constexpr[int],
    issue_first: Constexpr[int],
    lds_cosched: Constexpr[int],
):
    block = m_warp * n_warp * WAVE
    arena_bytes = tile_geometry(tile_m, tile_n, tile_k)[3]
    if arena_bytes > GFX1250_LDS_BYTES:
        raise ValueError(f"LDS arena {arena_bytes} B exceeds {GFX1250_LDS_BYTES} B")
    n_blocks = (N + tile_n - 1) // tile_n
    tiles = M_BLOCKS * n_blocks

    @flyc.kernel(name="gemm_bf16_nt_gfx1250", known_block_size=[block, 1, 1])
    def gemm_bf16_nt(
        arg_c: fx.Pointer,
        arg_a: fx.Pointer,
        arg_b: fx.Pointer,
        i32_m: fx.Int32,
    ):
        arena = fx.SharedAllocator(static=False)
        arena.allocate(arena_bytes)
        pid = fx.Int32(fx.block_idx.x)
        live = pid < fx.Int32(tiles)
        block_m, block_n = _tile_mn(pid, M_BLOCKS, n_blocks, group_m)
        m_row = block_m * fx.Int32(tile_m)
        rest_m = i32_m - m_row
        m_rows = (rest_m < fx.Int32(tile_m)).select(rest_m, fx.Int32(tile_m))
        blk_n = block_n * fx.Int32(tile_n)
        c_addr = fx.Int64(fx.ptrtoint(arg_c)) + (fx.Int64(m_row) * fx.Int64(N) + fx.Int64(blk_n)) * fx.Int64(
            EB
        )
        nt_gemm_tile(
            arena.base_ptr,
            gA_base=fx.recast_iter(fx.Int8, arg_a),
            lda=K,
            a_row0=m_row,
            a_rows=i32_m,
            row_idx_table=None,
            row_idx_base=None,
            gB_base=fx.recast_iter(fx.Int8, arg_b),
            ldb=K,
            b_slab=fx.Int64(0),
            blk_n=blk_n,
            c_addr=c_addr,
            ldc=N,
            m_rows=m_rows,
            n_valid=fx.Int32(N) - blk_n,
            i32_k=fx.Int32(K),
            live=live,
            tile_m=tile_m,
            tile_n=tile_n,
            tile_k=tile_k,
            m_warp=m_warp,
            n_warp=n_warp,
            gather=False,
            issue_first=bool(issue_first),
            lds_cosched=bool(lds_cosched),
        )

    gemm_bf16_nt(arg_c, arg_a, arg_b, i32_m).launch(grid=(tiles, 1, 1), block=(block, 1, 1), stream=stream)


_launch_gemm_bf16_nt.compile_hints["llvm_options"] = {"amdgpu-expert-scheduling-mode": True}

_COMPILED: dict = {}
_CONSTEXPR0 = 5


def _tile_k(K: int) -> int:
    return 128 if K % 128 == 0 and K // 128 >= NUM_BUFFERS else K_TILE_MIN


def gemm_bf16_nt_gfx1250_supported(a: torch.Tensor, b: torch.Tensor, tile_m: int = 256) -> bool:
    """Whether ``gemm_bf16_nt_gfx1250(a, b)`` takes these operands (the device is not checked)."""
    if a.dim() != 2 or b.dim() != 2:
        return False
    if a.dtype != torch.bfloat16 or b.dtype != torch.bfloat16:
        return False
    M, K = a.shape
    N = b.shape[0]
    ok = b.shape[1] == K and M > 0 and N > 0
    ok = ok and N % N_ALIGN == 0 and K % K_TILE_MIN == 0 and K // _tile_k(K) >= NUM_BUFFERS
    # the epilogue's buffer resource spans tile_m rows of C in 32-bit bytes
    ok = ok and tile_m * N * EB < 2**31
    ok = ok and a.is_contiguous() and b.is_contiguous()
    return ok and a.data_ptr() % 16 == 0 and b.data_ptr() % 16 == 0


def gemm_bf16_nt_gfx1250(
    a: torch.Tensor,
    b: torch.Tensor,
    out: torch.Tensor | None = None,
    *,
    tile_m: int = 256,
    tile_n: int = 256,
    tile_k: int = 0,
    m_warp: int = 4,
    n_warp: int = 2,
    group_m: int = 16,
    issue_first: int = 1,
    lds_cosched: int = -1,
) -> torch.Tensor:
    """``a @ b.T`` in bf16 (fp32 accumulation): ``a`` ``[M, K]``, ``b`` ``[N, K]``, both contiguous;
    the result ``[M, N]``, into ``out`` when given. ``N`` is a multiple of 8, ``K`` of 64 and at least
    128. ``tile_k`` 0 is 128 when it divides K into two or more k-tiles, else 64. ``issue_first`` and
    ``lds_cosched`` are ``nt_gemm_tile``'s (``lds_cosched`` -1: wherever the tile allows it)."""
    _require_gfx1250(a.device)
    assert gemm_bf16_nt_gfx1250_supported(a, b, tile_m), (
        f"unsupported operands: a {tuple(a.shape)} {a.dtype}, b {tuple(b.shape)} {b.dtype} "
        f"(bf16, contiguous, 16-byte aligned, N % {N_ALIGN} == 0, K % {K_TILE_MIN} == 0, K >= {2 * K_TILE_MIN})"
    )
    M, K = a.shape
    N = b.shape[0]
    tile_k = tile_k or _tile_k(K)
    assert K % tile_k == 0 and K // tile_k >= NUM_BUFFERS, "K must be a whole number of >= 2 k-tiles"
    if out is None:
        out = torch.empty(M, N, dtype=a.dtype, device=a.device)
    assert out.shape == (M, N) and out.dtype == a.dtype and out.is_contiguous() and out.data_ptr() % 16 == 0
    args = (
        _as_ptr(out),
        _as_ptr(a),
        _as_ptr(b),
        torch.cuda.current_stream(),
        M,
        (M + tile_m - 1) // tile_m,
        N,
        K,
        tile_m,
        tile_n,
        tile_k,
        m_warp,
        n_warp,
        group_m,
        int(issue_first),
        resolve_lds_cosched(lds_cosched, issue_first, tile_m, tile_n, m_warp, n_warp),
    )
    key = args[_CONSTEXPR0:]
    fn = _COMPILED.get(key)
    if fn is None:
        # flyc.compile runs the launch itself (and returns None under FlyDSL's COMPILE_ONLY)
        fn = flyc.compile(_launch_gemm_bf16_nt, *args)
        if fn is not None:
            _COMPILED[key] = fn
    else:
        fn(*args)
    return out
