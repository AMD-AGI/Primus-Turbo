###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""Transpose a grouped MX_W cache without decoding or rounding the weight."""

import torch
import triton
import triton.language as tl


@triton.jit
def _transpose_tiles(X, Y, N: tl.constexpr, K: tl.constexpr, TILES: tl.constexpr):
    # Both operands store contiguous 16x16 tiles. Transpose the tile grid
    # within each expert and the 256 bytes within each tile.
    tile = tl.program_id(0) * TILES + tl.arange(0, TILES)
    row = tile // (K // 16)
    dst = (row // (N // 16) * (K // 16) + tile % (K // 16)) * (N // 16) + row % (N // 16)
    byte = tl.arange(0, 256)
    x = tl.load(X + tile[:, None].to(tl.int64) * 256 + byte[None, :])
    y = tl.permute(tl.reshape(x, (TILES, 16, 16)), (0, 2, 1))
    tl.store(Y + dst[:, None].to(tl.int64) * 256 + byte[None, :], tl.reshape(y, (TILES, 256)))


@triton.jit
def _transpose_scales(S, D, N: tl.constexpr, K: tl.constexpr, BLOCK: tl.constexpr):
    # Each 32x32 block uses one scale repeated over 32 rows, four blocks
    # packed per 128-wide K step. Read one byte per block and replicate it.
    i = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    k = i // (N // 32)
    n = i % (N // 32)
    src = ((k // (K // 32)) * (N // 32) + n) * (K // 128) + (k % (K // 32)) // 4
    scale = tl.load(S + src.to(tl.int64) * 128 + k % 4)
    dst = (i // 4).to(tl.int64) * 128 + i % 4
    tl.store(D + dst[:, None] + 4 * tl.arange(0, 32)[None, :], scale[:, None])


def transpose_mx_weight(q, scale):
    """Build the dgrad operand of a 128-aligned, 32x32-scaled grouped weight."""
    from primus_turbo.flydsl.quantization.gfx1250.mxfp8_quant_kernel import _bufs

    g, n, k = q.shape
    out, out_scale = _bufs((g,), k, n, True, q)
    tiles = 32
    _transpose_tiles[(q.numel() // (256 * tiles),)](q.view(torch.uint8), out.view(torch.uint8), n, k, tiles)
    _transpose_scales[(q.numel() // (1024 * 16),)](
        scale.view(torch.uint8), out_scale.view(torch.uint8), n, k, 16
    )
    return out, out_scale
