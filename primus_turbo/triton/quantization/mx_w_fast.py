###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""Faster MXFP8 expert-weight quant for the padded MegaMoE caches (PRIMUS_OSS_MOE_MXW_FAST=1).

Same outputs, byte for byte, as quantization_mx_moe_kernel.mx_w (16x32 E8M0 blocks of W for Q, 16x32 blocks of W^T
for QT, zero padding, split = 2 halves for w1), restructured for bandwidth:
  * the tile is loaded directly as a 4-D [row groups, rows, col groups, cols] block, so the block amax is two plain
    axis reductions (no reshape of a 128x128 tile, which made Triton shuffle the fp32 tile through LDS);
  * QT: the amax / quant run in W's own (coalesced) layout on [32-row, 16-col] blocks of W (= 16x32 blocks of W^T);
    only the fp8 result is transposed (Triton converts the 1-byte tile for the coalesced store, 4x less LDS traffic
    than transposing the fp32 tile);
  * tiles of 64 x 64 (all GPT-OSS edges, 2880 = 45 x 64, are tile aligned, so tiles are either all real or all
    padding); padding tiles store zeros without loading.
"""

import torch
import triton
import triton.language as tl

from primus_turbo.triton.quantization.quantization_fp8blk_moe_kernel import _ue8m0_exp
from primus_turbo.triton.quantization.quantization_fp8blk_utils import pow2_neg_fly

__all__ = ["mx_w_fast", "supported"]


@triton.jit
def _src_rows(rp, N, HALF, HALFP, SPLIT: tl.constexpr):
    if SPLIT == 2:
        h = rp // HALFP
        j = rp - h * HALFP
        return h * HALF + j, j < HALF
    return rp, rp < N


@triton.jit
def _mxw_q_kernel(W, Q, S, N, K, NP, KP, HALF, HALFP, FP8_MAX: tl.constexpr, SPLIT: tl.constexpr,
                  RG: tl.constexpr, CG: tl.constexpr, SUB: tl.constexpr):
    """grid (NP // (16 RG), KP // (32 CG SUB), G): Q / S of RG*16 rows x SUB*CG*32 cols, blocks 16 rows x 32 cols."""
    nb = tl.program_id(0)
    g = tl.program_id(2).to(tl.int64)
    a = tl.arange(0, RG)[:, None, None, None]
    i = tl.arange(0, 16)[None, :, None, None]
    b = tl.arange(0, CG)[None, None, :, None]
    j = tl.arange(0, 32)[None, None, None, :]
    rp = nb * (16 * RG) + a * 16 + i  # [RG, 16, 1, 1]
    rs, rv = _src_rows(rp, N, HALF, HALFP, SPLIT)
    r0 = nb * (16 * RG)
    _, tile_live = _src_rows(r0, N, HALF, HALFP, SPLIT)
    wrow = W + g * N * K + rs.to(tl.int64) * K
    qrow = Q + g * NP * KP + rp.to(tl.int64) * KP
    srow = S + g * NP * (KP // 32) + rp.to(tl.int64) * (KP // 32)
    for sub in tl.static_range(SUB):
        c0 = (tl.program_id(1) * SUB + sub) * (32 * CG)
        cp = c0 + b * 32 + j  # [1, 1, CG, 32]
        if tile_live & (c0 < K):
            w = tl.load(wrow + cp, mask=rv & (cp < K), other=0.0).to(tl.float32)
            e = _ue8m0_exp(tl.max(tl.max(tl.abs(w), axis=3, keep_dims=True), axis=1, keep_dims=True), FP8_MAX)
            q = (w * pow2_neg_fly(e)).to(Q.dtype.element_ty)
            tl.store(qrow + cp, q)
            eb = ((e + 127) & 0xFF).to(tl.uint8)  # [RG, 1, CG, 1]
            tl.store(srow + (c0 // 32) + b, tl.broadcast_to(eb, (RG, 16, CG, 1)))
        else:
            tl.store(qrow + cp, tl.zeros((RG, 16, CG, 32), dtype=Q.dtype.element_ty))
            tl.store(srow + (c0 // 32) + b, tl.full((RG, 16, CG, 1), 127, dtype=tl.uint8))


@triton.jit
def _mxw_qt_kernel(W, QT, ST, N, K, NP, KP, HALF, HALFP, FP8_MAX: tl.constexpr, SPLIT: tl.constexpr,
                   NG: tl.constexpr, KG: tl.constexpr, SUB: tl.constexpr):
    """grid (NP // (32 NG), KP // (16 KG SUB), G): QT [SPLIT, G, KP, NP/SPLIT] / ST [.., NP/SPLIT/32] of W^T, blocks
    16 (k) x 32 (n); computed on W's [32 n, 16 k] blocks in W's layout, the fp8 tile transposed for the store."""
    nb = tl.program_id(0)
    g = tl.program_id(2).to(tl.int64)
    G = tl.num_programs(2)
    a = tl.arange(0, NG)[:, None, None, None]
    i = tl.arange(0, 32)[None, :, None, None]
    b = tl.arange(0, KG)[None, None, :, None]
    j = tl.arange(0, 16)[None, None, None, :]
    n0 = nb * (32 * NG)
    rp = n0 + a * 32 + i  # [NG, 32, 1, 1] padded rows of W (= padded cols of W^T)
    rs, rv = _src_rows(rp, N, HALF, HALFP, SPLIT)
    _, tile_live = _src_rows(n0, N, HALF, HALFP, SPLIT)
    NH = NP // SPLIT
    hb = n0 // NH
    cn = rp - hb * NH  # column of W^T within the half
    cg = n0 - hb * NH + a * 32  # [NG, 1, 1, 1] first column of each 32-column group
    wrow = W + g * N * K + rs.to(tl.int64) * K
    qtb = QT + (hb * G + g) * KP * NH
    stb = ST + (hb * G + g) * KP * (NH // 32)
    for sub in tl.static_range(SUB):
        k0 = (tl.program_id(1) * SUB + sub) * (16 * KG)
        kp = k0 + b * 16 + j  # [1, 1, KG, 16]
        if tile_live & (k0 < K):
            w = tl.load(wrow + kp, mask=rv & (kp < K), other=0.0).to(tl.float32)
            e = _ue8m0_exp(tl.max(tl.max(tl.abs(w), axis=3, keep_dims=True), axis=1, keep_dims=True), FP8_MAX)
            q = (w * pow2_neg_fly(e)).to(QT.dtype.element_ty)
            tl.store(qtb + kp.to(tl.int64) * NH + cn, q)
            eb = ((e + 127) & 0xFF).to(tl.uint8)  # [NG, 1, KG, 1]
            tl.store(stb + kp.to(tl.int64) * (NH // 32) + (cg // 32), tl.broadcast_to(eb, (NG, 1, KG, 16)))
        else:
            tl.store(qtb + kp.to(tl.int64) * NH + cn, tl.zeros((NG, 32, KG, 16), dtype=QT.dtype.element_ty))
            tl.store(stb + kp.to(tl.int64) * (NH // 32) + (cg // 32), tl.full((NG, 1, KG, 16), 127, dtype=tl.uint8))


import os as _os

_CFG_Q = tuple(int(v) for v in _os.environ.get("PRIMUS_OSS_MOE_MXW_FAST_Q", "4,4,1,4").split(","))  # RG,CG,SUB,warps
_CFG_T = tuple(int(v) for v in _os.environ.get("PRIMUS_OSS_MOE_MXW_FAST_T", "1,4,3,4").split(","))  # NG,KG,SUB,warps


def supported(N, K, NP, KP, split, cq=None, ct=None):
    """Tiles must not straddle a half (split = 2) and the column tiles must tile KP; a tile whose first row / column
    is real loads with masks (real rows / columns are a prefix of each half / of KP), else it is all padding."""
    rg, cg, sq, _ = cq or _CFG_Q
    ng, kg, st, _ = ct or _CFG_T
    halfp = NP // 2 if split == 2 else NP
    ok_q = halfp % (16 * rg) == 0 and KP % (32 * cg * sq) == 0 and K % 32 == 0
    ok_t = halfp % (32 * ng) == 0 and KP % (16 * kg * st) == 0 and K % 16 == 0
    return ok_q and ok_t


def mx_w_fast(w, q, s, qT, sT, N, K, NP, KP, split, cq=None, ct=None):
    """Drop-in for quantization_mx_moe_kernel.mx_w (q / s or qT / sT may be None)."""
    E = w.shape[0]
    half, halfp = (N // 2, NP // 2) if split == 2 else (N, NP)
    if q is not None:
        rg, cg, sb, nw = cq or _CFG_Q
        _mxw_q_kernel[(NP // (16 * rg), KP // (32 * cg * sb), E)](
            w, q, s, N, K, NP, KP, half, halfp, FP8_MAX=448.0, SPLIT=split, RG=rg, CG=cg, SUB=sb, num_warps=nw
        )
    if qT is not None:
        ng, kg, sb, nw = ct or _CFG_T
        _mxw_qt_kernel[(NP // (32 * ng), KP // (16 * kg * sb), E)](
            w, qT, sT, N, K, NP, KP, half, halfp, FP8_MAX=448.0, SPLIT=split, NG=ng, KG=kg, SUB=sb, num_warps=nw
        )
