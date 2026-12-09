###############################################################################
# SPDX-License-Identifier: MIT
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
###############################################################################

"""MXFP8 expert forward / dgrad grouped NT GEMM for gfx1250 on the dsv4up Gluon main loop (PRIMUS_OSS_MOE_MX8_GG=1).

    C[seg_g, :] = A[seg_g, :] @ B[g]^T        seg_g = [poffs[g], poffs[g] + W)  (every expert window exactly W rows)
    A [P, K] e4m3 (row stride lda >= K: a K-slice of a wider row is fine), B [G, N, K] e4m3, C [P, N] bf16,
    E8M0 block-32 scales sA [P, K/32] / sB [G, N, K/32] in dsv4up's packed layout ([rows/128, K*4]): written that
    way by the MX8 quant / weight-refresh kernels (PRIMUS_OSS_MOE_MX8_GG_PK / _WPK), or repacked here (pack_one).

Each expert is a dense [W, K] x [N, K]^T GEMM, so the tile is dsv4up's _gemm_tile unchanged (256x256x256, 8 waves, TDM
loads, 5-stage warp pipeline, wmma_scaled 16x16x128 with block-32 scales, c x c CTA cluster with TDM multicast, TDM
store epilogue). The WMMA sequence (one scaled 16x16x128 WMMA per 128 k, ascending, one fp32 accumulator) and the one
bf16 rounding are the FlyDSL mxgp kernel's, so C is bit-identical to mxgp_fp8blk_nt on the live rows. kreal (SKIP_HI):
the last k-step's upper 128 k are skipped when they are zero padding of both operands (exact: they add zeros).
"""

import os

import torch
import triton
import triton.experimental.gluon.language as gl
import triton.language as tl
from triton.experimental import gluon

from primus_turbo.gluon.gemm.gemm_fp8blk_kernel import _gemm_tile, _get_xcd_swizzled_pids, _layouts


@gluon.jit
def mx8_gg_kernel(a_ptr, b_ptr, c_ptr, as_ptr, bs_ptr, offs_ptr, W: gl.constexpr, N: gl.constexpr, K: gl.constexpr,
                  G: gl.constexpr, stride_am: gl.constexpr, stride_sa: gl.constexpr, stride_sb: gl.constexpr,
                  GRID_MN: gl.constexpr, SHARED_LAYOUT_A: gl.constexpr, SHARED_LAYOUT_B2: gl.constexpr,
                  SHARED_SCALE_A: gl.constexpr, SHARED_SCALE_B: gl.constexpr, WMMA_LAYOUT: gl.constexpr,
                  LOAD_WMMA_LAYOUT: gl.constexpr, B2_LOAD_LAYOUT: gl.constexpr, OUTPUT_CGA_LAYOUT: gl.constexpr,
                  BLOCK_M: gl.constexpr, BLOCK_N: gl.constexpr, CTA_M: gl.constexpr, CTA_N: gl.constexpr,
                  GROUP_M: gl.constexpr, SKIP_HI: gl.constexpr = False):
    MT: gl.constexpr = W // BLOCK_M
    # the stacked [G * W, N] tile grid (expert-major m-tiles), chiplet transform + GROUP_M super-rows
    pid_mg, pid_n = _get_xcd_swizzled_pids(G * W, N, BLOCK_M, BLOCK_N, GRID_MN, 8, GROUP_M)
    g = pid_mg // MT
    pid_m = pid_mg % MT
    r0 = gl.load(offs_ptr + g).to(gl.int64)  # first pool row of expert g (a multiple of 128)
    _gemm_tile(pid_m, pid_n, a_ptr + r0 * stride_am, b_ptr + g.to(gl.int64) * (N * K), c_ptr + r0 * N,
               as_ptr + (r0 // 128) * stride_sa, bs_ptr + g.to(gl.int64) * (N // 128) * stride_sb,
               W, N, K, stride_am, K, N, stride_sa, stride_sb, False, SHARED_LAYOUT_A, SHARED_LAYOUT_B2,
               SHARED_SCALE_A, SHARED_SCALE_B, WMMA_LAYOUT, LOAD_WMMA_LAYOUT, B2_LOAD_LAYOUT, OUTPUT_CGA_LAYOUT,
               BLOCK_M, BLOCK_N, CTA_M, CTA_N, SKIP_HI=SKIP_HI)


@triton.jit
def _pack2_kernel(S0, D0, R0, SW0, S1, D1, SW1, NKC, BKC: tl.constexpr):
    """dsv4up-packed copies of two plain E8M0 planes (row strides SW0 / SW1 int32 words, NKC words per row):
    D32[c, kc*128 + j*4 + i] = S32[c*128 + i*32 + j, kc]. grid (R0/128 + R1/128, cdiv(NKC, BKC))."""
    c = tl.program_id(0)
    n0 = R0 // 128
    if c < n0:
        src = S0
        dst = D0
        sw = SW0
    else:
        src = S1
        dst = D1
        sw = SW1
        c = c - n0
    kc = tl.program_id(1) * BKC + tl.arange(0, BKC)
    t = tl.arange(0, 128)
    row = c * 128 + (t % 4) * 32 + t // 4
    m = (kc < NKC)[:, None]
    v = tl.load(src.to(tl.pointer_type(tl.int32)) + row[None, :].to(tl.int64) * sw + kc[:, None], mask=m)
    tl.store(dst.to(tl.pointer_type(tl.int32)) + c.to(tl.int64) * (NKC * 128) + kc[:, None] * 128 + t[None, :], v,
             mask=m)


def pack_pair(s0, s1, rows0=None):
    """(packed s0[:rows0], packed s1): plain [R, K/32] uint8 planes (row stride may exceed K/32) -> [R/128, K*4]."""
    R0 = s0.shape[0] if rows0 is None else rows0
    R1, S = s1.shape
    assert s0.shape[1] == S and S % 4 == 0 and R0 % 128 == 0 and R1 % 128 == 0
    assert s0.stride(1) == 1 and s1.stride(1) == 1 and s0.stride(0) % 4 == 0 and s1.stride(0) % 4 == 0
    d0 = torch.empty((R0 // 128, S * 128), dtype=torch.uint8, device=s0.device)
    d1 = torch.empty((R1 // 128, S * 128), dtype=torch.uint8, device=s0.device)
    BKC = 32
    nkc = S // 4
    _pack2_kernel[(R0 // 128 + R1 // 128, triton.cdiv(nkc, BKC))](s0, d0, R0, s0.stride(0) // 4, s1, d1,
                                                                 s1.stride(0) // 4, nkc, BKC=BKC, num_warps=4)
    return d0, d1


def pack_one(s0, rows0=None):
    """packed s0[:rows0] (see pack_pair), one launch."""
    R0 = s0.shape[0] if rows0 is None else rows0
    S = s0.shape[1]
    assert S % 4 == 0 and R0 % 128 == 0 and s0.stride(1) == 1 and s0.stride(0) % 4 == 0
    d0 = torch.empty((R0 // 128, S * 128), dtype=torch.uint8, device=s0.device)
    BKC = 32
    nkc = S // 4
    _pack2_kernel[(R0 // 128, triton.cdiv(nkc, BKC))](s0, d0, R0, s0.stride(0) // 4, s0, d0, s0.stride(0) // 4, nkc,
                                                      BKC=BKC, num_warps=4)
    return d0


def supported(a, b, W, cluster=None):
    cl = _CLUSTER if cluster is None else cluster
    P, K = a.shape
    G, N, Kb = b.shape
    tile = 256 * cl
    return (a.dtype == b.dtype == torch.float8_e4m3fn and Kb == K and a.stride(1) == 1 and b.is_contiguous()
            and W % tile == 0 and N % tile == 0 and K % 512 == 0 and K >= 1024 and G * W <= P)


_CLUSTER = int(os.environ.get("PRIMUS_OSS_MOE_MX8_GG_CLUSTER", "2"))
_GROUP_M = int(os.environ.get("PRIMUS_OSS_MOE_MX8_GG_GM", "4"))
_PLANS = {}


def mx8_gg(a, b, sa, sb, poffs, W, out=None, cluster=None, group_m=None, packed=None, pb=None, kreal=None):
    """out [P, N] bf16 (rows of expert g = [poffs[g], poffs[g] + W); other rows untouched) = a @ b[g]^T.
    a [P, K] e4m3 (stride(1) == 1), b [G, N, K] e4m3, sa [P, K/32] / sb [G, N, K/32] uint8 E8M0 (plain), or
    packed = (pa [>= G W / 128, K*4], pb [G N / 128, K*4]) dsv4up-packed planes (row strides free); pb: only the
    weight plane packed. kreal: real K (<= K - 128: the last 128 k are zero padding of A and B and are skipped)."""
    cl = _CLUSTER if cluster is None else cluster
    gm = _GROUP_M if group_m is None else group_m
    P, K = a.shape
    G, N, Kb = b.shape
    assert Kb == K and a.stride(1) == 1 and b.is_contiguous()
    if out is None:
        out = torch.empty((P, N), device=a.device, dtype=torch.bfloat16)
    if packed is None:
        if pb is None:
            packed = pack_pair(sa, sb.view(G * N, K // 32), rows0=G * W)
        else:  # weight scales packed by the caller (cached per weight refresh)
            packed = (pack_one(sa, rows0=G * W), pb)
    pa, pb = packed
    assert pa.stride(1) == 1 and pb.stride(1) == 1 and pa.shape[1] == K * 4 and pb.shape == (G * N // 128, K * 4)
    skip_hi = bool(kreal is not None and kreal <= K - 128)  # the last 128 k are zero padding of A and B
    key = (P, N, K, G, W, a.stride(0), pa.stride(0), pb.stride(0), cl, gm, a.dtype, b.dtype, skip_hi)
    plan = _PLANS.get(key)
    if plan is None:
        tile = 256 * cl
        assert W % tile == 0 and N % tile == 0 and K % 512 == 0 and K >= 1024, (W, N, K, tile)
        assert G * W <= P
        grid_mn = G * (W // tile) * (N // tile)
        kw = dict(W=W, N=N, K=K, G=G, stride_am=a.stride(0), stride_sa=pa.stride(0), stride_sb=pb.stride(0),
                  GRID_MN=grid_mn, GROUP_M=gm, SKIP_HI=skip_hi, num_warps=8, waves_per_eu=2, num_ctas=cl * cl,
                  **_layouts(cl))
        plan = _PLANS[key] = ((grid_mn,), kw)
    grid, kw = plan
    mx8_gg_kernel[grid](a, b, out, pa, pb, poffs, **kw)
    return out
