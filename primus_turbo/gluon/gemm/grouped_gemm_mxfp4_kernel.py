###############################################################################
# SPDX-License-Identifier: MIT
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
###############################################################################

"""Batched (equal-size groups) MXFP4 x MXFP4 GEMM for gfx1250, on the dense Gluon kernel's pipeline
(gemm_mxfp4_kernel.py: 4x4 CTA cluster, 1024x1024 output tiles, BK512, TDM multicast loads).

For g in [0, G): C_g[M, N] = A_g[M, K] . B_g[N, K]^T, every operand addressed as base + g * <group offset>, so one
launch covers stacked operands (A_g = rows [g M, (g+1) M) of a pool), column slices of a stacked transpose (B_g =
columns [g K, (g+1) K) of W^T [N, G K]) and per-group token windows (wgrads). The C store is clipped to [CM, CN]
by the TDM descriptor, so a padded GEMM can write an unpadded destination directly.
"""

import os

import torch
import triton.experimental.gluon.language as gl
from triton.experimental import gluon
from triton.experimental.gluon.language.amd.cdna5 import tdm

from primus_turbo.gluon.gemm.gemm_fp8blk_kernel import _get_xcd_swizzled_pids
from primus_turbo.gluon.gemm.gemm_mxfp4_kernel import (
    TILE,
    _mxfp4_consume_tile_split_slots,
    _mxfp4_five_stage_consume_and_refill,
    _mxfp4_issue_data_refill,
    _mxfp4_issue_scale_refill,
    _store_tile,
    build_layouts,
)


@gluon.jit
def mxfp4_ggemm_kernel(a_ptr, b_ptr, c_ptr, a_scale_ptr, b_scale_ptr, M, N, K, CM, CN, stride_am, stride_bn,
                       stride_cm, stride_as, stride_bs, a_g, b_g, c_g, as_g, bs_g, GRID_MN: gl.constexpr,
                       MT: gl.constexpr, SHARED_LAYOUT_A: gl.constexpr, SHARED_LAYOUT_B: gl.constexpr,
                       SHARED_SCALE_A: gl.constexpr, SHARED_SCALE_B: gl.constexpr, WMMA_LAYOUT: gl.constexpr,
                       ACCUM: gl.constexpr, GROUP_M: gl.constexpr = 4):
    gl.static_assert(gl.num_ctas() == 16)
    # the tile grid of the G stacked C_g: rows G*M, the group is the 1024-row tile's block of MT tiles
    pid_mg, pid_n = _get_xcd_swizzled_pids(M * (GRID_MN // (MT * (N // 1024))), N, 1024, 1024, GRID_MN, 8, GROUP_M)
    g = (pid_mg // MT).to(gl.int64)
    pid_m = pid_mg % MT
    wmma_packed: gl.constexpr = gl.amd.AMDWMMALayout(3, WMMA_LAYOUT.transposed, WMMA_LAYOUT.warp_bases,
                                                     WMMA_LAYOUT.reg_bases, [32, 16, 64], WMMA_LAYOUT.cga_layout)
    dot_a: gl.constexpr = gl.DotOperandLayout(0, wmma_packed, 16)
    dot_b: gl.constexpr = gl.DotOperandLayout(1, wmma_packed, 16)
    scale_a_layout: gl.constexpr = gl.amd.cdna5.get_wmma_scale_layout(dot_a, [1024, 4])
    scale_b_layout: gl.constexpr = gl.amd.cdna5.get_wmma_scale_layout(dot_b, [1024, 4])
    a_buf = gl.allocate_shared_memory(a_ptr.type.element_ty, [2, 1024, 256], SHARED_LAYOUT_A)
    b_buf = gl.allocate_shared_memory(b_ptr.type.element_ty, [2, 1024, 256], SHARED_LAYOUT_B)
    as_buf = gl.allocate_shared_memory(a_scale_ptr.type.element_ty, [3, 8, 2048], SHARED_SCALE_A)
    bs_buf = gl.allocate_shared_memory(b_scale_ptr.type.element_ty, [3, 8, 2048], SHARED_SCALE_B)
    a_desc = tdm.make_tensor_descriptor(base=a_ptr + g * a_g + pid_m.to(gl.int64) * 1024 * stride_am,
                                        shape=(M, K // 2), strides=(stride_am, 1), block_shape=(1024, 256),
                                        layout=SHARED_LAYOUT_A)
    b_desc = tdm.make_tensor_descriptor(base=b_ptr + g * b_g + pid_n.to(gl.int64) * 1024 * stride_bn,
                                        shape=(N, K // 2), strides=(stride_bn, 1), block_shape=(1024, 256),
                                        layout=SHARED_LAYOUT_B)
    as_desc = tdm.make_tensor_descriptor(base=a_scale_ptr + g * as_g + pid_m.to(gl.int64) * 8 * stride_as,
                                         shape=(M // 128, K // 32 * 128), strides=(stride_as, 1),
                                         block_shape=(8, 2048), layout=SHARED_SCALE_A)
    bs_desc = tdm.make_tensor_descriptor(base=b_scale_ptr + g * bs_g + pid_n.to(gl.int64) * 8 * stride_bs,
                                         shape=(N // 128, K // 32 * 128), strides=(stride_bs, 1),
                                         block_shape=(8, 2048), layout=SHARED_SCALE_B)
    a_desc, b_desc = _mxfp4_issue_data_refill(a_desc, b_desc, a_buf, b_buf, 0)
    as_desc, bs_desc = _mxfp4_issue_scale_refill(as_desc, bs_desc, as_buf, bs_buf, 0)
    a_desc, b_desc = _mxfp4_issue_data_refill(a_desc, b_desc, a_buf, b_buf, 1)
    as_desc, bs_desc = _mxfp4_issue_scale_refill(as_desc, bs_desc, as_buf, bs_buf, 1)
    as_desc, bs_desc = _mxfp4_issue_scale_refill(as_desc, bs_desc, as_buf, bs_buf, 2)
    acc = gl.zeros((1024, 1024), dtype=gl.float32, layout=WMMA_LAYOUT)
    iter_max = gl.cdiv(K, 512)
    gl.assume(iter_max >= 4)
    gl.assume(iter_max % 2 == 0)
    for _ in range(0, (iter_max - 4) // 6):
        for offset in gl.static_range(6):
            a_desc, b_desc, as_desc, bs_desc, acc = _mxfp4_five_stage_consume_and_refill(
                a_buf, b_buf, as_buf, bs_buf, offset % 2, offset % 3, a_desc, b_desc, as_desc, bs_desc, acc, dot_a,
                dot_b, scale_a_layout, scale_b_layout, True)
    for tile_idx in range((iter_max - 4) // 6 * 6, iter_max - 4):
        a_desc, b_desc, as_desc, bs_desc, acc = _mxfp4_five_stage_consume_and_refill(
            a_buf, b_buf, as_buf, bs_buf, tile_idx % 2, tile_idx % 3, a_desc, b_desc, as_desc, bs_desc, acc, dot_a,
            dot_b, scale_a_layout, scale_b_layout, True)
    residual_tile = iter_max - 4
    residual_scale0 = residual_tile % 3
    residual_scale1 = (residual_tile + 1) % 3
    a_desc, b_desc, as_desc, bs_desc, acc = _mxfp4_five_stage_consume_and_refill(
        a_buf, b_buf, as_buf, bs_buf, 0, residual_scale0, a_desc, b_desc, as_desc, bs_desc, acc, dot_a, dot_b,
        scale_a_layout, scale_b_layout, True)
    a_desc, b_desc, as_desc, bs_desc, acc = _mxfp4_five_stage_consume_and_refill(
        a_buf, b_buf, as_buf, bs_buf, 1, residual_scale1, a_desc, b_desc, as_desc, bs_desc, acc, dot_a, dot_b,
        scale_a_layout, scale_b_layout, False)
    tdm.async_wait(2)
    acc = _mxfp4_consume_tile_split_slots(a_buf, b_buf, as_buf, bs_buf, 0, (iter_max - 2) % 3, acc, dot_a, dot_b,
                                          scale_a_layout, scale_b_layout)
    tdm.async_wait(0)
    acc = _mxfp4_consume_tile_split_slots(a_buf, b_buf, as_buf, bs_buf, 1, (iter_max - 1) % 3, acc, dot_a, dot_b,
                                          scale_a_layout, scale_b_layout)
    gl.amd.cdna5.cluster.arrive()
    gl.amd.cdna5.cluster.wait()
    a_buf._keep_alive()
    b_buf._keep_alive()
    as_buf._keep_alive()
    bs_buf._keep_alive()
    _store_tile(c_ptr + g * c_g, pid_m, pid_n, stride_cm, CM, CN, acc, WMMA_LAYOUT, ACCUM)


def _u8(t):
    return t if t.dtype == torch.uint8 else t.view(torch.uint8)


# PRIMUS_TURBO_MXFP4_GG_PERSIST=1: the bf16-output, unclipped passes (fwd / dgrad) run the persistent variant
# (grouped_gemm_mxfp4_persist: next tile's loads issued before the C stores, C stored from registers; bit-identical)
_PERSIST = os.environ.get("PRIMUS_TURBO_MXFP4_GG_PERSIST", "0") == "1"
_NCU = {}


def _nclusters(dev):
    n = _NCU.get(dev.index)
    if n is None:
        n = _NCU[dev.index] = torch.cuda.get_device_properties(dev).multi_processor_count // 16
    return n


def mxfp4_ggemm(a, b, a_s, b_s, G, M, N, K, c, *, stride_am, stride_bn, stride_as, stride_bs, a_g, b_g, as_g, bs_g,
                c_g, stride_cm, CM=None, CN=None, accumulate=False, group_m=4, wpe=2):
    """G GEMMs C_g[:CM, :CN] (+)= (A_g . B_g^T)[:CM, :CN], A_g [M, K], B_g [N, K] packed e2m1 (K/2 bytes per row,
    K-contiguous), scales in the pack_scale layout ([rows/128, K/32*128] per group, row stride stride_as / bs).
    Group offsets a_g / b_g (bytes), as_g / bs_g (scale bytes), c_g (C elements). M, N % 1024, K % 1024, K >= 2048."""
    assert M % TILE == 0 and N % TILE == 0 and K % 1024 == 0 and K >= 2048, (M, N, K)
    CM = M if CM is None else CM
    CN = N if CN is None else CN
    grid = G * (M // TILE) * (N // TILE)
    if _PERSIST and c.dtype == torch.bfloat16 and not accumulate and CM == M and CN == N:
        from primus_turbo.gluon.gemm.grouped_gemm_mxfp4_persist import mxfp4_ggemm_persist_kernel

        ncl = min(grid, _nclusters(c.device))
        mxfp4_ggemm_persist_kernel[(ncl,)](
            _u8(a), _u8(b), c, _u8(a_s), _u8(b_s), M, N, CM, CN, stride_am, stride_bn, stride_cm, stride_as, stride_bs,
            a_g, b_g, c_g, as_g, bs_g, grid, M // TILE, N // TILE, KITER=K // 512, NCL=ncl, ACCUM=False, MASK=False,
            EPI=3, GROUP_M=group_m, CMOD=".cs", num_warps=8, waves_per_eu=wpe, num_ctas=16, **build_layouts())
        return c
    mxfp4_ggemm_kernel[(grid,)](
        _u8(a), _u8(b), c, _u8(a_s), _u8(b_s), M, N, K, CM, CN, stride_am, stride_bn, stride_cm, stride_as,
        stride_bs, a_g, b_g, c_g, as_g, bs_g, GRID_MN=grid, MT=M // TILE, ACCUM=bool(accumulate), GROUP_M=group_m,
        num_warps=8, waves_per_eu=wpe, num_ctas=16, **build_layouts())
    return c


def ggemm_rows(aq, a_s, wq, w_s, G, out=None, out_dtype=torch.bfloat16):
    """Forward-style grouped GEMM: A = pool [G*M, K] (rows grouped by expert), W = stacked [G*N, K] (expert g's rows
    [g N, (g+1) N)) -> out [G*M, N]."""
    GM, Kh = aq.shape
    K = Kh * 2
    N = wq.shape[0] // G
    M = GM // G
    if out is None:
        out = torch.empty((GM, N), dtype=out_dtype, device=aq.device)
    sa, sb = a_s.shape[1], w_s.shape[1]
    return mxfp4_ggemm(aq, wq, a_s, w_s, G, M, N, K, out, stride_am=Kh, stride_bn=Kh, stride_as=sa, stride_bs=sb,
                       a_g=M * Kh, b_g=N * Kh, as_g=(M // 128) * sa, bs_g=(N // 128) * sb, c_g=M * N, stride_cm=N)


def ggemm_rows_tw(aq, a_s, wtq, wt_s, G, out=None, out_dtype=torch.bfloat16):
    """dgrad-style grouped GEMM: A = pool [G*M, K]; W^T stacked transpose [N, G*K] (expert g = columns
    [g K, (g+1) K)) -> out [G*M, N]."""
    GM, Kh = aq.shape
    K = Kh * 2
    N = wtq.shape[0]
    M = GM // G
    assert wtq.shape[1] == G * Kh
    if out is None:
        out = torch.empty((GM, N), dtype=out_dtype, device=aq.device)
    sa, sb = a_s.shape[1], wt_s.shape[1]
    return mxfp4_ggemm(aq, wtq, a_s, wt_s, G, M, N, K, out, stride_am=Kh, stride_bn=G * Kh, stride_as=sa,
                       stride_bs=sb, a_g=M * Kh, b_g=Kh, as_g=(M // 128) * sa, bs_g=K * 4, c_g=M * N, stride_cm=N)


def ggemm_wgrad(lt, lt_s, rt, rt_s, G, out, CM, CN, stride_cm, c_g, accumulate):
    """wgrad: lt [N, G*T/2] / rt [Kw, G*T/2] transposed pools (expert g = token columns [g T, (g+1) T)) ->
    out_g[:CM, :CN] (+)= lt_g . rt_g^T, out_g at out + g * c_g (elements), row stride stride_cm."""
    N, GTh = lt.shape
    Kw = rt.shape[0]
    Th = GTh // G
    T = Th * 2
    sl, sr = lt_s.shape[1], rt_s.shape[1]
    return mxfp4_ggemm(lt, rt, lt_s, rt_s, G, N, Kw, T, out, stride_am=GTh, stride_bn=GTh, stride_as=sl,
                       stride_bs=sr, a_g=Th, b_g=Th, as_g=T * 4, bs_g=T * 4, c_g=c_g, stride_cm=stride_cm, CM=CM, CN=CN,
                       accumulate=accumulate)
