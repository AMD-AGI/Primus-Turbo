###############################################################################
# SPDX-License-Identifier: MIT
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
###############################################################################

"""MXFP4 x MXFP4 dense GEMM for gfx1250 (Gluon, wave32, wmma_scaled e2m1 x e2m1).

C[M,N] = (A[M,K] e2m1 * sA) @ (B[N,K] e2m1 * sB)^T      NT: both operands K-contiguous, two e2m1 per byte
(low nibble = even element), one E8M0 scale per 32 K-elements in the packed layout of
upstream mxfp_gemm_cdna5.pack_scale (= dsv4up's packed layout, gemm_fp8blk_utils / quant_mxfp8_dual_kernel):
    packed[r // 128, (k32 // 4) * 512 + (r % 32) * 16 + ((r % 128) // 32) * 4 + k32 % 4]

Kernel = upstream Triton third_party/amd/python/examples/gluon/gemm_warp_pipeline_cdna5.py (main 83c92283)
mxfp4_gemm_warp_pipeline: 4x4 CTA cluster (1024x1024 output tile, 256x256 per CTA), 8 waves, BK512 (256 packed
bytes), TDM multicast loads, five-stage warp pipeline. Changes: int64 operand bases and an optional beta = 1
epilogue (ACCUM: the old C tile is read through TDM into the staging LDS, loaded in the accumulator layout and added
in fp32 before the store) so the wgrad can accumulate straight into main_grad.

Shapes: M, N % 1024 == 0, K % 1024 == 0, K >= 2048 (shape_supported). Requires Triton >= 3.9 (gluon cdna5).
"""

import os

import torch
import triton.experimental.gluon.language as gl
from triton._C.libtriton.gluon_ir import make_cga_layout
from triton.experimental import gluon
from triton.experimental.gluon.language.amd.cdna5 import tdm

from primus_turbo.gluon.gemm.gemm_fp8blk_kernel import _get_xcd_swizzled_pids

TILE = 1024  # cluster output tile edge (4 x 256)


@gluon.jit
def _mxfp4_load_scale(scale_buffer, slot, start_k: gl.constexpr, LAYOUT: gl.constexpr):
    scale_slice = scale_buffer.index(slot).reshape((8, 4, 32, 4, 4)).permute((0, 3, 2, 1, 4)).reshape((1024, 16))
    return scale_slice.slice(0, 1024, 0).slice(start_k, 4, 1).load(layout=LAYOUT)


@gluon.jit
def _mxfp4_issue_data_refill(a_desc, b_desc, a_buf, b_buf, slot):
    tdm.async_load_fused([(a_desc, a_buf.index(slot), 3), (b_desc, b_buf.index(slot), 12)])
    a_desc = tdm.update_tensor_descriptor(a_desc, add_offsets=[0, 256])
    b_desc = tdm.update_tensor_descriptor(b_desc, add_offsets=[0, 256])
    return (a_desc, b_desc)


@gluon.jit
def _mxfp4_issue_scale_refill(as_desc, bs_desc, as_buf, bs_buf, slot):
    tdm.async_load_fused([(as_desc, as_buf.index(slot), 3), (bs_desc, bs_buf.index(slot), 12)])
    as_desc = tdm.update_tensor_descriptor(as_desc, add_offsets=[0, 2048])
    bs_desc = tdm.update_tensor_descriptor(bs_desc, add_offsets=[0, 2048])
    return (as_desc, bs_desc)


@gluon.jit
def _mxfp4_consume_k256_split_slots(a_buf, b_buf, as_buf, bs_buf, data_slot, scale_slot, acc,
                                    START_K_PACKED: gl.constexpr, START_SCALE_K: gl.constexpr, DOT_A: gl.constexpr,
                                    DOT_B: gl.constexpr, SCALE_A_LAYOUT: gl.constexpr, SCALE_B_LAYOUT: gl.constexpr):
    with gl.amd.warp_pipeline_stage("mxfp4_u2_tail_load"):
        a0 = a_buf.index(data_slot).slice(0, 1024, 0).slice(START_K_PACKED, 64, 1).load(layout=DOT_A)
        b0 = b_buf.index(data_slot).slice(0, 1024, 0).slice(START_K_PACKED, 64, 1).permute([1, 0]).load(layout=DOT_B)
        as0 = _mxfp4_load_scale(as_buf, scale_slot, START_SCALE_K, SCALE_A_LAYOUT)
        bs0 = _mxfp4_load_scale(bs_buf, scale_slot, START_SCALE_K, SCALE_B_LAYOUT)
        a1 = a_buf.index(data_slot).slice(0, 1024, 0).slice(START_K_PACKED + 64, 64, 1).load(layout=DOT_A)
        b1 = (
            b_buf.index(data_slot).slice(0, 1024, 0).slice(START_K_PACKED + 64, 64, 1).permute([1, 0]).load(layout=DOT_B)
        )
        as1 = _mxfp4_load_scale(as_buf, scale_slot, START_SCALE_K + 4, SCALE_A_LAYOUT)
        bs1 = _mxfp4_load_scale(bs_buf, scale_slot, START_SCALE_K + 4, SCALE_B_LAYOUT)
    with gl.amd.warp_pipeline_stage("mxfp4_u2_tail_compute"):
        acc = gl.amd.cdna5.wmma_scaled(a0, as0, "e2m1", b0, bs0, "e2m1", acc)
        acc = gl.amd.cdna5.wmma_scaled(a1, as1, "e2m1", b1, bs1, "e2m1", acc)
    return acc


@gluon.jit
def _mxfp4_consume_tile_split_slots(a_buf, b_buf, as_buf, bs_buf, data_slot, scale_slot, acc, DOT_A: gl.constexpr,
                                    DOT_B: gl.constexpr, SCALE_A_LAYOUT: gl.constexpr, SCALE_B_LAYOUT: gl.constexpr):
    acc = _mxfp4_consume_k256_split_slots(a_buf, b_buf, as_buf, bs_buf, data_slot, scale_slot, acc, 0, 0, DOT_A, DOT_B,
                                          SCALE_A_LAYOUT, SCALE_B_LAYOUT)
    return _mxfp4_consume_k256_split_slots(a_buf, b_buf, as_buf, bs_buf, data_slot, scale_slot, acc, 128, 8, DOT_A,
                                           DOT_B, SCALE_A_LAYOUT, SCALE_B_LAYOUT)


@gluon.jit
def _mxfp4_five_stage_consume_and_refill(a_buf, b_buf, as_buf, bs_buf, data_slot, scale_slot, a_desc, b_desc, as_desc,
                                         bs_desc, acc, DOT_A: gl.constexpr, DOT_B: gl.constexpr,
                                         SCALE_A_LAYOUT: gl.constexpr, SCALE_B_LAYOUT: gl.constexpr,
                                         REFILL_SCALE: gl.constexpr):
    tdm.async_wait(3)
    with gl.amd.warp_pipeline_stage("mxfp4_five_stage0_load_low", phase_gap=1):
        a0 = a_buf.index(data_slot).slice(0, 1024, 0).slice(0, 64, 1).load(layout=DOT_A)
        as0 = _mxfp4_load_scale(as_buf, scale_slot, 0, SCALE_A_LAYOUT)
        bs0 = _mxfp4_load_scale(bs_buf, scale_slot, 0, SCALE_B_LAYOUT)
        a1 = a_buf.index(data_slot).slice(0, 1024, 0).slice(64, 64, 1).load(layout=DOT_A)
        as1 = _mxfp4_load_scale(as_buf, scale_slot, 4, SCALE_A_LAYOUT)
        bs1 = _mxfp4_load_scale(bs_buf, scale_slot, 4, SCALE_B_LAYOUT)
        b0 = b_buf.index(data_slot).slice(0, 1024, 0).slice(0, 64, 1).permute([1, 0]).load(layout=DOT_B)
        b1 = b_buf.index(data_slot).slice(0, 1024, 0).slice(64, 64, 1).permute([1, 0]).load(layout=DOT_B)
    with gl.amd.warp_pipeline_stage("mxfp4_five_stage1_compute_low"):
        acc = gl.amd.cdna5.wmma_scaled(a0, as0, "e2m1", b0, bs0, "e2m1", acc)
        acc = gl.amd.cdna5.wmma_scaled(a1, as1, "e2m1", b1, bs1, "e2m1", acc)
    with gl.amd.warp_pipeline_stage("mxfp4_five_stage2_load_high_advance"):
        a2 = a_buf.index(data_slot).slice(0, 1024, 0).slice(128, 64, 1).load(layout=DOT_A)
        b2 = b_buf.index(data_slot).slice(0, 1024, 0).slice(128, 64, 1).permute([1, 0]).load(layout=DOT_B)
        as2 = _mxfp4_load_scale(as_buf, scale_slot, 8, SCALE_A_LAYOUT)
        bs2 = _mxfp4_load_scale(bs_buf, scale_slot, 8, SCALE_B_LAYOUT)
        a3 = a_buf.index(data_slot).slice(0, 1024, 0).slice(192, 64, 1).load(layout=DOT_A)
        b3 = b_buf.index(data_slot).slice(0, 1024, 0).slice(192, 64, 1).permute([1, 0]).load(layout=DOT_B)
        as3 = _mxfp4_load_scale(as_buf, scale_slot, 12, SCALE_A_LAYOUT)
        bs3 = _mxfp4_load_scale(bs_buf, scale_slot, 12, SCALE_B_LAYOUT)
        gl.amd.cdna5.cluster.arrive()
        next_a_desc = tdm.update_tensor_descriptor(a_desc, add_offsets=[0, 256])
        next_b_desc = tdm.update_tensor_descriptor(b_desc, add_offsets=[0, 256])
        next_as_desc = as_desc
        next_bs_desc = bs_desc
        if REFILL_SCALE:
            next_as_desc = tdm.update_tensor_descriptor(as_desc, add_offsets=[0, 2048])
            next_bs_desc = tdm.update_tensor_descriptor(bs_desc, add_offsets=[0, 2048])
    with gl.amd.warp_pipeline_stage("mxfp4_five_stage3_compute_high"):
        acc = gl.amd.cdna5.wmma_scaled(a2, as2, "e2m1", b2, bs2, "e2m1", acc)
        acc = gl.amd.cdna5.wmma_scaled(a3, as3, "e2m1", b3, bs3, "e2m1", acc)
    with gl.amd.warp_pipeline_stage("mxfp4_five_stage4_wait_refill"):
        gl.amd.cdna5.cluster.wait()
        tdm.async_load_fused([(a_desc, a_buf.index(data_slot), 3), (b_desc, b_buf.index(data_slot), 12)])
        if REFILL_SCALE:
            tdm.async_load_fused([(as_desc, as_buf.index(scale_slot), 3), (bs_desc, bs_buf.index(scale_slot), 12)])
    return (next_a_desc, next_b_desc, next_as_desc, next_bs_desc, acc)


@gluon.jit
def _store_tile(c_ptr, pid_m, pid_n, stride_cm, M, N, acc, STORE_LAYOUT: gl.constexpr, ACCUM: gl.constexpr):
    # upstream _tdm_store_full_tile (1024x1024 cluster tile, each CTA its 256x256 part) + optional beta = 1 read-add
    c_shared_layout: gl.constexpr = gl.PaddedSharedLayout.with_identity_for(
        [[256, 8]], [1024, 1024], [1, 0], STORE_LAYOUT.cga_layout
    )
    c_shared = gl.allocate_shared_memory(c_ptr.type.element_ty, [1024, 1024], c_shared_layout)
    c_desc = tdm.make_tensor_descriptor(
        base=c_ptr, shape=(M, N), strides=(stride_cm, 1), block_shape=(1024, 1024), layout=c_shared_layout
    )
    if ACCUM:
        gl.barrier()
        tdm.async_load(c_desc, [pid_m * 1024, pid_n * 1024], c_shared)
        tdm.async_wait(0)
        gl.barrier()
        old = c_shared.load(layout=STORE_LAYOUT)
        gl.barrier()
        acc = acc + old.to(gl.float32)
    c_shared.store(acc.to(c_ptr.type.element_ty))
    tdm.async_store(c_desc, [pid_m * 1024, pid_n * 1024], c_shared)
    tdm.async_wait(0)


@gluon.jit
def mxfp4_gemm_kernel(a_ptr, b_ptr, c_ptr, a_scale_ptr, b_scale_ptr, M, N, K, stride_am, stride_bn, stride_cm,
                      stride_scale, GRID_MN: gl.constexpr, SHARED_LAYOUT_A: gl.constexpr,
                      SHARED_LAYOUT_B: gl.constexpr, SHARED_SCALE_A: gl.constexpr, SHARED_SCALE_B: gl.constexpr,
                      WMMA_LAYOUT: gl.constexpr, ACCUM: gl.constexpr, GROUP_M: gl.constexpr = 4):
    gl.static_assert(gl.num_ctas() == 16)
    pid_m, pid_n = _get_xcd_swizzled_pids(M, N, 1024, 1024, GRID_MN, 8, GROUP_M)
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
    a_desc = tdm.make_tensor_descriptor(base=a_ptr + pid_m.to(gl.int64) * 1024 * stride_am, shape=(M, K // 2),
                                        strides=(stride_am, 1), block_shape=(1024, 256), layout=SHARED_LAYOUT_A)
    b_desc = tdm.make_tensor_descriptor(base=b_ptr + pid_n.to(gl.int64) * 1024 * stride_bn, shape=(N, K // 2),
                                        strides=(stride_bn, 1), block_shape=(1024, 256), layout=SHARED_LAYOUT_B)
    as_desc = tdm.make_tensor_descriptor(base=a_scale_ptr + pid_m.to(gl.int64) * 8 * stride_scale,
                                         shape=(M // 128, K // 32 * 128), strides=(stride_scale, 1),
                                         block_shape=(8, 2048), layout=SHARED_SCALE_A)
    bs_desc = tdm.make_tensor_descriptor(base=b_scale_ptr + pid_n.to(gl.int64) * 8 * stride_scale,
                                         shape=(N // 128, K // 32 * 128), strides=(stride_scale, 1),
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
    _store_tile(c_ptr, pid_m, pid_n, stride_cm, M, N, acc, WMMA_LAYOUT, ACCUM)


def shape_supported(M, N, K) -> bool:
    return M > 0 and N > 0 and M % TILE == 0 and N % TILE == 0 and K >= 2048 and K % 1024 == 0


_LAYOUTS = None


def build_layouts():
    """upstream make_mxfp4_case layouts (4x4 cluster, 256x256 CTA tiles, BK512)."""
    global _LAYOUTS
    if _LAYOUTS is not None:
        return _LAYOUTS
    cga = make_cga_layout([4, 4], [4, 4], [0, 1])
    local_a = gl.PaddedSharedLayout.with_identity_for([[256, 16]], [1024, 256], [1, 0])
    local_b = gl.PaddedSharedLayout.with_identity_for([[256, 16]], [1024, 256], [1, 0])
    _, _, local_wmma = gl.amd.cdna5.make_partitioned_dot_layouts(
        1024, 1024, local_a, local_b, 8, [32, 16, 128], a_transposed=False, b_transposed=True, slice_m=256,
        slice_n=256)
    wmma = gl.amd.AMDWMMALayout(3, local_wmma.transposed, local_wmma.warp_bases, local_wmma.reg_bases,
                                local_wmma.instr_shape, cga)
    dot_a = gl.DotOperandLayout(0, wmma, 16)
    dot_b = gl.DotOperandLayout(1, wmma, 16)
    cga_a = dot_a.cga_layout
    cga_b = tuple(tuple([basis[1], basis[0]]) for basis in dot_b.cga_layout)
    padded_a = gl.PaddedSharedLayout.with_identity_for([[256, 16]], [1024, 256], [1, 0], cga_a)
    padded_b = gl.PaddedSharedLayout.with_identity_for([[256, 16]], [1024, 256], [1, 0], cga_b)
    shared_a, shared_b, _ = gl.amd.cdna5.make_partitioned_dot_layouts(
        256, 256, padded_a, padded_b, 8, [32, 16, 128], a_transposed=False, b_transposed=True, slice_m=256,
        slice_n=256)
    shared_as = gl.PaddedSharedLayout.with_identity_for([[256, 8]], [8, 2048], [1, 0], cga_a)
    shared_bs = gl.PaddedSharedLayout.with_identity_for([[256, 8]], [8, 2048], [1, 0], cga_b)
    _LAYOUTS = dict(SHARED_LAYOUT_A=shared_a, SHARED_LAYOUT_B=shared_b, SHARED_SCALE_A=shared_as,
                    SHARED_SCALE_B=shared_bs, WMMA_LAYOUT=wmma)
    return _LAYOUTS


_GROUP_M = os.environ.get("PRIMUS_TURBO_MXFP4_GROUP_M", "auto")


def _group_m(N, K):
    """L2 grouping of the 1024x1024 tiles: 1 (row-major) for the narrow-N, short-K GEMMs (measured 3-6 us faster on
    32768x4096x{4096,6144,14336}), else 4. PRIMUS_TURBO_MXFP4_GROUP_M=<int> forces one value."""
    if _GROUP_M != "auto":
        return int(_GROUP_M)
    return 1 if (N <= 4096 and K <= 14336) else 4


def mxfp4_gemm(a, b, a_packed, b_packed, out=None, out_dtype=torch.bfloat16, accumulate=False, group_m=None, wpe=2):
    """C[M,N] = A[M,K] . B[N,K]^T. a [M, K/2] / b [N, K/2]: packed e2m1 bytes (uint8 or float4_e2m1fn_x2), K-contiguous;
    *_packed: E8M0 scales [rows/128, K/32*128] uint8 in the pack_scale layout. accumulate: out += A.B^T (fp32 add,
    one rounding into out's dtype)."""
    M, Kh = a.shape
    N = b.shape[0]
    K = Kh * 2
    assert shape_supported(M, N, K), (M, N, K)
    assert b.shape[1] == Kh and a.stride(1) == 1 and b.stride(1) == 1
    assert a_packed.shape == (M // 128, K * 4) and b_packed.shape == (N // 128, K * 4), (a_packed.shape, b_packed.shape)
    assert a_packed.is_contiguous() and b_packed.is_contiguous()
    if a.dtype != torch.uint8:
        a = a.view(torch.uint8)
    if b.dtype != torch.uint8:
        b = b.view(torch.uint8)
    if out is None:
        assert not accumulate
        out = torch.empty((M, N), dtype=out_dtype, device=a.device)
    assert tuple(out.shape) == (M, N) and out.stride(1) == 1
    grid_mn = (M // TILE) * (N // TILE)
    mxfp4_gemm_kernel[(grid_mn,)](
        a, b, out, a_packed, b_packed, M, N, K, a.stride(0), b.stride(0), out.stride(0), K // 32 * 128,
        GRID_MN=grid_mn, ACCUM=bool(accumulate), GROUP_M=_group_m(N, K) if group_m is None else group_m, num_warps=8,
        waves_per_eu=wpe, num_ctas=16,
        **build_layouts())
    return out
