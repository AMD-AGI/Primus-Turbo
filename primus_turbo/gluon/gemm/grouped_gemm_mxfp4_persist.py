###############################################################################
# SPDX-License-Identifier: MIT
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
###############################################################################

"""Persistent variant of the grouped MXFP4 GEMM (grouped_gemm_mxfp4_kernel.mxfp4_ggemm_kernel), PRIMUS_TURBO_MXFP4_GG_PERSIST=1.

Same per-tile main loop (identical wmma_scaled sequence -> bit-identical C), but each 4x4 cluster loops over output
tiles (K iterations unrolled: K is constexpr) and the C tile is written straight from the accumulator registers with
global stores instead of the LDS staging + TDM store: the stores are fire-and-forget, so they drain while the
cluster already streams the next tile's operands (no LDS for C -> the A/B/scale buffers keep the whole LDS).
The next tile's prologue loads are issued before the C stores of the current tile (they overlap). C goes through a
16 KB LDS-scratch layout conversion (fits next to the operand buffers) into row-coalesced 16 B / lane global stores
(nontemporal). EPI: 3 = that store (production), 1 = direct store from the WMMA layout (32 B row pieces, slow),
2 = no store / 4 = conversion only (timing).
"""

import triton.experimental.gluon.language as gl
from triton._C.libtriton.gluon_ir import make_cga_layout
from triton.experimental import gluon
from triton.experimental.gluon.language.amd.cdna5 import tdm

from primus_turbo.gluon.gemm.gemm_fp8blk_kernel import _chiplet_transform
from primus_turbo.gluon.gemm.gemm_mxfp4_kernel import (
    _mxfp4_consume_tile_split_slots,
    _mxfp4_five_stage_consume_and_refill,
    _mxfp4_issue_data_refill,
    _mxfp4_issue_scale_refill,
    _store_tile,
)


@gluon.jit
def _tile_coords(t, NTILES, MT, NT, GROUP_M: gl.constexpr):
    pid = _chiplet_transform(t, NTILES, 8)
    num_pid_m = NTILES // NT
    num_pid_in_group = GROUP_M * NT
    group_id = pid // num_pid_in_group
    first_pid_m = group_id * GROUP_M
    group_size_m = min(num_pid_m - first_pid_m, GROUP_M)
    pid_mg = first_pid_m + pid % num_pid_in_group % group_size_m
    pid_n = pid % num_pid_in_group // group_size_m
    return pid_mg // MT, pid_mg % MT, pid_n


@gluon.jit
def _direct_store(c_ptr, pid_m, pid_n, stride_cm: gl.constexpr, CM, CN, acc, LAYOUT: gl.constexpr,
                  ACCUM: gl.constexpr, MASK: gl.constexpr, CMOD: gl.constexpr = ""):
    rows = gl.arange(0, 1024, layout=gl.SliceLayout(1, LAYOUT))
    cols = gl.arange(0, 1024, layout=gl.SliceLayout(0, LAYOUT))
    base = c_ptr + (pid_m * 1024).to(gl.int64) * stride_cm + pid_n * 1024
    offs = rows[:, None] * stride_cm + cols[None, :]
    if MASK:
        m = (rows < CM - pid_m * 1024)[:, None] & (cols < CN - pid_n * 1024)[None, :]
        if ACCUM:
            acc = acc + gl.load(base + offs, mask=m).to(gl.float32)
        gl.store(base + offs, acc.to(c_ptr.type.element_ty), mask=m, cache_modifier=CMOD)
    else:
        if ACCUM:
            acc = acc + gl.load(base + offs).to(gl.float32)
        gl.store(base + offs, acc.to(c_ptr.type.element_ty), cache_modifier=CMOD)


@gluon.jit
def _tile_prologue(t, a_ptr, b_ptr, a_scale_ptr, b_scale_ptr, M, N, K, stride_am, stride_bn, stride_as, stride_bs, a_g,
                   b_g, as_g, bs_g, NTILES, MT, NT, a_buf, b_buf, as_buf, bs_buf, SHARED_LAYOUT_A: gl.constexpr,
                   SHARED_LAYOUT_B: gl.constexpr, SHARED_SCALE_A: gl.constexpr, SHARED_SCALE_B: gl.constexpr,
                   GROUP_M: gl.constexpr):
    """descriptors of tile t + the base kernel's prologue loads (data slots 0, 1, scale slots 0, 1, 2)."""
    g, pid_m, pid_n = _tile_coords(t, NTILES, MT, NT, GROUP_M)
    g = g.to(gl.int64)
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
    return g, pid_m, pid_n, a_desc, b_desc, as_desc, bs_desc


@gluon.jit
def _cvt_store(c_ptr, pid_m, pid_n, stride_cm: gl.constexpr, CM, CN, acc, ST: gl.constexpr, ACCUM: gl.constexpr,
               MASK: gl.constexpr, EPI: gl.constexpr, CMOD: gl.constexpr):
    if ACCUM:
        v = acc
    else:
        v = acc.to(c_ptr.type.element_ty)
    if EPI == 3:
        _direct_store(c_ptr, pid_m, pid_n, stride_cm, CM, CN, gl.convert_layout(v, ST), ST, ACCUM, MASK, CMOD)
    else:  # timing: conversion only
        _direct_store(c_ptr, pid_m, pid_n, stride_cm, -CM, CN, gl.convert_layout(v, ST), ST, False, True)


@gluon.jit
def _epilogue(c_ptr, g, c_g, pid_m, pid_n, stride_cm: gl.constexpr, CM, CN, acc, WMMA_LAYOUT: gl.constexpr,
              ACCUM: gl.constexpr, MASK: gl.constexpr, EPI: gl.constexpr, CMOD: gl.constexpr):
    if EPI == 1:
        _direct_store(c_ptr + g * c_g, pid_m, pid_n, stride_cm, CM, CN, acc, WMMA_LAYOUT, ACCUM, MASK, CMOD)
    elif EPI == 3 or EPI == 4:
        # row-coalesced store layouts: same warp / CTA bases as the WMMA accumulator; the conversion goes through a
        # 16 KB LDS scratch (fits next to the operand buffers)
        if True:
            # 8 consecutive columns per lane, 8 lanes cover 64 columns (128 B of bf16) of a row (fp32 C works too,
            # but measured slower than the base kernel's TDM store: the wrapper only routes bf16 C here)
            ST16: gl.constexpr = gl.DistributedLinearLayout(
                reg_bases=[[0, 1], [0, 2], [0, 4], [0, 64], [2, 0], [4, 0], [16, 0], [32, 0]],
                lane_bases=[[0, 8], [0, 16], [0, 32], [1, 0], [8, 0]],
                warp_bases=[[128, 128], [64, 0], [128, 0]],
                block_bases=[[256, 0], [512, 0], [0, 256], [0, 512]],
                shape=[1024, 1024],
            )
            _cvt_store(c_ptr + g * c_g, pid_m, pid_n, stride_cm, CM, CN, acc, ST16, ACCUM, MASK, EPI, CMOD)
    elif EPI == 2:  # timing: no store
        _direct_store(c_ptr + g * c_g, pid_m, pid_n, stride_cm, -CM, CN, acc, WMMA_LAYOUT, False, True)


@gluon.jit
def mxfp4_ggemm_persist_kernel(a_ptr, b_ptr, c_ptr, a_scale_ptr, b_scale_ptr, M, N, CM, CN, stride_am, stride_bn,
                               stride_cm: gl.constexpr, stride_as, stride_bs, a_g, b_g, c_g, as_g, bs_g, NTILES, MT, NT,
                               KITER: gl.constexpr, NCL: gl.constexpr, SHARED_LAYOUT_A: gl.constexpr,
                               SHARED_LAYOUT_B: gl.constexpr, SHARED_SCALE_A: gl.constexpr,
                               SHARED_SCALE_B: gl.constexpr, WMMA_LAYOUT: gl.constexpr, ACCUM: gl.constexpr,
                               MASK: gl.constexpr, EPI: gl.constexpr, GROUP_M: gl.constexpr = 4,
                               CMOD: gl.constexpr = ""):
    gl.static_assert(gl.num_ctas() == 16)
    gl.static_assert(KITER >= 4)
    gl.static_assert(KITER % 2 == 0)
    K = KITER * 512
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
    g, pid_m, pid_n, a_desc, b_desc, as_desc, bs_desc = _tile_prologue(
        gl.program_id(0), a_ptr, b_ptr, a_scale_ptr, b_scale_ptr, M, N, K, stride_am, stride_bn, stride_as, stride_bs,
        a_g, b_g, as_g, bs_g, NTILES, MT, NT, a_buf, b_buf, as_buf, bs_buf, SHARED_LAYOUT_A, SHARED_LAYOUT_B,
        SHARED_SCALE_A, SHARED_SCALE_B, GROUP_M)
    acc = gl.zeros((1024, 1024), dtype=gl.float32, layout=WMMA_LAYOUT)
    for t in range(gl.program_id(0), NTILES, NCL):
        for tile_idx in gl.static_range(KITER - 4):
            a_desc, b_desc, as_desc, bs_desc, acc = _mxfp4_five_stage_consume_and_refill(
                a_buf, b_buf, as_buf, bs_buf, tile_idx % 2, tile_idx % 3, a_desc, b_desc, as_desc, bs_desc, acc,
                dot_a, dot_b, scale_a_layout, scale_b_layout, True)
        a_desc, b_desc, as_desc, bs_desc, acc = _mxfp4_five_stage_consume_and_refill(
            a_buf, b_buf, as_buf, bs_buf, 0, (KITER - 4) % 3, a_desc, b_desc, as_desc, bs_desc, acc, dot_a, dot_b,
            scale_a_layout, scale_b_layout, True)
        a_desc, b_desc, as_desc, bs_desc, acc = _mxfp4_five_stage_consume_and_refill(
            a_buf, b_buf, as_buf, bs_buf, 1, (KITER - 3) % 3, a_desc, b_desc, as_desc, bs_desc, acc, dot_a, dot_b,
            scale_a_layout, scale_b_layout, False)
        tdm.async_wait(2)
        acc = _mxfp4_consume_tile_split_slots(a_buf, b_buf, as_buf, bs_buf, 0, (KITER - 2) % 3, acc, dot_a, dot_b,
                                              scale_a_layout, scale_b_layout)
        tdm.async_wait(0)
        acc = _mxfp4_consume_tile_split_slots(a_buf, b_buf, as_buf, bs_buf, 1, (KITER - 1) % 3, acc, dot_a, dot_b,
                                              scale_a_layout, scale_b_layout)
        # every CTA of the cluster is done reading the operand buffers: start the next tile's loads (clamped: the
        # last iteration re-loads its own tile, drained below) before the C stores, so they overlap
        gl.amd.cdna5.cluster.arrive()
        gl.amd.cdna5.cluster.wait()
        g2, pid_m2, pid_n2, a_desc, b_desc, as_desc, bs_desc = _tile_prologue(
            gl.minimum(t + NCL, NTILES - 1), a_ptr, b_ptr, a_scale_ptr, b_scale_ptr, M, N, K, stride_am, stride_bn,
            stride_as, stride_bs, a_g, b_g, as_g, bs_g, NTILES, MT, NT, a_buf, b_buf, as_buf, bs_buf, SHARED_LAYOUT_A,
            SHARED_LAYOUT_B, SHARED_SCALE_A, SHARED_SCALE_B, GROUP_M)
        _epilogue(c_ptr, g, c_g, pid_m, pid_n, stride_cm, CM, CN, acc, WMMA_LAYOUT, ACCUM, MASK, EPI, CMOD)
        g, pid_m, pid_n = g2, pid_m2, pid_n2
        acc = gl.zeros((1024, 1024), dtype=gl.float32, layout=WMMA_LAYOUT)
    tdm.async_wait(0)
    a_buf._keep_alive()
    b_buf._keep_alive()
    as_buf._keep_alive()
    bs_buf._keep_alive()


_LAYOUTS = {}


def build_layouts_persist(ab_int=256, s_int=256, part=True):
    """gemm_mxfp4_kernel.build_layouts with the operand / scale LDS padding intervals as parameters (the defaults give
    the same layouts)."""
    key = (ab_int, s_int, part)
    if key in _LAYOUTS:
        return _LAYOUTS[key]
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
    padded_a = gl.PaddedSharedLayout.with_identity_for([[ab_int, 16]], [1024, 256], [1, 0], cga_a)
    padded_b = gl.PaddedSharedLayout.with_identity_for([[ab_int, 16]], [1024, 256], [1, 0], cga_b)
    shared_a, shared_b, _ = gl.amd.cdna5.make_partitioned_dot_layouts(
        256, 256, padded_a, padded_b, 8, [32, 16, 128], a_transposed=False, b_transposed=True, slice_m=256,
        slice_n=256)
    shared_as = gl.PaddedSharedLayout.with_identity_for([[s_int, 8]], [8, 2048], [1, 0], cga_a)
    shared_bs = gl.PaddedSharedLayout.with_identity_for([[s_int, 8]], [8, 2048], [1, 0], cga_b)
    if not part:
        shared_a, shared_b = padded_a, padded_b
    _LAYOUTS[key] = dict(SHARED_LAYOUT_A=shared_a, SHARED_LAYOUT_B=shared_b, SHARED_SCALE_A=shared_as,
                         SHARED_SCALE_B=shared_bs, WMMA_LAYOUT=wmma)
    return _LAYOUTS[key]
