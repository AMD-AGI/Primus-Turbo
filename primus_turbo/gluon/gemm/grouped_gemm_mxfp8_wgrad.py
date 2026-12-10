###############################################################################
# SPDX-License-Identifier: MIT
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
###############################################################################

"""MXFP8 expert wgrad (grouped, per-expert token window) for gfx1250 on the dsv4up Gluon main loop.

PRIMUS_OSS_MOE_MX8_WG=1 (fused_mega_moe_fp8blk_pad, MX + WG_DIRECT) replaces the FlyDSL vk wgrad (moe_vkblk_fp8):

    out_g (+)= lhsP[:, seg_g] @ rhsP[:, seg_g]^T        seg_g = [poffs[g], poffs[g] + W)
    lhsP [OUT_M, P] / rhsP [OUT_N, P] e4m3 (token axis contiguous), sA [OUT_M, P/32] / sB [OUT_N, P/32] E8M0 (one
    byte per 32 tokens: the plain layout the MX dual quant writes)

Main loop = gemm_fp8blk_kernel (dsv4up: 256x256 CTA tile, BK256 k-steps in a 2-slot ring, 8 waves, TDM loads,
5-stage warp pipeline, wmma_scaled 16x16x128 with block-32 scales, c x c CTA cluster with TDM multicast), fully
unrolled over the W // 256 k-steps (W constexpr). The scales are TDM-loaded straight from the plain planes, SB
k-steps per load ([rows, 8 SB] boxes into a 2-slot ring; short boxes cost TDM time per row), so no repack pass.
The WMMA sequence and K order equal the vk kernel's (one 16x16x128 scaled WMMA per 128 tokens, ascending, fp32
accumulate), so C is bit-identical to moe_vkblk_fp8.

Every expert window must be exactly W tokens (forced-even routing; the caller asserts it on the device).
Epilogue: C goes straight into the unpadded bf16 main_grad [G, GSR, LDC] (WG_DIRECT semantics): the padded rows are
halves of HALFP rows holding HALF real ones (fc1: gate / up), the columns are clipped at NREAL; beta = 0 overwrites,
beta = 1 adds the old value in fp32 before the one bf16 rounding. Masked row-coalesced global stores.
"""

import os

import torch
import triton
import triton.experimental.gluon.language as gl
import triton.language as tl
from triton.experimental import gluon
from triton.experimental.gluon.language.amd.cdna5 import tdm

from primus_turbo.gluon.gemm.gemm_fp8blk_kernel import (
    _chiplet_transform,
    _consume_and_refill as _dsv_consume_and_refill,
    _consume_tail as _dsv_consume_tail,
    _mxfp8_issue_b2_parent_data,
    _mxfp8_issue_b2_parent_data_without_update,
    _mxfp8_issue_leading4_scale,
    _mxfp8_load_b2_parent,
    _store_half,
    build_layouts,
)


@gluon.jit
def _ld_scales(as_buf, bs_buf, slot, start_k: gl.constexpr, SCALE_A_LAYOUT: gl.constexpr,
               SCALE_B_LAYOUT: gl.constexpr, SCALE_B_LOAD: gl.constexpr, BLOCK_N: gl.constexpr,
               CTA_N: gl.constexpr):
    cta_n: gl.constexpr = 256
    half_n: gl.constexpr = 128
    packed_n: gl.constexpr = BLOCK_N // 2
    as_ = as_buf.index(slot).slice(start_k, 4, 1).load(layout=SCALE_A_LAYOUT)
    bs = bs_buf.index(slot).slice(start_k, 4, 1).load(layout=SCALE_B_LOAD)
    bs_grid = bs.reshape((CTA_N, cta_n, 4))
    bs_lo = gl.convert_layout(gl.amd.slice(bs_grid, [CTA_N, half_n, 4], [0, 0, 0]).reshape((packed_n, 4)),
                              SCALE_B_LAYOUT, assert_trivial=True)
    bs_hi = gl.convert_layout(gl.amd.slice(bs_grid, [CTA_N, half_n, 4], [0, half_n, 0]).reshape((packed_n, 4)),
                              SCALE_B_LAYOUT, assert_trivial=True)
    return as_, bs_lo, bs_hi


@gluon.jit
def _step(t: gl.constexpr, a_buf, b_buf, as_buf, bs_buf, a_desc, b_desc, as_desc, bs_desc, acc0, acc1,
          WAITCNT: gl.constexpr, KI: gl.constexpr, SB: gl.constexpr, NSB: gl.constexpr, DOT_A: gl.constexpr,
          DOT_B: gl.constexpr, B2_LOAD_LAYOUT: gl.constexpr, SCALE_A_LAYOUT: gl.constexpr,
          SCALE_B_LAYOUT: gl.constexpr, SCALE_B_LOAD: gl.constexpr, BLOCK_M: gl.constexpr, BLOCK_N: gl.constexpr,
          CTA_N: gl.constexpr, CLUSTERED: gl.constexpr):
    # k-step t: consume data slot t % 2 and scale slot (t // SB) % 2 (columns (t % SB) * 8 + [0, 8)); refill data
    # step t + 2 into slot t % 2, and on the first step of scale block j >= 1, scale block j + 1 into slot (j+1) % 2
    data_slot: gl.constexpr = t % 2
    scale_slot: gl.constexpr = (t // SB) % 2
    sk: gl.constexpr = (t % SB) * 8
    REFILL_D: gl.constexpr = t + 2 < KI
    REFILL_S: gl.constexpr = (t % SB == 0) and (t >= SB) and (t // SB + 1 < NSB)
    SYNC: gl.constexpr = CLUSTERED and (REFILL_D or REFILL_S)
    tdm.async_wait(WAITCNT)
    with gl.amd.warp_pipeline_stage("mx8wg_stage0_load_low", phase_gap=1):
        as0, bs0_lo, bs0_hi = _ld_scales(as_buf, bs_buf, scale_slot, sk, SCALE_A_LAYOUT, SCALE_B_LAYOUT,
                                         SCALE_B_LOAD, BLOCK_N, CTA_N)
        a0 = a_buf.index(data_slot).slice(0, BLOCK_M, 0).slice(0, 128, 1).load(layout=DOT_A)
        b0_lo = _mxfp8_load_b2_parent(b_buf, data_slot, 0, 0, B2_LOAD_LAYOUT, DOT_B)
        b0_hi = _mxfp8_load_b2_parent(b_buf, data_slot, 128, 0, B2_LOAD_LAYOUT, DOT_B)
    with gl.amd.warp_pipeline_stage("mx8wg_stage1_compute_low"):
        acc0 = gl.amd.cdna5.wmma_scaled(a0, as0, "e4m3", b0_lo, bs0_lo, "e4m3", acc0)
        acc1 = gl.amd.cdna5.wmma_scaled(a0, as0, "e4m3", b0_hi, bs0_hi, "e4m3", acc1)
    with gl.amd.warp_pipeline_stage("mx8wg_stage2_load_high_advance"):
        a1 = a_buf.index(data_slot).slice(0, BLOCK_M, 0).slice(128, 128, 1).load(layout=DOT_A)
        as1, bs1_lo, bs1_hi = _ld_scales(as_buf, bs_buf, scale_slot, sk + 4, SCALE_A_LAYOUT, SCALE_B_LAYOUT,
                                         SCALE_B_LOAD, BLOCK_N, CTA_N)
        b1_lo = _mxfp8_load_b2_parent(b_buf, data_slot, 0, 128, B2_LOAD_LAYOUT, DOT_B)
        b1_hi = _mxfp8_load_b2_parent(b_buf, data_slot, 128, 128, B2_LOAD_LAYOUT, DOT_B)
        if SYNC:
            gl.amd.cdna5.cluster.arrive()
    with gl.amd.warp_pipeline_stage("mx8wg_stage3_compute_high"):
        acc0 = gl.amd.cdna5.wmma_scaled(a1, as1, "e4m3", b1_lo, bs1_lo, "e4m3", acc0)
        acc1 = gl.amd.cdna5.wmma_scaled(a1, as1, "e4m3", b1_hi, bs1_hi, "e4m3", acc1)
    with gl.amd.warp_pipeline_stage("mx8wg_stage4_wait_refill"):
        if SYNC:
            gl.amd.cdna5.cluster.wait()
        if REFILL_D:
            _mxfp8_issue_b2_parent_data_without_update(a_desc, b_desc, a_buf, b_buf, data_slot)
            a_desc = tdm.update_tensor_descriptor(a_desc, add_offsets=[0, 256])
            b_desc = tdm.update_tensor_descriptor(b_desc, add_offsets=[0, 0, 256])
        if REFILL_S:
            tdm.async_load_fused([(as_desc, as_buf.index((t // SB + 1) % 2), 3),
                                  (bs_desc, bs_buf.index((t // SB + 1) % 2), 12)])
            as_desc = tdm.update_tensor_descriptor(as_desc, add_offsets=[0, 8 * SB])
            bs_desc = tdm.update_tensor_descriptor(bs_desc, add_offsets=[0, 8 * SB])
    return a_desc, b_desc, as_desc, bs_desc, acc0, acc1


@gluon.jit
def _store_acc(c_ptr, acc, row0, col0, half: gl.constexpr, rows_left, NREAL: gl.constexpr, LDC: gl.constexpr,
               BETA: gl.constexpr, ST: gl.constexpr, BLOCK_M: gl.constexpr, BLOCK_N: gl.constexpr):
    # acc: [BLOCK_M, BLOCK_N/2] = CTA_N groups of 128 columns (CTA j's half `half`): logical col l -> output col
    # col0 + (l // 128) * 256 + half * 128 + l % 128; logical row r -> output row row0 + r (valid r < rows_left)
    half_n: gl.constexpr = 128
    if not BETA:
        acc = acc.to(c_ptr.type.element_ty)
    if ST == acc.type.layout:
        v = acc
    else:
        v = gl.convert_layout(acc, ST)
    r = gl.arange(0, BLOCK_M, layout=gl.SliceLayout(1, ST))
    l = gl.arange(0, BLOCK_N // 2, layout=gl.SliceLayout(0, ST))
    col = col0 + (l // half_n) * 256 + half * half_n + l % half_n
    m = (r < rows_left)[:, None] & (col < NREAL)[None, :]
    ptrs = c_ptr + (row0 + r)[:, None] * LDC + col[None, :]
    if BETA:
        v = v + gl.load(ptrs, mask=m, other=0.0).to(gl.float32)
    gl.store(ptrs, v.to(c_ptr.type.element_ty), mask=m)


@gluon.jit
def _sq_tile(c_smem, rows, cols, L4: gl.constexpr, BLOCK_M: gl.constexpr, BLOCK_N: gl.constexpr,
             CTA_M: gl.constexpr, CTA_N: gl.constexpr):
    """[CTA_M, CTA_N] sums of v^2 over the staged bf16 C tile's first rows x cols elements (= exactly what the TDM
    store writes), one per CTA of the cluster: the tile is viewed as [CTA_M, BM, CTA_N, BN] with the CTA grid on
    dims 0 / 2 (L4's CGA bases), so both reductions stay inside a CTA."""
    BM: gl.constexpr = BLOCK_M // CTA_M
    BN: gl.constexpr = BLOCK_N // CTA_N
    v = c_smem.reshape((CTA_M, BM, CTA_N, BN)).load(L4).to(gl.float32)
    i = gl.arange(0, CTA_M, layout=gl.SliceLayout(1, gl.SliceLayout(2, gl.SliceLayout(3, L4))))
    r = gl.arange(0, BM, layout=gl.SliceLayout(0, gl.SliceLayout(2, gl.SliceLayout(3, L4))))
    j = gl.arange(0, CTA_N, layout=gl.SliceLayout(0, gl.SliceLayout(1, gl.SliceLayout(3, L4))))
    c = gl.arange(0, BN, layout=gl.SliceLayout(0, gl.SliceLayout(1, gl.SliceLayout(2, L4))))
    rr = i[:, None, None, None] * BM + r[None, :, None, None]
    cc = j[None, None, :, None] * BN + c[None, None, None, :]
    v = gl.where((rr < rows) & (cc < cols), v * v, 0.0)
    return gl.sum(gl.sum(v, axis=3), axis=1)


@gluon.jit
def mx8_wgrad_kernel(a_ptr, b_ptr, c_ptr, as_ptr, bs_ptr, offs_ptr, stride_a: gl.constexpr, stride_b: gl.constexpr,
                     stride_s: gl.constexpr, G: gl.constexpr, M: gl.constexpr, N: gl.constexpr, W: gl.constexpr,
                     HALFP: gl.constexpr, HALF: gl.constexpr, NREAL: gl.constexpr, GSR: gl.constexpr,
                     LDC: gl.constexpr, BETA: gl.constexpr, SB: gl.constexpr, WAITS: gl.constexpr,
                     SHARED_LAYOUT_A: gl.constexpr, SHARED_LAYOUT_B2: gl.constexpr, SHARED_SCALE_A: gl.constexpr,
                     SHARED_SCALE_B: gl.constexpr, WMMA_LAYOUT: gl.constexpr, LOAD_WMMA_LAYOUT: gl.constexpr,
                     B2_LOAD_LAYOUT: gl.constexpr, ST: gl.constexpr, OCGA: gl.constexpr, BLOCK_M: gl.constexpr,
                     BLOCK_N: gl.constexpr, CTA_M: gl.constexpr, CTA_N: gl.constexpr, GROUP_M: gl.constexpr,
                     EPI: gl.constexpr, C_SMEM: gl.constexpr = None, PACKED: gl.constexpr = False,
                     SHARED_SCALE_AP: gl.constexpr = None, SHARED_SCALE_BP: gl.constexpr = None,
                     sq_ptr=None, SQ: gl.constexpr = 0, SQ_LAYOUT: gl.constexpr = None):
    CLUSTERED: gl.constexpr = CTA_M * CTA_N > 1
    MT: gl.constexpr = M // BLOCK_M
    NT: gl.constexpr = N // BLOCK_N
    GRID: gl.constexpr = G * MT * NT
    KI: gl.constexpr = W // 256
    NSB: gl.constexpr = KI // SB
    # tile order: chiplet transform, then GROUP_M-row super-tiles over the stacked [G*M, N] tile grid
    pid = _chiplet_transform(gl.program_id(0), GRID, 8)
    num_pid_m: gl.constexpr = G * MT
    num_pid_in_group: gl.constexpr = GROUP_M * NT
    group_id = pid // num_pid_in_group
    first_pid_m = group_id * GROUP_M
    group_size_m = gl.minimum(num_pid_m - first_pid_m, GROUP_M)
    pid_mg = first_pid_m + pid % num_pid_in_group % group_size_m
    pid_n = pid % num_pid_in_group // group_size_m
    g = pid_mg // MT
    pid_m = pid_mg % MT
    kb = gl.load(offs_ptr + g)

    dot_a: gl.constexpr = gl.DotOperandLayout(0, WMMA_LAYOUT, 16)
    dot_b: gl.constexpr = gl.DotOperandLayout(1, WMMA_LAYOUT, 16)
    dot_b_load: gl.constexpr = gl.DotOperandLayout(1, LOAD_WMMA_LAYOUT, 16)
    scale_a_layout: gl.constexpr = gl.amd.cdna5.get_wmma_scale_layout(dot_a, [BLOCK_M, 4])
    scale_b_layout: gl.constexpr = gl.amd.cdna5.get_wmma_scale_layout(dot_b, [BLOCK_N // 2, 4])
    scale_b_load: gl.constexpr = gl.amd.cdna5.get_wmma_scale_layout(dot_b_load, [BLOCK_N, 4])
    a_buf = gl.allocate_shared_memory(a_ptr.type.element_ty, [2, BLOCK_M, 256], SHARED_LAYOUT_A)
    b_buf = gl.allocate_shared_memory(b_ptr.type.element_ty, [2, CTA_N, 256, 256], SHARED_LAYOUT_B2)
    if PACKED:
        # dsv4up-packed scale planes [rows/128, P*4] (one k-step = 1024 B per 128 rows), dsv4up's 3-slot scale ring
        as_buf = gl.allocate_shared_memory(as_ptr.type.element_ty, [3, BLOCK_M // 128, 1024], SHARED_SCALE_AP)
        bs_buf = gl.allocate_shared_memory(bs_ptr.type.element_ty, [3, BLOCK_N // 128, 1024], SHARED_SCALE_BP)
        a_desc = tdm.make_tensor_descriptor(base=a_ptr + (pid_m * BLOCK_M).to(gl.int64) * stride_a + kb,
                                            shape=(BLOCK_M, W), strides=(stride_a, 1), block_shape=(BLOCK_M, 256),
                                            layout=SHARED_LAYOUT_A)
        b_desc = tdm.make_tensor_descriptor(base=b_ptr + (pid_n * BLOCK_N).to(gl.int64) * stride_b + kb,
                                            shape=(CTA_N, 256, W), strides=(256 * stride_b, stride_b, 1),
                                            block_shape=(CTA_N, 256, 256), layout=SHARED_LAYOUT_B2)
        as_desc = tdm.make_tensor_descriptor(
            base=as_ptr + (pid_m * (BLOCK_M // 128)).to(gl.int64) * stride_s + kb * 4, shape=(BLOCK_M // 128, W * 4),
            strides=(stride_s, 1), block_shape=(BLOCK_M // 128, 1024), layout=SHARED_SCALE_AP)
        bs_desc = tdm.make_tensor_descriptor(
            base=bs_ptr + (pid_n * (BLOCK_N // 128)).to(gl.int64) * stride_s + kb * 4, shape=(BLOCK_N // 128, W * 4),
            strides=(stride_s, 1), block_shape=(BLOCK_N // 128, 1024), layout=SHARED_SCALE_BP)
        as_desc, bs_desc = _mxfp8_issue_leading4_scale(as_desc, bs_desc, as_buf, bs_buf, 0)
        a_desc, b_desc = _mxfp8_issue_b2_parent_data(a_desc, b_desc, a_buf, b_buf, 0)
        as_desc, bs_desc = _mxfp8_issue_leading4_scale(as_desc, bs_desc, as_buf, bs_buf, 1)
        a_desc, b_desc = _mxfp8_issue_b2_parent_data(a_desc, b_desc, a_buf, b_buf, 1)
        as_desc, bs_desc = _mxfp8_issue_leading4_scale(as_desc, bs_desc, as_buf, bs_buf, 2)
        acc0 = gl.zeros((BLOCK_M, BLOCK_N // 2), dtype=gl.float32, layout=WMMA_LAYOUT)
        acc1 = gl.zeros((BLOCK_M, BLOCK_N // 2), dtype=gl.float32, layout=WMMA_LAYOUT)
        for t in gl.static_range(KI - 2):
            a_desc, b_desc, as_desc, bs_desc, acc0, acc1 = _dsv_consume_and_refill(
                a_buf, b_buf, as_buf, bs_buf, t % 2, t % 3, t % 3, a_desc, b_desc, as_desc, bs_desc, acc0, acc1,
                dot_a, dot_b, B2_LOAD_LAYOUT, scale_a_layout, scale_a_layout, scale_b_layout, scale_b_load, BLOCK_M,
                BLOCK_N, CTA_N, t + 3 < KI, 4, CLUSTERED)
        tdm.async_wait(3 if KI >= 3 else 0)
        acc0, acc1 = _dsv_consume_tail(a_buf, b_buf, as_buf, bs_buf, (KI - 2) % 2, (KI - 2) % 3, acc0, acc1, dot_a,
                                       dot_b, B2_LOAD_LAYOUT, scale_a_layout, scale_a_layout, scale_b_layout,
                                       scale_b_load, BLOCK_M, BLOCK_N, CTA_N)
        tdm.async_wait(0)
        acc0, acc1 = _dsv_consume_tail(a_buf, b_buf, as_buf, bs_buf, (KI - 1) % 2, (KI - 1) % 3, acc0, acc1, dot_a,
                                       dot_b, B2_LOAD_LAYOUT, scale_a_layout, scale_a_layout, scale_b_layout,
                                       scale_b_load, BLOCK_M, BLOCK_N, CTA_N)
    else:
        as_buf = gl.allocate_shared_memory(as_ptr.type.element_ty, [2, BLOCK_M, 8 * SB], SHARED_SCALE_A)
        bs_buf = gl.allocate_shared_memory(bs_ptr.type.element_ty, [2, BLOCK_N, 8 * SB], SHARED_SCALE_B)
        a_desc = tdm.make_tensor_descriptor(base=a_ptr + (pid_m * BLOCK_M).to(gl.int64) * stride_a + kb,
                                            shape=(BLOCK_M, W), strides=(stride_a, 1), block_shape=(BLOCK_M, 256),
                                            layout=SHARED_LAYOUT_A)
        b_desc = tdm.make_tensor_descriptor(base=b_ptr + (pid_n * BLOCK_N).to(gl.int64) * stride_b + kb,
                                            shape=(CTA_N, 256, W), strides=(256 * stride_b, stride_b, 1),
                                            block_shape=(CTA_N, 256, 256), layout=SHARED_LAYOUT_B2)
        as_desc = tdm.make_tensor_descriptor(base=as_ptr + (pid_m * BLOCK_M).to(gl.int64) * stride_s + kb // 32,
                                             shape=(BLOCK_M, W // 32), strides=(stride_s, 1),
                                             block_shape=(BLOCK_M, 8 * SB), layout=SHARED_SCALE_A)
        bs_desc = tdm.make_tensor_descriptor(base=bs_ptr + (pid_n * BLOCK_N).to(gl.int64) * stride_s + kb // 32,
                                             shape=(BLOCK_N, W // 32), strides=(stride_s, 1),
                                             block_shape=(BLOCK_N, 8 * SB), layout=SHARED_SCALE_B)
        # prologue: S0, D0, S1, D1 (op counts: fused scale load 1, data 2)
        tdm.async_load_fused([(as_desc, as_buf.index(0), 3), (bs_desc, bs_buf.index(0), 12)])
        as_desc = tdm.update_tensor_descriptor(as_desc, add_offsets=[0, 8 * SB])
        bs_desc = tdm.update_tensor_descriptor(bs_desc, add_offsets=[0, 8 * SB])
        _mxfp8_issue_b2_parent_data_without_update(a_desc, b_desc, a_buf, b_buf, 0)
        a_desc = tdm.update_tensor_descriptor(a_desc, add_offsets=[0, 256])
        b_desc = tdm.update_tensor_descriptor(b_desc, add_offsets=[0, 0, 256])
        if NSB > 1:
            tdm.async_load_fused([(as_desc, as_buf.index(1), 3), (bs_desc, bs_buf.index(1), 12)])
            as_desc = tdm.update_tensor_descriptor(as_desc, add_offsets=[0, 8 * SB])
            bs_desc = tdm.update_tensor_descriptor(bs_desc, add_offsets=[0, 8 * SB])
        _mxfp8_issue_b2_parent_data_without_update(a_desc, b_desc, a_buf, b_buf, 1)
        a_desc = tdm.update_tensor_descriptor(a_desc, add_offsets=[0, 256])
        b_desc = tdm.update_tensor_descriptor(b_desc, add_offsets=[0, 0, 256])

        acc0 = gl.zeros((BLOCK_M, BLOCK_N // 2), dtype=gl.float32, layout=WMMA_LAYOUT)
        acc1 = gl.zeros((BLOCK_M, BLOCK_N // 2), dtype=gl.float32, layout=WMMA_LAYOUT)
        for t in gl.static_range(KI):
            a_desc, b_desc, as_desc, bs_desc, acc0, acc1 = _step(
                t, a_buf, b_buf, as_buf, bs_buf, a_desc, b_desc, as_desc, bs_desc, acc0, acc1, WAITS[t], KI, SB, NSB,
                dot_a, dot_b, B2_LOAD_LAYOUT, scale_a_layout, scale_b_layout, scale_b_load, BLOCK_M, BLOCK_N, CTA_N,
                CLUSTERED)
    if CLUSTERED:
        gl.amd.cdna5.cluster.arrive()
        gl.amd.cdna5.cluster.wait()
    a_buf._keep_alive()
    b_buf._keep_alive()
    as_buf._keep_alive()
    bs_buf._keep_alive()
    if EPI == 2:  # experiment: dsv4up TDM epilogue into a padded [G, M, N] C
        cta_m: gl.constexpr = 256
        half_n: gl.constexpr = 128
        shared_layout: gl.constexpr = gl.PaddedSharedLayout.with_identity_for(
            [[half_n, 8]], [CTA_M, CTA_N, cta_m, half_n], [3, 2, 1, 0], OCGA)
        shared = gl.allocate_shared_memory(c_ptr.type.element_ty, [CTA_M, CTA_N, cta_m, half_n], shared_layout)
        shared1 = gl.allocate_shared_memory(c_ptr.type.element_ty, [CTA_M, CTA_N, cta_m, half_n], shared_layout)
        desc = tdm.make_tensor_descriptor(base=c_ptr + g.to(gl.int64) * (M * N), shape=(M // 256, N // 256, 256, 256),
                                          strides=(256 * N, 256, N, 1), block_shape=(CTA_M, CTA_N, cta_m, half_n),
                                          layout=shared_layout)
        _store_half(c_ptr, desc, shared, pid_m * CTA_M, pid_n * CTA_N, 0, N, 1, acc0, WMMA_LAYOUT, BETA, CTA_M, CTA_N)
        _store_half(c_ptr, desc, shared1, pid_m * CTA_M, pid_n * CTA_N, 1, N, 1, acc1, WMMA_LAYOUT, BETA, CTA_M, CTA_N)
        tdm.async_wait(0)
        shared1._keep_alive()
    elif EPI == 4:
        # TDM epilogue: the cluster tile staged in LDS as [BLOCK_M, BLOCK_N] (each CTA its 256x256 part), stored by
        # one 2D TDM store whose descriptor clips at the real rows of the half / the real columns
        p0 = pid_m * BLOCK_M
        hh = p0 // HALFP
        rr0 = p0 - hh * HALFP
        cdesc = tdm.make_tensor_descriptor(
            base=c_ptr + g.to(gl.int64) * (GSR * LDC) + (hh * HALF + rr0).to(gl.int64) * LDC + pid_n * BLOCK_N,
            shape=(HALF - rr0, NREAL - pid_n * BLOCK_N), strides=(LDC, 1), block_shape=(BLOCK_M, BLOCK_N),
            layout=C_SMEM)
        c_smem = gl.allocate_shared_memory(c_ptr.type.element_ty, [BLOCK_M, BLOCK_N], C_SMEM)
        if BETA:
            gl.barrier()
            tdm.async_load(cdesc, [0, 0], c_smem)
            tdm.async_wait(0)
            gl.barrier()
        cv = c_smem.reshape((BLOCK_M, CTA_N, 2, 128))
        o0 = acc0.reshape((BLOCK_M, CTA_N, 1, 128))
        o1 = acc1.reshape((BLOCK_M, CTA_N, 1, 128))
        if BETA:
            o0 = o0 + cv.slice(0, 1, 2).load(layout=o0.type.layout).to(gl.float32)
            o1 = o1 + cv.slice(1, 1, 2).load(layout=o1.type.layout).to(gl.float32)
            gl.barrier()
        cv.slice(0, 1, 2).store(o0.to(c_ptr.type.element_ty))
        cv.slice(1, 1, 2).store(o1.to(c_ptr.type.element_ty))
        gl.barrier()
        tdm.async_store(cdesc, [0, 0], c_smem)
        if SQ:
            # PRIMUS_OSS_MOE_MX8_WG_SUMSQ: sum of squares of the stored (real, bf16-rounded) values, one fp32 partial
            # per CTA of the cluster tile
            sq = _sq_tile(c_smem, HALF - rr0, NREAL - pid_n * BLOCK_N, SQ_LAYOUT, BLOCK_M, BLOCK_N, CTA_M, CTA_N)
            ci = gl.arange(0, CTA_M, layout=gl.SliceLayout(1, sq.type.layout))
            cj = gl.arange(0, CTA_N, layout=gl.SliceLayout(0, sq.type.layout))
            tile = (g * MT + pid_m) * NT + pid_n
            gl.store(sq_ptr + tile * (CTA_M * CTA_N) + ci[:, None] * CTA_N + cj[None, :], sq)
        tdm.async_wait(0)
    elif EPI == 1 or EPI == 3:
        # padded row p = pid_m * BLOCK_M + r lies in half hh = p // HALFP (BLOCK_M | HALFP)
        p0 = pid_m * BLOCK_M
        hh = p0 // HALFP
        rr0 = p0 - hh * HALFP
        cbase = c_ptr + g.to(gl.int64) * (GSR * LDC)
        row0 = hh * HALF + rr0
        rows_left = HALF - rr0
        col0 = pid_n * BLOCK_N
        if EPI == 3:  # direct from the accumulator layout (no LDS conversion)
            _store_acc(cbase, acc0, row0, col0, 0, rows_left, NREAL, LDC, BETA, WMMA_LAYOUT, BLOCK_M, BLOCK_N)
            _store_acc(cbase, acc1, row0, col0, 1, rows_left, NREAL, LDC, BETA, WMMA_LAYOUT, BLOCK_M, BLOCK_N)
        else:
            _store_acc(cbase, acc0, row0, col0, 0, rows_left, NREAL, LDC, BETA, ST, BLOCK_M, BLOCK_N)
            _store_acc(cbase, acc1, row0, col0, 1, rows_left, NREAL, LDC, BETA, ST, BLOCK_M, BLOCK_N)


@gluon.jit
def _coords(t, G: gl.constexpr, MT: gl.constexpr, NT: gl.constexpr, GROUP_M: gl.constexpr):
    GRID: gl.constexpr = G * MT * NT
    pid = _chiplet_transform(t, GRID, 8)
    num_pid_m: gl.constexpr = G * MT
    num_pid_in_group: gl.constexpr = GROUP_M * NT
    group_id = pid // num_pid_in_group
    first_pid_m = group_id * GROUP_M
    group_size_m = gl.minimum(num_pid_m - first_pid_m, GROUP_M)
    pid_mg = first_pid_m + pid % num_pid_in_group % group_size_m
    pid_n = pid % num_pid_in_group // group_size_m
    return pid_mg // MT, pid_mg % MT, pid_n


@gluon.jit
def _tile_prologue(g, pid_m, pid_n, a_ptr, b_ptr, as_ptr, bs_ptr, offs_ptr, a_buf, b_buf, as_buf, bs_buf,
                   stride_a: gl.constexpr, stride_b: gl.constexpr, stride_s: gl.constexpr, W: gl.constexpr,
                   SB: gl.constexpr, NSB: gl.constexpr, SHARED_LAYOUT_A: gl.constexpr,
                   SHARED_LAYOUT_B2: gl.constexpr, SHARED_SCALE_A: gl.constexpr, SHARED_SCALE_B: gl.constexpr,
                   BLOCK_M: gl.constexpr, BLOCK_N: gl.constexpr, CTA_N: gl.constexpr):
    """descriptors of tile (g, pid_m, pid_n) + its prologue loads S0, D0, S1, D1 (advanced past them)."""
    kb = gl.load(offs_ptr + g)
    a_desc = tdm.make_tensor_descriptor(base=a_ptr + (pid_m * BLOCK_M).to(gl.int64) * stride_a + kb,
                                        shape=(BLOCK_M, W), strides=(stride_a, 1), block_shape=(BLOCK_M, 256),
                                        layout=SHARED_LAYOUT_A)
    b_desc = tdm.make_tensor_descriptor(base=b_ptr + (pid_n * BLOCK_N).to(gl.int64) * stride_b + kb,
                                        shape=(CTA_N, 256, W), strides=(256 * stride_b, stride_b, 1),
                                        block_shape=(CTA_N, 256, 256), layout=SHARED_LAYOUT_B2)
    as_desc = tdm.make_tensor_descriptor(base=as_ptr + (pid_m * BLOCK_M).to(gl.int64) * stride_s + kb // 32,
                                         shape=(BLOCK_M, W // 32), strides=(stride_s, 1),
                                         block_shape=(BLOCK_M, 8 * SB), layout=SHARED_SCALE_A)
    bs_desc = tdm.make_tensor_descriptor(base=bs_ptr + (pid_n * BLOCK_N).to(gl.int64) * stride_s + kb // 32,
                                         shape=(BLOCK_N, W // 32), strides=(stride_s, 1),
                                         block_shape=(BLOCK_N, 8 * SB), layout=SHARED_SCALE_B)
    tdm.async_load_fused([(as_desc, as_buf.index(0), 3), (bs_desc, bs_buf.index(0), 12)])
    as_desc = tdm.update_tensor_descriptor(as_desc, add_offsets=[0, 8 * SB])
    bs_desc = tdm.update_tensor_descriptor(bs_desc, add_offsets=[0, 8 * SB])
    _mxfp8_issue_b2_parent_data_without_update(a_desc, b_desc, a_buf, b_buf, 0)
    a_desc = tdm.update_tensor_descriptor(a_desc, add_offsets=[0, 256])
    b_desc = tdm.update_tensor_descriptor(b_desc, add_offsets=[0, 0, 256])
    if NSB > 1:
        tdm.async_load_fused([(as_desc, as_buf.index(1), 3), (bs_desc, bs_buf.index(1), 12)])
        as_desc = tdm.update_tensor_descriptor(as_desc, add_offsets=[0, 8 * SB])
        bs_desc = tdm.update_tensor_descriptor(bs_desc, add_offsets=[0, 8 * SB])
    _mxfp8_issue_b2_parent_data_without_update(a_desc, b_desc, a_buf, b_buf, 1)
    a_desc = tdm.update_tensor_descriptor(a_desc, add_offsets=[0, 256])
    b_desc = tdm.update_tensor_descriptor(b_desc, add_offsets=[0, 0, 256])
    return a_desc, b_desc, as_desc, bs_desc


@gluon.jit
def _epilogue(c_ptr, acc0, acc1, g, pid_m, pid_n, HALFP: gl.constexpr, HALF: gl.constexpr, NREAL: gl.constexpr,
              GSR: gl.constexpr, LDC: gl.constexpr, BETA: gl.constexpr, ST: gl.constexpr, BLOCK_M: gl.constexpr,
              BLOCK_N: gl.constexpr):
    # padded row p = pid_m * BLOCK_M + r lies in half hh = p // HALFP (BLOCK_M | HALFP)
    p0 = pid_m * BLOCK_M
    hh = p0 // HALFP
    rr0 = p0 - hh * HALFP
    cbase = c_ptr + g.to(gl.int64) * (GSR * LDC)
    row0 = hh * HALF + rr0
    rows_left = HALF - rr0
    col0 = pid_n * BLOCK_N
    _store_acc(cbase, acc0, row0, col0, 0, rows_left, NREAL, LDC, BETA, ST, BLOCK_M, BLOCK_N)
    _store_acc(cbase, acc1, row0, col0, 1, rows_left, NREAL, LDC, BETA, ST, BLOCK_M, BLOCK_N)


@gluon.jit
def mx8_wgrad_persist_kernel(a_ptr, b_ptr, c_ptr, as_ptr, bs_ptr, offs_ptr, stride_a: gl.constexpr,
                             stride_b: gl.constexpr, stride_s: gl.constexpr, G: gl.constexpr, M: gl.constexpr,
                             N: gl.constexpr, W: gl.constexpr, HALFP: gl.constexpr, HALF: gl.constexpr,
                             NREAL: gl.constexpr, GSR: gl.constexpr, LDC: gl.constexpr, BETA: gl.constexpr,
                             SB: gl.constexpr, WAITS: gl.constexpr, NCL: gl.constexpr,
                             SHARED_LAYOUT_A: gl.constexpr, SHARED_LAYOUT_B2: gl.constexpr,
                             SHARED_SCALE_A: gl.constexpr, SHARED_SCALE_B: gl.constexpr,
                             WMMA_LAYOUT: gl.constexpr, LOAD_WMMA_LAYOUT: gl.constexpr,
                             B2_LOAD_LAYOUT: gl.constexpr, ST: gl.constexpr, OCGA: gl.constexpr,
                             BLOCK_M: gl.constexpr, BLOCK_N: gl.constexpr, CTA_M: gl.constexpr, CTA_N: gl.constexpr,
                             GROUP_M: gl.constexpr, EPI: gl.constexpr, C_SMEM: gl.constexpr = None):
    """Persistent mx8_wgrad_kernel: each cluster loops over tiles t = pid, pid + NCL, ...; after a tile's k-steps
    the next tile's descriptors and prologue loads are issued before this tile's C stores (they overlap), the
    stores are fire-and-forget. Same per-tile main loop -> same bits."""
    CLUSTERED: gl.constexpr = CTA_M * CTA_N > 1
    MT: gl.constexpr = M // BLOCK_M
    NT: gl.constexpr = N // BLOCK_N
    GRID: gl.constexpr = G * MT * NT
    KI: gl.constexpr = W // 256
    NSB: gl.constexpr = KI // SB
    dot_a: gl.constexpr = gl.DotOperandLayout(0, WMMA_LAYOUT, 16)
    dot_b: gl.constexpr = gl.DotOperandLayout(1, WMMA_LAYOUT, 16)
    dot_b_load: gl.constexpr = gl.DotOperandLayout(1, LOAD_WMMA_LAYOUT, 16)
    scale_a_layout: gl.constexpr = gl.amd.cdna5.get_wmma_scale_layout(dot_a, [BLOCK_M, 4])
    scale_b_layout: gl.constexpr = gl.amd.cdna5.get_wmma_scale_layout(dot_b, [BLOCK_N // 2, 4])
    scale_b_load: gl.constexpr = gl.amd.cdna5.get_wmma_scale_layout(dot_b_load, [BLOCK_N, 4])
    a_buf = gl.allocate_shared_memory(a_ptr.type.element_ty, [2, BLOCK_M, 256], SHARED_LAYOUT_A)
    b_buf = gl.allocate_shared_memory(b_ptr.type.element_ty, [2, CTA_N, 256, 256], SHARED_LAYOUT_B2)
    as_buf = gl.allocate_shared_memory(as_ptr.type.element_ty, [2, BLOCK_M, 8 * SB], SHARED_SCALE_A)
    bs_buf = gl.allocate_shared_memory(bs_ptr.type.element_ty, [2, BLOCK_N, 8 * SB], SHARED_SCALE_B)
    g, pid_m, pid_n = _coords(gl.program_id(0), G, MT, NT, GROUP_M)
    a_desc, b_desc, as_desc, bs_desc = _tile_prologue(
        g, pid_m, pid_n, a_ptr, b_ptr, as_ptr, bs_ptr, offs_ptr, a_buf, b_buf, as_buf, bs_buf, stride_a, stride_b,
        stride_s, W, SB, NSB, SHARED_LAYOUT_A, SHARED_LAYOUT_B2, SHARED_SCALE_A, SHARED_SCALE_B, BLOCK_M, BLOCK_N,
        CTA_N)
    for tt in range(gl.program_id(0), GRID, NCL):
        acc0 = gl.zeros((BLOCK_M, BLOCK_N // 2), dtype=gl.float32, layout=WMMA_LAYOUT)
        acc1 = gl.zeros((BLOCK_M, BLOCK_N // 2), dtype=gl.float32, layout=WMMA_LAYOUT)
        for t in gl.static_range(KI):
            a_desc, b_desc, as_desc, bs_desc, acc0, acc1 = _step(
                t, a_buf, b_buf, as_buf, bs_buf, a_desc, b_desc, as_desc, bs_desc, acc0, acc1, WAITS[t], KI, SB,
                NSB, dot_a, dot_b, B2_LOAD_LAYOUT, scale_a_layout, scale_b_layout, scale_b_load, BLOCK_M, BLOCK_N,
                CTA_N, CLUSTERED)
        # every CTA of the cluster is done reading the ring: the next tile's loads (clamped: the last iteration
        # re-loads its own tile, drained below) go out before this tile's C stores
        if CLUSTERED:
            gl.amd.cdna5.cluster.arrive()
            gl.amd.cdna5.cluster.wait()
        else:
            gl.barrier()
        g2, pid_m2, pid_n2 = _coords(gl.minimum(tt + NCL, GRID - 1), G, MT, NT, GROUP_M)
        a_desc, b_desc, as_desc, bs_desc = _tile_prologue(
            g2, pid_m2, pid_n2, a_ptr, b_ptr, as_ptr, bs_ptr, offs_ptr, a_buf, b_buf, as_buf, bs_buf, stride_a,
            stride_b, stride_s, W, SB, NSB, SHARED_LAYOUT_A, SHARED_LAYOUT_B2, SHARED_SCALE_A, SHARED_SCALE_B,
            BLOCK_M, BLOCK_N, CTA_N)
        if EPI == 3:
            _epilogue(c_ptr, acc0, acc1, g, pid_m, pid_n, HALFP, HALF, NREAL, GSR, LDC, BETA, WMMA_LAYOUT, BLOCK_M,
                      BLOCK_N)
        elif EPI == 1:
            _epilogue(c_ptr, acc0, acc1, g, pid_m, pid_n, HALFP, HALF, NREAL, GSR, LDC, BETA, ST, BLOCK_M, BLOCK_N)
        g, pid_m, pid_n = g2, pid_m2, pid_n2
    tdm.async_wait(0)
    a_buf._keep_alive()
    b_buf._keep_alive()
    as_buf._keep_alive()
    bs_buf._keep_alive()


def _waits(KI, SB):
    """tensor_wait counts per k-step for the issue order of mx8_wgrad_kernel (TDM ops complete in order)."""
    NSB = KI // SB
    ops = []  # issue order: ("D", t) x2 ops, ("S", j) x1 op

    def D(t):
        ops.extend([("D", t), ("D", t)])

    def S(j):
        ops.append(("S", j))

    S(0)
    D(0)
    if NSB > 1:
        S(1)
    D(1)
    waits = []
    for t in range(KI):
        need = max(i for i, o in enumerate(ops) if o in (("D", t), ("S", t // SB)))
        waits.append(len(ops) - 1 - need)
        if t + 2 < KI:
            D(t + 2)
        if t % SB == 0 and t >= SB and t // SB + 1 < NSB:
            S(t // SB + 1)
    return tuple(waits)


_LAYOUTS = {}


def wgrad_layouts(cluster, sb):
    key = (cluster, sb)
    lay = _LAYOUTS.get(key)
    if lay is not None:
        return lay
    base = build_layouts(cluster)
    cga_a = [list(b) for b in base["SHARED_SCALE_A"].cga_layout]
    cga_b = [list(b) for b in base["SHARED_SCALE_B"].cga_layout]
    bm = bn = 256 * cluster
    wm = base["WMMA_LAYOUT"]
    lay = dict(base)
    lay["OCGA"] = lay.pop("OUTPUT_CGA_LAYOUT")
    # plain scale slots [rows, 8 SB] bytes, rows padded by 4 bytes (conflict-free b32 reads of 16 consecutive rows)
    lay["SHARED_SCALE_A"] = gl.PaddedSharedLayout.with_identity_for([[8 * sb, 4]], [bm, 8 * sb], [1, 0], cga_a)
    lay["SHARED_SCALE_B"] = gl.PaddedSharedLayout.with_identity_for([[8 * sb, 4]], [bn, 8 * sb], [1, 0], cga_b)
    # row-coalesced store layout of an accumulator half [bm, bn/2]: 8 consecutive columns per lane, 16 lanes per
    # 128 columns, CTA tiling as the accumulator's
    lay["ST"] = gl.BlockedLayout([1, 8], [2, 16], [8, 1], [1, 0], [list(b) for b in wm.cga_layout])
    # C staging tile [bm, bn] bf16 (each CTA its 256x256 part), 16 B of padding per 256-element row
    lay["SHARED_SCALE_AP"], lay["SHARED_SCALE_BP"] = base["SHARED_SCALE_A"], base["SHARED_SCALE_B"]
    lay["C_SMEM"] = gl.PaddedSharedLayout.with_identity_for([[256, 8]], [bm, bn], [1, 0],
                                                            [list(b) for b in wm.cga_layout])
    _LAYOUTS[key] = lay
    return lay


_CLUSTER = int(os.environ.get("PRIMUS_OSS_MOE_MX8_WG_CLUSTER", "2"))
_GROUP_M = int(os.environ.get("PRIMUS_OSS_MOE_MX8_WG_GM", "1"))
_EPI = int(os.environ.get("PRIMUS_OSS_MOE_MX8_WG_EPI", "4"))
# PRIMUS_OSS_MOE_MX8_WG_PACK (default 1): mx8_wgrad_packed repacks the two plain scale planes into dsv4up's packed
# layout (one ~6 us launch) and runs the packed-scale main loop (dsv4up's own scale ring), faster than the plain-scale
# TDM boxes; 0 = plain-scale main loop.
_PACK = int(os.environ.get("PRIMUS_OSS_MOE_MX8_WG_PACK", "1"))
_SB = int(os.environ.get("PRIMUS_OSS_MOE_MX8_WG_SB", "4"))
_PLANS = {}


_PERSIST = int(os.environ.get("PRIMUS_OSS_MOE_MX8_WG_PERSIST", "0"))
_NCU = {}


def _ncu(dev):
    n = _NCU.get(dev.index)
    if n is None:
        n = _NCU[dev.index] = torch.cuda.get_device_properties(dev).multi_processor_count
    return n


@triton.jit
def _pack_kernel(S0, D0, R0, S1, D1, R1, SW, NKC, BKC: tl.constexpr):
    """dsv4up-packed copy of plain E8M0 planes: D[c, kc*512 + j*16 + i*4 + s] = S[c*128 + i*32 + j, kc*4 + s]
    (as int32 words: D32[c, kc*128 + j*4 + i] = S32[c*128 + i*32 + j, kc]). grid (row groups of plane 0 + plane 1,
    cdiv(NKC, BKC)); SW: source row stride in int32 words, NKC: words per row to pack."""
    c = tl.program_id(0)
    n0 = R0 // 128
    if c < n0:
        src = S0
        dst = D0
    else:
        src = S1
        dst = D1
        c = c - n0
    kc = tl.program_id(1) * BKC + tl.arange(0, BKC)
    t = tl.arange(0, 128)
    row = c * 128 + (t % 4) * 32 + t // 4
    m = (kc < NKC)[:, None]
    v = tl.load(src.to(tl.pointer_type(tl.int32)) + row[None, :].to(tl.int64) * SW + kc[:, None], mask=m)
    tl.store(dst.to(tl.pointer_type(tl.int32)) + c.to(tl.int64) * (SW * 128) + kc[:, None] * 128 + t[None, :], v,
             mask=m)


def pack_scales2(s0, s1, ncols=None):
    """(packed s0, packed s1): plain [R, S] uint8 E8M0 planes -> [R/128, S*128] (the first ncols bytes of each row;
    the rest of the packed row is left unwritten)."""
    outs = []
    for s_ in (s0, s1):
        R, S = s_.shape
        assert R % 128 == 0 and S % 4 == 0 and s_.is_contiguous()
        outs.append(torch.empty((R // 128, S * 128), dtype=torch.uint8, device=s_.device))
    assert s0.shape[1] == s1.shape[1]
    S = s0.shape[1]
    nkc = (S if ncols is None else ncols) // 4
    BKC = 32
    grid = (s0.shape[0] // 128 + s1.shape[0] // 128, triton.cdiv(nkc, BKC))
    _pack_kernel[grid](s0, outs[0], s0.shape[0], s1, outs[1], s1.shape[0], S // 4, nkc, BKC=BKC, num_warps=4)
    return outs


def mx8_wgrad(lhs, rhs, lhs_s, rhs_s, poffs, W, out, beta, halfp, half, nreal, cluster=None, group_m=None, sb=None,
              epi=None, persist=None, ncl=None, packed=None, sq=None):
    """out [G, GSR, nreal] bf16 (beta 0: =, beta 1: +=) the real rows / cols of per-expert lhs[:, seg] @ rhs[:, seg]^T.
    lhs [M, P] / rhs [N, P] e4m3, lhs_s [M, P/32] / rhs_s [N, P/32] uint8 E8M0, poffs [G+1] int32 with every window
    exactly W tokens (W % 512 == 0, W >= 1024). Rows: M = (M // halfp) halves of halfp padded rows, half real each
    (GSR = (M // halfp) * half); columns: the first nreal of N. epi=2 (experiment): padded out [G, M, N]."""
    cl = _CLUSTER if cluster is None else cluster
    gm = _GROUP_M if group_m is None else group_m
    sb = _SB if sb is None else sb
    persist = _PERSIST if persist is None else persist
    epi = _EPI if epi is None else epi
    M, P = lhs.shape
    N = rhs.shape[0]
    G = poffs.numel() - 1
    key = (M, N, P, G, W, halfp, half, nreal, cl, gm, sb, epi, int(beta == 1.0), lhs.dtype, rhs.dtype,
           lhs_s.stride(0), persist, ncl, packed is not None, sq is not None)
    plan = _PLANS.get(key)
    if plan is None:
        tile = 256 * cl
        KI = W // 256
        assert M % tile == 0 and N % tile == 0 and halfp % tile == 0 and M % halfp == 0, (M, N, halfp, tile)
        assert W % 512 == 0 and W >= 1024 and KI % sb == 0, (W, sb)
        assert rhs.shape[1] == P and lhs_s.shape == (M, P // 32) and rhs_s.shape == (N, P // 32)
        if packed is not None:
            assert packed[0].shape == (M // 128, P * 4) and packed[1].shape == (N // 128, P * 4)
        assert lhs.stride(1) == 1 and rhs.stride(1) == 1 and lhs_s.stride(0) == rhs_s.stride(0)
        assert lhs_s.stride(1) == 1 and rhs_s.stride(1) == 1
        GSR = (M // halfp) * half
        oshape = (G, M, N) if epi == 2 else (G, GSR, nreal)
        ntiles = G * (M // tile) * (N // tile)
        grid = (ntiles,)
        kw = dict(stride_a=lhs.stride(0), stride_b=rhs.stride(0),
                  stride_s=lhs_s.stride(0) if packed is None else packed[0].stride(0), G=G, M=M, N=N, W=W,
                  HALFP=halfp, HALF=half, NREAL=nreal, GSR=GSR, LDC=nreal, BETA=int(beta == 1.0), SB=sb,
                  WAITS=_waits(KI, sb), GROUP_M=gm, EPI=epi, num_warps=8, waves_per_eu=2, num_ctas=cl * cl,
                  **wgrad_layouts(cl, sb))
        fn = mx8_wgrad_kernel
        if packed is not None:
            kw["PACKED"] = True
        if sq is not None:
            assert epi == 4 and not persist and beta == 0.0, "the wgrad sum of squares needs EPI 4, beta 0"
            kw["SQ"] = 1
            # [CTA_M, BM, CTA_N, BN] view of the staged C tile, CTA grid on dims 0 / 2 (bases in CTA-tile units)
            cga4 = [[b[0], 0, b[1], 0] for b in kw["WMMA_LAYOUT"].cga_layout]
            kw["SQ_LAYOUT"] = gl.BlockedLayout([1, 1, 1, 8], [1, 2, 1, 16], [1, 8, 1, 1], [3, 2, 1, 0], cga4)
        if persist:
            assert epi != 2
            n = min(ntiles, ncl or _ncu(lhs.device) // (cl * cl))
            grid = (n,)
            kw["NCL"] = n
            fn = mx8_wgrad_persist_kernel
        plan = _PLANS[key] = (fn, grid, kw, oshape)
    fn, grid, kw, oshape = plan
    assert out.dtype == torch.bfloat16 and out.is_contiguous() and tuple(out.shape) == oshape
    u8 = lambda t: t if t.dtype == torch.uint8 else t.view(torch.uint8)
    if packed is not None:
        lhs_s, rhs_s = packed
    if sq is not None:
        assert sq.dtype == torch.float32 and sq.numel() >= mx8_wgrad_sq_numel(M, N, poffs.numel() - 1, cl)
        fn[grid](lhs, rhs, out, u8(lhs_s), u8(rhs_s), poffs, sq_ptr=sq, **kw)
    else:
        fn[grid](lhs, rhs, out, u8(lhs_s), u8(rhs_s), poffs, **kw)
    return out


def mx8_wgrad_sq_numel(M, N, G, cluster=None):
    """fp32 partials written by mx8_wgrad(sq=...): one per CTA of each cluster tile."""
    cl = _CLUSTER if cluster is None else cluster
    return G * (M // (256 * cl)) * (N // (256 * cl)) * cl * cl


def mx8_wgrad_auto(lhs, rhs, lhs_s, rhs_s, poffs, W, out, beta, halfp, half, nreal, sq=None):
    """Production entry (fused_mega_moe_fp8blk_pad, PRIMUS_OSS_MOE_MX8_WG): windows [g W, (g+1) W) (the caller
    asserts it); repacks the scale planes (PRIMUS_OSS_MOE_MX8_WG_PACK) and runs mx8_wgrad. sq: optional fp32 buffer
    (>= mx8_wgrad_sq_numel) for the per-CTA sums of squares of the written values (beta 0, EPI 4 only)."""
    packed = None
    if _PACK:
        packed = pack_scales2(lhs_s, rhs_s, (poffs.numel() - 1) * W // 32)
    return mx8_wgrad(lhs, rhs, lhs_s, rhs_s, poffs, W, out, beta, halfp, half, nreal, packed=packed, sq=sq)


def mx8_wgrad_sq_ok(beta):
    return _EPI == 4 and not _PERSIST and beta == 0.0
