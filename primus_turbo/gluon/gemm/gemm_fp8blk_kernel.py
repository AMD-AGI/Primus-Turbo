###############################################################################
# SPDX-License-Identifier: MIT
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
###############################################################################

"""dsv4up: DeepSeek-V4 blockwise FP8 dense GEMM for gfx1250 (Gluon, wave32, WMMA only).

C[M,N] = (A[M,K] e4m3 * sA) @ (B[N,K] e4m3 * sB)^T     NT: both operands K-contiguous.

Kernel = upstream Triton third_party/amd/python/examples/gluon/gemm_warp_pipeline_cdna5.py (main 83c92283)
MXFP8 256x256x256 BK256 path (8 waves, TDM async loads, 5-stage warp pipeline, fused TDM scale loads,
wmma_scaled), M/N/K/strides constexpr (one compile per shape: the runtime-shape 1-CTA build spills VGPRs, the
static build does not). CTA cluster c x c (c = 1, 2, 4; see cluster_of, default 2 when the shape allows it): the c x c
256x256 CTAs of a cluster share A rows / B columns through TDM multicast (upstream's cluster layouts), which cuts the
L2 -> LDS traffic (MI455X, 16384-token DSv4 shapes: 5.3-6.0 -> 6.7-7.7 PF on the long-K / large grids). Every CTA
still computes its 256x256 tile with the same WMMA sequence in the same K order, so the bits do not depend on c.
The DSv4 recipe (1x128 activation / 128x128 weight UE8M0 scales) is fed as MX block-32 E8M0 scales replicated
from the 128-wide blocks (exact for power-of-two scales), packed by gemm_fp8blk_utils.pack_scales.

Changes vs upstream: cluster arrive/wait only when c > 1; a double-buffered epilogue (two LDS staging tiles, one TDM
store per N half); an optional beta = 1 epilogue (ACCUM): the old C tile is read in the accumulator layout and added in
fp32 before the TDM store, so wgrad can accumulate straight into an fp32 (or 16-bit) main_grad; and a split-output
epilogue that stores each tile into one of two outputs. Requires Triton >= 3.9 (gluon cdna5 / tdm, see
primus_turbo.gluon.gate); imported lazily by gemm_fp8_gluon_gfx1250_impl.
"""

import re as _re

import torch
import triton.experimental.gluon.language as gl
from triton.experimental import gluon
from triton.experimental.gluon.language.amd.cdna5 import PartitionedSharedLayout, tdm

TILE = 256
BLOCK_K = 256
NUM_XCDS = 8
GROUP_SIZE_M = 4


@gluon.jit
def _nb_hash_bit(idx, k):
    """Sign scheme (ops/scheme2.py _hash_bit): counter-hash bit (int32 0/1) of row index idx under key k (int32 bits)."""
    x = idx.to(gl.uint32) + k.to(gl.uint32, bitcast=True)
    x = ((x >> 16) ^ x) * 0x45D9F3B
    x = ((x >> 16) ^ x) * 0x45D9F3B
    x = (x >> 16) ^ x
    return (x & 1).to(gl.int32)


@gluon.jit
def _nb_xor8(x, m8):
    """FP8 tensor x XOR the per-row / per-column byte mask m8 (uint8 0x00 / 0x80, broadcastable): sign-bit flip."""
    return (x.to(gl.uint8, bitcast=True) ^ m8).to(x.dtype, bitcast=True)


@gluon.jit
def _nb_fmix(x):
    """murmur3 fmix32 of a uint32 scalar / tensor."""
    x = x ^ (x >> 16)
    x = x * 0x85EBCA6B
    x = x ^ (x >> 13)
    x = x * 0xC2B2AE35
    x = x ^ (x >> 16)
    return x


@gluon.jit
def _nb_tile_bit(g, tm, tn, k):
    """Scheme 4 tile sign (int32 0/1) of output tile (g, tm, tn) under the call key k (int32 bits, key ^ device seed):
    bit 0 of fmix32(k ^ h), h = the tile coordinates packed by chained fmix32 rounds. The key enters by XOR after the
    coordinates are fully mixed (not additively), so two calls never see shifted windows of one sign sequence.
    scheme2.tile_bits is the reference."""
    h = _nb_fmix(g.to(gl.uint32) ^ 0x9E3779B9)
    h = _nb_fmix(h ^ tm.to(gl.uint32))
    h = _nb_fmix(h ^ tn.to(gl.uint32))
    x = _nb_fmix(k.to(gl.uint32, bitcast=True) ^ h)
    return (x & 1).to(gl.int32)


@gluon.jit
def _nb_words4(p8, L):
    """Scheme 4 content hash (PRIMUS_TURBO_S4_SIGN=hash): the 4 int32 words of one operand row, word i at byte offset
    4 * ((i * L // 4) // 4) (i = 0..3); p8: the row's first byte, L: its length in bytes (a multiple of 16).
    scheme2.content_key_ref is the reference."""
    p = p8.to(gl.pointer_type(gl.int32))
    w0 = gl.load(p)
    w1 = gl.load(p + (L // 4) // 4)
    w2 = gl.load(p + (2 * L // 4) // 4)
    w3 = gl.load(p + (3 * L // 4) // 4)
    return w0, w1, w2, w3


@gluon.jit
def _nb_fold4(h, w0, w1, w2, w3):
    """h (uint32) <- fmix32(h ^ w_i), i = 0..3."""
    h = _nb_fmix(h ^ w0.to(gl.uint32, bitcast=True))
    h = _nb_fmix(h ^ w1.to(gl.uint32, bitcast=True))
    h = _nb_fmix(h ^ w2.to(gl.uint32, bitcast=True))
    h = _nb_fmix(h ^ w3.to(gl.uint32, bitcast=True))
    return h


@gluon.jit
def _nb_content_key(k, pa, LA, psa, LSA, pb, LB, psb, LSB):
    """Scheme 4 content key of a program tile (int32 bits): the role key k folded (_nb_fold4) with 4 words each of
    the tile's first A row (data, LA bytes), the A scale row covering it (LSA bytes), the tile's first B row and its
    B scale row; the 16 loads are issued before the fold. The tile sign is then _nb_tile_bit(g, tm, tn, key): a
    function of the operand bytes, the role and the tile coordinates only (no step seed, no call counter)."""
    a0, a1, a2, a3 = _nb_words4(pa, LA)
    sa0, sa1, sa2, sa3 = _nb_words4(psa, LSA)
    b0, b1, b2, b3 = _nb_words4(pb, LB)
    sb0, sb1, sb2, sb3 = _nb_words4(psb, LSB)
    h = k.to(gl.uint32, bitcast=True)
    h = _nb_fold4(h, a0, a1, a2, a3)
    h = _nb_fold4(h, sa0, sa1, sa2, sa3)
    h = _nb_fold4(h, b0, b1, b2, b3)
    h = _nb_fold4(h, sb0, sb1, sb2, sb3)
    return h.to(gl.int32, bitcast=True)


@gluon.jit
def _chiplet_transform(pid, num_workgroups, num_xcds: gl.constexpr):
    xcd = pid % num_xcds
    pos_in_xcd = pid // num_xcds
    min_per_xcd = num_workgroups // num_xcds
    extra_sms = num_workgroups % num_xcds
    offset = xcd * min_per_xcd + min(xcd, extra_sms)
    return offset + pos_in_xcd


@gluon.jit
def _get_xcd_swizzled_pids(
    M,
    N,
    BLOCK_M: gl.constexpr,
    BLOCK_N: gl.constexpr,
    GRID_MN: gl.constexpr,
    NUM_XCDS_: gl.constexpr,
    GROUP_M: gl.constexpr,
):
    pid = gl.program_id(axis=0)
    num_pid_m = gl.cdiv(M, BLOCK_M)
    num_pid_n = gl.cdiv(N, BLOCK_N)
    if NUM_XCDS_ != 1:
        pid = _chiplet_transform(pid, GRID_MN, NUM_XCDS_)
    num_pid_in_group = GROUP_M * num_pid_n
    group_id = pid // num_pid_in_group
    first_pid_m = group_id * GROUP_M
    group_size_m = min(num_pid_m - first_pid_m, GROUP_M)
    pid_m = first_pid_m + pid % num_pid_in_group % group_size_m
    pid_n = pid % num_pid_in_group // group_size_m
    return (pid_m, pid_n)


@gluon.jit
def _mxfp8_load_scale(
    scale_buffer,
    slot,
    start_k: gl.constexpr,
    LAYOUT: gl.constexpr,
    BLOCK_NONK: gl.constexpr,
    BK_SCALE: gl.constexpr,
    SUBTILE_SCALE_K: gl.constexpr,
):
    scale_slice = (
        scale_buffer.index(slot)
        .reshape((BLOCK_NONK // 128, BK_SCALE // 4, 32, 4, 4))
        .permute((0, 3, 2, 1, 4))
        .reshape((BLOCK_NONK, BK_SCALE))
    )
    return scale_slice.slice(0, BLOCK_NONK, 0).slice(start_k, SUBTILE_SCALE_K, 1).load(layout=LAYOUT)


@gluon.jit
def _mxfp8_issue_b2_parent_data_without_update(a_desc, b_desc, a_buf, b_buf, slot):
    tdm.async_load(a_desc, dest=a_buf.index(slot), warp_used_hint=15)
    tdm.async_load(b_desc, dest=b_buf.index(slot), warp_used_hint=15)


@gluon.jit
def _mxfp8_issue_b2_parent_data(a_desc, b_desc, a_buf, b_buf, slot):
    _mxfp8_issue_b2_parent_data_without_update(a_desc, b_desc, a_buf, b_buf, slot)
    a_desc = tdm.update_tensor_descriptor(a_desc, add_offsets=[0, 256])
    b_desc = tdm.update_tensor_descriptor(b_desc, add_offsets=[0, 0, 256])
    return (a_desc, b_desc)


@gluon.jit
def _mxfp8_load_b2_parent(
    buffer,
    slot,
    start_n: gl.constexpr,
    start_k: gl.constexpr,
    B2_LOAD_LAYOUT: gl.constexpr,
    DOT_B: gl.constexpr,
):
    rank3 = (
        buffer.index(slot)
        .slice(start_n, 128, 1)
        .slice(start_k, 128, 2)
        .permute([2, 0, 1])
        .load(layout=B2_LOAD_LAYOUT)
    )
    rank2 = rank3.reshape((128, buffer.type.shape[1] * 128))
    return gl.convert_layout(rank2, DOT_B)


@gluon.jit
def _mxfp8_issue_leading4_scale(as_desc, bs_desc, as_buf, bs_buf, slot):
    tdm.async_load_fused([(as_desc, as_buf.index(slot), 3), (bs_desc, bs_buf.index(slot), 12)])
    as_desc = tdm.update_tensor_descriptor(as_desc, add_offsets=[0, 1024])
    bs_desc = tdm.update_tensor_descriptor(bs_desc, add_offsets=[0, 1024])
    return (as_desc, bs_desc)


@gluon.jit
def _load_scales(
    as_buf,
    bs_buf,
    scale_slot,
    start_k: gl.constexpr,
    SCALE_A_LAYOUT: gl.constexpr,
    SCALE_A_LOAD: gl.constexpr,
    SCALE_B_LAYOUT: gl.constexpr,
    SCALE_B_LOAD: gl.constexpr,
    BLOCK_M: gl.constexpr,
    BLOCK_N: gl.constexpr,
    CTA_N: gl.constexpr,
):
    cta_n: gl.constexpr = 256
    half_n: gl.constexpr = 128
    packed_n: gl.constexpr = BLOCK_N // 2
    as_ = _mxfp8_load_scale(as_buf, scale_slot, start_k, SCALE_A_LOAD, BLOCK_M, 8, 4)
    as_ = gl.convert_layout(as_, SCALE_A_LAYOUT, assert_trivial=True)
    bs = _mxfp8_load_scale(bs_buf, scale_slot, start_k, SCALE_B_LOAD, BLOCK_N, 8, 4)
    bs_grid = bs.reshape((CTA_N, cta_n, 4))
    bs_lo = gl.convert_layout(
        gl.amd.slice(bs_grid, [CTA_N, half_n, 4], [0, 0, 0]).reshape((packed_n, 4)),
        SCALE_B_LAYOUT,
        assert_trivial=True,
    )
    bs_hi = gl.convert_layout(
        gl.amd.slice(bs_grid, [CTA_N, half_n, 4], [0, half_n, 0]).reshape((packed_n, 4)),
        SCALE_B_LAYOUT,
        assert_trivial=True,
    )
    return as_, bs_lo, bs_hi


@gluon.jit
def _consume_tail(
    a_buf,
    b_buf,
    as_buf,
    bs_buf,
    data_slot,
    scale_slot,
    acc0,
    acc1,
    DOT_A: gl.constexpr,
    DOT_B: gl.constexpr,
    B2_LOAD_LAYOUT: gl.constexpr,
    SCALE_A_LAYOUT: gl.constexpr,
    SCALE_A_LOAD: gl.constexpr,
    SCALE_B_LAYOUT: gl.constexpr,
    SCALE_B_LOAD: gl.constexpr,
    BLOCK_M: gl.constexpr,
    BLOCK_N: gl.constexpr,
    CTA_N: gl.constexpr,
    nb_a0=0,
    nb_a1=0,
    nb_b_lo=0,
    nb_b_hi=0,
    NB_A: gl.constexpr = 0,
    NB_B: gl.constexpr = 0,
    NB_XS: gl.constexpr = 0,
):
    with gl.amd.warp_pipeline_stage("b2_tail_load_low"):
        a0 = a_buf.index(data_slot).slice(0, BLOCK_M, 0).slice(0, 128, 1).load(layout=DOT_A)
        as0, bs0_lo, bs0_hi = _load_scales(
            as_buf,
            bs_buf,
            scale_slot,
            0,
            SCALE_A_LAYOUT,
            SCALE_A_LOAD,
            SCALE_B_LAYOUT,
            SCALE_B_LOAD,
            BLOCK_M,
            BLOCK_N,
            CTA_N,
        )
        b0_lo = _mxfp8_load_b2_parent(b_buf, data_slot, 0, 0, B2_LOAD_LAYOUT, DOT_B)
        b0_hi = _mxfp8_load_b2_parent(b_buf, data_slot, 128, 0, B2_LOAD_LAYOUT, DOT_B)
        if NB_A and not NB_XS:
            a0 = _nb_xor8(a0, gl.expand_dims(nb_a0, 1))
        if NB_B:
            b0_lo = _nb_xor8(b0_lo, gl.expand_dims(nb_b_lo, 0))
            b0_hi = _nb_xor8(b0_hi, gl.expand_dims(nb_b_hi, 0))
    with gl.amd.warp_pipeline_stage("b2_tail_compute_low"):
        if NB_A and NB_XS:  # compute-stage placement (perf comparison)
            a0 = _nb_xor8(a0, gl.expand_dims(nb_a0, 1))
        acc0 = gl.amd.cdna5.wmma_scaled(a0, as0, "e4m3", b0_lo, bs0_lo, "e4m3", acc0)
        acc1 = gl.amd.cdna5.wmma_scaled(a0, as0, "e4m3", b0_hi, bs0_hi, "e4m3", acc1)
    with gl.amd.warp_pipeline_stage("b2_tail_load_high"):
        a1 = a_buf.index(data_slot).slice(0, BLOCK_M, 0).slice(128, 128, 1).load(layout=DOT_A)
        as1, bs1_lo, bs1_hi = _load_scales(
            as_buf,
            bs_buf,
            scale_slot,
            4,
            SCALE_A_LAYOUT,
            SCALE_A_LOAD,
            SCALE_B_LAYOUT,
            SCALE_B_LOAD,
            BLOCK_M,
            BLOCK_N,
            CTA_N,
        )
        b1_lo = _mxfp8_load_b2_parent(b_buf, data_slot, 0, 128, B2_LOAD_LAYOUT, DOT_B)
        b1_hi = _mxfp8_load_b2_parent(b_buf, data_slot, 128, 128, B2_LOAD_LAYOUT, DOT_B)
        if NB_A and not NB_XS:
            a1 = _nb_xor8(a1, gl.expand_dims(nb_a1, 1))
        if NB_B:
            b1_lo = _nb_xor8(b1_lo, gl.expand_dims(nb_b_lo, 0))
            b1_hi = _nb_xor8(b1_hi, gl.expand_dims(nb_b_hi, 0))
    with gl.amd.warp_pipeline_stage("b2_tail_compute_high"):
        if NB_A and NB_XS:  # compute-stage placement (perf comparison)
            a1 = _nb_xor8(a1, gl.expand_dims(nb_a1, 1))
        acc0 = gl.amd.cdna5.wmma_scaled(a1, as1, "e4m3", b1_lo, bs1_lo, "e4m3", acc0)
        acc1 = gl.amd.cdna5.wmma_scaled(a1, as1, "e4m3", b1_hi, bs1_hi, "e4m3", acc1)
    return (acc0, acc1)


@gluon.jit
def _consume_and_refill(
    a_buf,
    b_buf,
    as_buf,
    bs_buf,
    data_slot,
    scale_slot,
    refill_scale_slot,
    a_desc,
    b_desc,
    as_desc,
    bs_desc,
    acc0,
    acc1,
    DOT_A: gl.constexpr,
    DOT_B: gl.constexpr,
    B2_LOAD_LAYOUT: gl.constexpr,
    SCALE_A_LAYOUT: gl.constexpr,
    SCALE_A_LOAD: gl.constexpr,
    SCALE_B_LAYOUT: gl.constexpr,
    SCALE_B_LOAD: gl.constexpr,
    BLOCK_M: gl.constexpr,
    BLOCK_N: gl.constexpr,
    CTA_N: gl.constexpr,
    REFILL_SCALE: gl.constexpr,
    DATA_SCALE_WAITCNT: gl.constexpr,
    CLUSTERED: gl.constexpr = False,
    nb_a0=0,
    nb_a1=0,
    nb_b_lo=0,
    nb_b_hi=0,
    NB_A: gl.constexpr = 0,
    NB_B: gl.constexpr = 0,
    NB_XS: gl.constexpr = 0,
):
    # upstream _mxfp8_bk256_b2_consume_and_refill; cluster arrive/wait only for a CTA cluster (CLUSTERED)
    tdm.async_wait(DATA_SCALE_WAITCNT)
    next_a_desc = a_desc
    next_b_desc = b_desc
    next_as_desc = as_desc
    next_bs_desc = bs_desc
    with gl.amd.warp_pipeline_stage("mxfp8_stage0_load_low", phase_gap=1):
        as0, bs0_lo, bs0_hi = _load_scales(
            as_buf,
            bs_buf,
            scale_slot,
            0,
            SCALE_A_LAYOUT,
            SCALE_A_LOAD,
            SCALE_B_LAYOUT,
            SCALE_B_LOAD,
            BLOCK_M,
            BLOCK_N,
            CTA_N,
        )
        a0 = a_buf.index(data_slot).slice(0, BLOCK_M, 0).slice(0, 128, 1).load(layout=DOT_A)
        b0_lo = _mxfp8_load_b2_parent(b_buf, data_slot, 0, 0, B2_LOAD_LAYOUT, DOT_B)
        b0_hi = _mxfp8_load_b2_parent(b_buf, data_slot, 128, 0, B2_LOAD_LAYOUT, DOT_B)
        if NB_A and not NB_XS:
            a0 = _nb_xor8(a0, gl.expand_dims(nb_a0, 1))
        if NB_B:
            b0_lo = _nb_xor8(b0_lo, gl.expand_dims(nb_b_lo, 0))
            b0_hi = _nb_xor8(b0_hi, gl.expand_dims(nb_b_hi, 0))
    with gl.amd.warp_pipeline_stage("mxfp8_stage1_compute_low"):
        if NB_A and NB_XS:  # compute-stage placement (perf comparison)
            a0 = _nb_xor8(a0, gl.expand_dims(nb_a0, 1))
        acc0 = gl.amd.cdna5.wmma_scaled(a0, as0, "e4m3", b0_lo, bs0_lo, "e4m3", acc0)
        acc1 = gl.amd.cdna5.wmma_scaled(a0, as0, "e4m3", b0_hi, bs0_hi, "e4m3", acc1)
    with gl.amd.warp_pipeline_stage("mxfp8_stage2_load_high_advance"):
        a1 = a_buf.index(data_slot).slice(0, BLOCK_M, 0).slice(128, 128, 1).load(layout=DOT_A)
        as1, bs1_lo, bs1_hi = _load_scales(
            as_buf,
            bs_buf,
            scale_slot,
            4,
            SCALE_A_LAYOUT,
            SCALE_A_LOAD,
            SCALE_B_LAYOUT,
            SCALE_B_LOAD,
            BLOCK_M,
            BLOCK_N,
            CTA_N,
        )
        b1_lo = _mxfp8_load_b2_parent(b_buf, data_slot, 0, 128, B2_LOAD_LAYOUT, DOT_B)
        b1_hi = _mxfp8_load_b2_parent(b_buf, data_slot, 128, 128, B2_LOAD_LAYOUT, DOT_B)
        if NB_A and not NB_XS:
            a1 = _nb_xor8(a1, gl.expand_dims(nb_a1, 1))
        if NB_B:
            b1_lo = _nb_xor8(b1_lo, gl.expand_dims(nb_b_lo, 0))
            b1_hi = _nb_xor8(b1_hi, gl.expand_dims(nb_b_hi, 0))
        if CLUSTERED:
            gl.amd.cdna5.cluster.arrive()
        next_a_desc = tdm.update_tensor_descriptor(a_desc, add_offsets=[0, 256])
        next_b_desc = tdm.update_tensor_descriptor(b_desc, add_offsets=[0, 0, 256])
        if REFILL_SCALE:
            next_as_desc = tdm.update_tensor_descriptor(as_desc, add_offsets=[0, 1024])
            next_bs_desc = tdm.update_tensor_descriptor(bs_desc, add_offsets=[0, 1024])
    with gl.amd.warp_pipeline_stage("mxfp8_stage3_compute_high"):
        if NB_A and NB_XS:  # compute-stage placement (perf comparison)
            a1 = _nb_xor8(a1, gl.expand_dims(nb_a1, 1))
        acc0 = gl.amd.cdna5.wmma_scaled(a1, as1, "e4m3", b1_lo, bs1_lo, "e4m3", acc0)
        acc1 = gl.amd.cdna5.wmma_scaled(a1, as1, "e4m3", b1_hi, bs1_hi, "e4m3", acc1)
    with gl.amd.warp_pipeline_stage("mxfp8_stage4_wait_refill"):
        if CLUSTERED:
            gl.amd.cdna5.cluster.wait()
        _mxfp8_issue_b2_parent_data_without_update(a_desc, b_desc, a_buf, b_buf, data_slot)
        if REFILL_SCALE:
            tdm.async_load_fused(
                [
                    (as_desc, as_buf.index(refill_scale_slot), 3),
                    (bs_desc, bs_buf.index(refill_scale_slot), 12),
                ]
            )
        a_desc = next_a_desc
        b_desc = next_b_desc
        as_desc = next_as_desc
        bs_desc = next_bs_desc
    return (a_desc, b_desc, as_desc, bs_desc, acc0, acc1)


@gluon.jit
def _store_half(
    c_ptr,
    desc,
    shared,
    pid_m,
    pid_n,
    half: gl.constexpr,
    stride_cm: gl.constexpr,
    stride_cn: gl.constexpr,
    acc,
    WMMA_LAYOUT: gl.constexpr,
    ACCUM: gl.constexpr,
    CTA_M: gl.constexpr = 1,
    CTA_N: gl.constexpr = 1,
    nb_r=0,
    nb_c=0,
    NB_OUT: gl.constexpr = 0,
):
    # (pid_m, pid_n): coordinates of the cluster's first 256x256 tile (in 256-tile units)
    cta_m: gl.constexpr = 256
    half_n: gl.constexpr = 128
    out = acc.reshape((CTA_M, cta_m, CTA_N, half_n)).permute((0, 2, 1, 3))
    if ACCUM:  # beta = 1: C = old C + acc (fp32 add, one rounding into C's dtype)
        if NB_OUT:  # sign scheme: unsign the fp32 accumulator BEFORE the old C enters (bit-31 XOR, exact)
            ua = (
                (acc.to(gl.int32, bitcast=True) ^ gl.expand_dims(nb_r << 31, 1)) ^ gl.expand_dims(nb_c << 31, 0)
            ).to(gl.float32, bitcast=True)
            out = ua.reshape((CTA_M, cta_m, CTA_N, half_n)).permute((0, 2, 1, 3))
        # old C half-tile: TDM global -> LDS (same buffer / descriptor as the store), LDS -> registers in the
        # accumulator's layout (mirror of the store path), add, then the normal store.
        gl.barrier()  # LDS buffer aliases the main-loop operand buffers / the previous half's store source
        tdm.async_load(desc, [pid_m, pid_n, 0, half * half_n], shared)
        tdm.async_wait(0)
        gl.barrier()
        old = shared.load(layout=out.type.layout)
        gl.barrier()
        if ACCUM == 2:  # round the product to C's dtype first (= torch's bf16 add of two bf16 tensors)
            out = out.to(c_ptr.type.element_ty).to(gl.float32)
        out = out + old.to(gl.float32)
        shared.store(out.to(c_ptr.type.element_ty))
    elif NB_OUT:  # sign-scheme fused output sign: XOR of the sign bit of the rounded value (= scheme2.unsign_)
        # nb_r [rows] / nb_c [cols] (int32 0/1, slices of the accumulator layout): sign bit of row m XOR column n,
        # applied as two broadcast XORs of output-width masks (no per-element flip tensor)
        cv = acc.to(c_ptr.type.element_ty)
        if c_ptr.type.element_ty.primitive_bitwidth == 16:
            mr = gl.expand_dims((nb_r << 15).to(gl.int16), 1)
            mc = gl.expand_dims((nb_c << 15).to(gl.int16), 0)
            cv = ((cv.to(gl.int16, bitcast=True) ^ mr) ^ mc).to(c_ptr.type.element_ty, bitcast=True)
        else:
            mr = gl.expand_dims(nb_r << 31, 1)
            mc = gl.expand_dims(nb_c << 31, 0)
            cv = ((cv.to(gl.int32, bitcast=True) ^ mr) ^ mc).to(c_ptr.type.element_ty, bitcast=True)
        shared.store(cv.reshape((CTA_M, cta_m, CTA_N, half_n)).permute((0, 2, 1, 3)))
    else:
        shared.store(out.to(c_ptr.type.element_ty))
    tdm.async_store(desc, [pid_m, pid_n, 0, half * half_n], shared)


@gluon.jit
def _nb_out_masks(pid_m, pid_n, nb_key_a, nb_key_b, nb_glob, WMMA_LAYOUT: gl.constexpr, BLOCK_M: gl.constexpr,
                  BLOCK_N: gl.constexpr, NB_ROWS: gl.constexpr, nb_sg=0, NB_TS: gl.constexpr = 0):
    """Sign-scheme output sign masks of one (cluster) tile, as in the default epilogue: row bits (hash ^ glob) and
    the column bits of the low / high 128-column halves (int32 0/1, slices of the accumulator layout)."""
    nb_im = pid_m * BLOCK_M + gl.arange(0, BLOCK_M, layout=gl.SliceLayout(1, WMMA_LAYOUT))
    nb_jo = gl.arange(0, BLOCK_N // 2, layout=gl.SliceLayout(0, WMMA_LAYOUT))
    nb_no = pid_n * BLOCK_N + (nb_jo // 128) * 256 + nb_jo % 128
    if NB_ROWS:
        nb_r = _nb_hash_bit(nb_im, nb_key_a) ^ nb_glob
        nb_c0 = _nb_hash_bit(nb_no, nb_key_b)
        nb_c1 = _nb_hash_bit(nb_no + 128, nb_key_b)
    elif NB_TS:
        nb_r = nb_im * 0 + (nb_glob ^ nb_sg)  # Scheme 4 tile sign
        nb_c0 = nb_no * 0
        nb_c1 = nb_c0
    else:
        nb_r = nb_im * 0 + nb_glob
        nb_c0 = nb_no * 0
        nb_c1 = nb_c0
    return nb_r, nb_c0, nb_c1


@gluon.jit
def _store_split(
    c_ptr,
    c1_ptr,
    shared,
    shared_layout: gl.constexpr,
    pid_m,
    pid_n,
    M: gl.constexpr,
    N: gl.constexpr,
    stride_cm: gl.constexpr,
    stride_c1m: gl.constexpr,
    SPLIT_AXIS: gl.constexpr,
    SPLIT0: gl.constexpr,
    acc0,
    acc1,
    WMMA_LAYOUT: gl.constexpr,
    ACCUM: gl.constexpr,
    CTA_M: gl.constexpr,
    CTA_N: gl.constexpr,
    nb_r=0,
    nb_c0=0,
    nb_c1=0,
    NB_OUT: gl.constexpr = 0,
):
    # Same two half-tile stores as the default epilogue, through the descriptor of the output owning the tile.
    # NB_OUT: sign-scheme output sign of the tile's rows / columns in the GEMM's (unsplit) M x N index space.
    cta_m: gl.constexpr = 256
    cta_n: gl.constexpr = 256
    half_n: gl.constexpr = 128
    if SPLIT_AXIS == 1:
        M0: gl.constexpr = SPLIT0
        N0: gl.constexpr = N
        M1: gl.constexpr = M - SPLIT0
        N1: gl.constexpr = N
        first = pid_m * cta_m < SPLIT0
    else:
        M0: gl.constexpr = M
        N0: gl.constexpr = SPLIT0
        M1: gl.constexpr = M
        N1: gl.constexpr = N - SPLIT0
        first = pid_n * cta_n < SPLIT0
    if first:
        desc0 = tdm.make_tensor_descriptor(
            base=c_ptr,
            shape=(M0 // cta_m, N0 // cta_n, cta_m, cta_n),
            strides=(cta_m * stride_cm, cta_n, stride_cm, 1),
            block_shape=(CTA_M, CTA_N, cta_m, half_n),
            layout=shared_layout,
        )
        _store_half(c_ptr, desc0, shared, pid_m, pid_n, 0, stride_cm, 1, acc0, WMMA_LAYOUT, ACCUM, CTA_M, CTA_N,
                    nb_r, nb_c0, NB_OUT)
        tdm.async_wait(0)
        _store_half(c_ptr, desc0, shared, pid_m, pid_n, 1, stride_cm, 1, acc1, WMMA_LAYOUT, ACCUM, CTA_M, CTA_N,
                    nb_r, nb_c1, NB_OUT)
        tdm.async_wait(0)
    else:
        if SPLIT_AXIS == 1:
            pm1 = pid_m - SPLIT0 // cta_m
            pn1 = pid_n
        else:
            pm1 = pid_m
            pn1 = pid_n - SPLIT0 // cta_n
        desc1 = tdm.make_tensor_descriptor(
            base=c1_ptr,
            shape=(M1 // cta_m, N1 // cta_n, cta_m, cta_n),
            strides=(cta_m * stride_c1m, cta_n, stride_c1m, 1),
            block_shape=(CTA_M, CTA_N, cta_m, half_n),
            layout=shared_layout,
        )
        _store_half(c1_ptr, desc1, shared, pm1, pn1, 0, stride_c1m, 1, acc0, WMMA_LAYOUT, ACCUM, CTA_M, CTA_N,
                    nb_r, nb_c0, NB_OUT)
        tdm.async_wait(0)
        _store_half(c1_ptr, desc1, shared, pm1, pn1, 1, stride_c1m, 1, acc1, WMMA_LAYOUT, ACCUM, CTA_M, CTA_N,
                    nb_r, nb_c1, NB_OUT)
        tdm.async_wait(0)


@gluon.jit
def _nb_mainloop(
    a_buf,
    b_buf,
    as_buf,
    bs_buf,
    a_desc,
    b_desc,
    as_desc,
    bs_desc,
    acc0,
    acc1,
    dot_a: gl.constexpr,
    dot_b: gl.constexpr,
    B2_LOAD_LAYOUT: gl.constexpr,
    scale_a_layout: gl.constexpr,
    scale_b_layout: gl.constexpr,
    scale_b_load: gl.constexpr,
    BLOCK_M: gl.constexpr,
    BLOCK_N: gl.constexpr,
    CTA_N: gl.constexpr,
    CLUSTERED: gl.constexpr,
    K: gl.constexpr,
    nb_a0,
    nb_a1,
    nb_b_lo,
    nb_b_hi,
    NB_A: gl.constexpr,
    NB_B: gl.constexpr,
    NB_XS: gl.constexpr = 0,
):
    # Two-loop perf controls only (NB_TS 2 / 4; production Scheme 4 runs _gemm_tile's single loop with runtime masks):
    # one copy of _gemm_tile's main loop + tail (same code, same slots / waits / WMMA order) per value of the tile
    # sign; the copies differ only in the constant A masks (nb_a0: even 128-K blocks, nb_a1: odd).
    iter_max: gl.constexpr = K // 256
    data_scale_waitcnt: gl.constexpr = 4
    for _ in range(0, (iter_max - 4) // 6):
        for inner in gl.static_range(6):
            a_desc, b_desc, as_desc, bs_desc, acc0, acc1 = _consume_and_refill(
                a_buf,
                b_buf,
                as_buf,
                bs_buf,
                inner % 2,
                inner % 3,
                inner % 3,
                a_desc,
                b_desc,
                as_desc,
                bs_desc,
                acc0,
                acc1,
                dot_a,
                dot_b,
                B2_LOAD_LAYOUT,
                scale_a_layout,
                scale_a_layout,
                scale_b_layout,
                scale_b_load,
                BLOCK_M,
                BLOCK_N,
                CTA_N,
                True,
                data_scale_waitcnt,
                CLUSTERED,
                nb_a0,
                nb_a1,
                nb_b_lo,
                nb_b_hi,
                NB_A,
                NB_B,
                NB_XS,
            )
    # Cleanup (0-2 pairs) unrolled at trace time, as in the small-tile kernel: a scf.for here would sit between the
    # flat warp-pipeline stages of a 1-trip main loop (canonicalized away) and the residual below, which the
    # TritonAMDGPUWarpPipeline pass rejects ("loop op cannot appear inside a warp_pipeline_stage region"; iter_max 14,
    # K = 3584). Same tiles, slots and WMMA order as the loop form.
    for cleanup_pair in gl.static_range((iter_max - 4) % 6 // 2):
        cleanup_tile = cleanup_pair * 2
        s0 = cleanup_tile % 3
        s1 = (cleanup_tile + 1) % 3
        a_desc, b_desc, as_desc, bs_desc, acc0, acc1 = _consume_and_refill(
            a_buf,
            b_buf,
            as_buf,
            bs_buf,
            0,
            s0,
            s0,
            a_desc,
            b_desc,
            as_desc,
            bs_desc,
            acc0,
            acc1,
            dot_a,
            dot_b,
            B2_LOAD_LAYOUT,
            scale_a_layout,
            scale_a_layout,
            scale_b_layout,
            scale_b_load,
            BLOCK_M,
            BLOCK_N,
            CTA_N,
            True,
            data_scale_waitcnt,
            CLUSTERED,
            nb_a0,
            nb_a1,
            nb_b_lo,
            nb_b_hi,
            NB_A,
            NB_B,
            NB_XS,
        )
        a_desc, b_desc, as_desc, bs_desc, acc0, acc1 = _consume_and_refill(
            a_buf,
            b_buf,
            as_buf,
            bs_buf,
            1,
            s1,
            s1,
            a_desc,
            b_desc,
            as_desc,
            bs_desc,
            acc0,
            acc1,
            dot_a,
            dot_b,
            B2_LOAD_LAYOUT,
            scale_a_layout,
            scale_a_layout,
            scale_b_layout,
            scale_b_load,
            BLOCK_M,
            BLOCK_N,
            CTA_N,
            True,
            data_scale_waitcnt,
            CLUSTERED,
            nb_a0,
            nb_a1,
            nb_b_lo,
            nb_b_hi,
            NB_A,
            NB_B,
            NB_XS,
        )
    residual = iter_max - 4
    s0 = residual % 3
    s1 = (residual + 1) % 3
    a_desc, b_desc, as_desc, bs_desc, acc0, acc1 = _consume_and_refill(
        a_buf,
        b_buf,
        as_buf,
        bs_buf,
        0,
        s0,
        s0,
        a_desc,
        b_desc,
        as_desc,
        bs_desc,
        acc0,
        acc1,
        dot_a,
        dot_b,
        B2_LOAD_LAYOUT,
        scale_a_layout,
        scale_a_layout,
        scale_b_layout,
        scale_b_load,
        BLOCK_M,
        BLOCK_N,
        CTA_N,
        True,
        data_scale_waitcnt,
        CLUSTERED,
        nb_a0,
        nb_a1,
        nb_b_lo,
        nb_b_hi,
        NB_A,
        NB_B,
        NB_XS,
    )
    a_desc, b_desc, as_desc, bs_desc, acc0, acc1 = _consume_and_refill(
        a_buf,
        b_buf,
        as_buf,
        bs_buf,
        1,
        s1,
        s1,
        a_desc,
        b_desc,
        as_desc,
        bs_desc,
        acc0,
        acc1,
        dot_a,
        dot_b,
        B2_LOAD_LAYOUT,
        scale_a_layout,
        scale_a_layout,
        scale_b_layout,
        scale_b_load,
        BLOCK_M,
        BLOCK_N,
        CTA_N,
        False,
        data_scale_waitcnt,
        CLUSTERED,
        nb_a0,
        nb_a1,
        nb_b_lo,
        nb_b_hi,
        NB_A,
        NB_B,
        NB_XS,
    )
    tdm.async_wait(3)
    acc0, acc1 = _consume_tail(
        a_buf,
        b_buf,
        as_buf,
        bs_buf,
        0,
        (iter_max - 2) % 3,
        acc0,
        acc1,
        dot_a,
        dot_b,
        B2_LOAD_LAYOUT,
        scale_a_layout,
        scale_a_layout,
        scale_b_layout,
        scale_b_load,
        BLOCK_M,
        BLOCK_N,
        CTA_N,
        nb_a0,
        nb_a1,
        nb_b_lo,
        nb_b_hi,
        NB_A,
        NB_B,
        NB_XS,
    )
    tdm.async_wait(0)
    acc0, acc1 = _consume_tail(
        a_buf,
        b_buf,
        as_buf,
        bs_buf,
        1,
        (iter_max - 1) % 3,
        acc0,
        acc1,
        dot_a,
        dot_b,
        B2_LOAD_LAYOUT,
        scale_a_layout,
        scale_a_layout,
        scale_b_layout,
        scale_b_load,
        BLOCK_M,
        BLOCK_N,
        CTA_N,
        nb_a0,
        nb_a1,
        nb_b_lo,
        nb_b_hi,
        NB_A,
        NB_B,
        NB_XS,
    )
    return acc0, acc1


@gluon.jit
def _gemm_tile(
    pid_m,
    pid_n,
    a_ptr,
    b_ptr,
    c_ptr,
    a_scale_ptr,
    b_scale_ptr,
    M: gl.constexpr,
    N: gl.constexpr,
    K: gl.constexpr,
    stride_am: gl.constexpr,
    stride_bn: gl.constexpr,
    stride_cm: gl.constexpr,
    stride_scale_a: gl.constexpr,
    stride_scale_b: gl.constexpr,
    ACCUM: gl.constexpr,
    SHARED_LAYOUT_A: gl.constexpr,
    SHARED_LAYOUT_B2: gl.constexpr,
    SHARED_SCALE_A: gl.constexpr,
    SHARED_SCALE_B: gl.constexpr,
    WMMA_LAYOUT: gl.constexpr,
    LOAD_WMMA_LAYOUT: gl.constexpr,
    B2_LOAD_LAYOUT: gl.constexpr,
    OUTPUT_CGA_LAYOUT: gl.constexpr,
    BLOCK_M: gl.constexpr,
    BLOCK_N: gl.constexpr,
    CTA_M: gl.constexpr,
    CTA_N: gl.constexpr,
    c1_ptr=None,
    stride_c1m: gl.constexpr = 0,
    SPLIT_AXIS: gl.constexpr = 0,
    SPLIT0: gl.constexpr = 0,
    nb_key_a=0,
    nb_key_b=0,
    nb_glob=0,
    NB_ROWS: gl.constexpr = 0,
    NB_ALT: gl.constexpr = 0,
    NB_OUT: gl.constexpr = 0,
    NB_OPS: gl.constexpr = 1,
    nb_seed_ptr=None,
    NB_TS: gl.constexpr = 0,
    NB_XS: gl.constexpr = 0,
    NB_TSH: gl.constexpr = 0,
):
    # One 256x256 output tile (pid_m, pid_n) of C[M,N] = A[M,K] . B[N,K]^T, static shapes: K-contiguous A/B
    # (stride_ak = stride_bk = 1), row-major C (stride_cn = 1).
    # Host guarantees M, N % 256 == 0, K % 512 == 0, K >= 1024.
    stride_ak: gl.constexpr = 1
    stride_bk: gl.constexpr = 1
    stride_cn: gl.constexpr = 1
    CLUSTERED: gl.constexpr = CTA_M * CTA_N > 1
    dot_a: gl.constexpr = gl.DotOperandLayout(0, WMMA_LAYOUT, 16)
    dot_b: gl.constexpr = gl.DotOperandLayout(1, WMMA_LAYOUT, 16)
    dot_b_load: gl.constexpr = gl.DotOperandLayout(1, LOAD_WMMA_LAYOUT, 16)
    scale_a_layout: gl.constexpr = gl.amd.cdna5.get_wmma_scale_layout(dot_a, [BLOCK_M, 4])
    scale_b_layout: gl.constexpr = gl.amd.cdna5.get_wmma_scale_layout(dot_b, [BLOCK_N // 2, 4])
    scale_b_load: gl.constexpr = gl.amd.cdna5.get_wmma_scale_layout(dot_b_load, [BLOCK_N, 4])
    a_buf = gl.allocate_shared_memory(a_ptr.type.element_ty, [2, BLOCK_M, 256], SHARED_LAYOUT_A)
    b_buf = gl.allocate_shared_memory(b_ptr.type.element_ty, [2, CTA_N, 256, 256], SHARED_LAYOUT_B2)
    scale_slots: gl.constexpr = 3
    as_buf = gl.allocate_shared_memory(
        a_scale_ptr.type.element_ty, [scale_slots, BLOCK_M // 128, 1024], SHARED_SCALE_A
    )
    bs_buf = gl.allocate_shared_memory(
        b_scale_ptr.type.element_ty, [scale_slots, BLOCK_N // 128, 1024], SHARED_SCALE_B
    )
    a_desc = tdm.make_tensor_descriptor(
        base=a_ptr + pid_m.to(gl.int64) * BLOCK_M * stride_am,  # int64: M * K can pass 2^31 (lm_head)
        shape=(M, K),
        strides=(stride_am, stride_ak),
        block_shape=(BLOCK_M, 256),
        layout=SHARED_LAYOUT_A,
    )
    b_base = b_ptr + pid_n.to(gl.int64) * BLOCK_N * stride_bn
    b_desc = tdm.make_tensor_descriptor(
        base=b_base,
        shape=(CTA_N, N // CTA_N, K),
        strides=(256 * stride_bn, stride_bn, stride_bk),
        block_shape=(CTA_N, 256, 256),
        layout=SHARED_LAYOUT_B2,
    )
    as_desc = tdm.make_tensor_descriptor(
        base=a_scale_ptr + pid_m * BLOCK_M // 128 * stride_scale_a,
        shape=(M // 128, K // 32 * 128),
        strides=(stride_scale_a, 1),
        block_shape=(BLOCK_M // 128, 1024),
        layout=SHARED_SCALE_A,
    )
    bs_desc = tdm.make_tensor_descriptor(
        base=b_scale_ptr + pid_n * BLOCK_N // 128 * stride_scale_b,
        shape=(N // 128, K // 32 * 128),
        strides=(stride_scale_b, 1),
        block_shape=(BLOCK_N // 128, 1024),
        layout=SHARED_SCALE_B,
    )
    as_desc, bs_desc = _mxfp8_issue_leading4_scale(as_desc, bs_desc, as_buf, bs_buf, 0)
    a_desc, b_desc = _mxfp8_issue_b2_parent_data(a_desc, b_desc, a_buf, b_buf, 0)
    as_desc, bs_desc = _mxfp8_issue_leading4_scale(as_desc, bs_desc, as_buf, bs_buf, 1)
    a_desc, b_desc = _mxfp8_issue_b2_parent_data(a_desc, b_desc, a_buf, b_buf, 1)
    as_desc, bs_desc = _mxfp8_issue_leading4_scale(as_desc, bs_desc, as_buf, bs_buf, 2)
    acc0 = gl.zeros((BLOCK_M, BLOCK_N // 2), dtype=gl.float32, layout=WMMA_LAYOUT)
    acc1 = gl.zeros((BLOCK_M, BLOCK_N // 2), dtype=gl.float32, layout=WMMA_LAYOUT)
    # sign-scheme fused signs. A row i <-> m = pid_m * BLOCK_M + i; each 256-K iteration holds K-blocks 2t (a0, sigma +1)
    # and 2t + 1 (a1, sigma -1). B: b*_lo / b*_hi column j <-> n = pid_n * BLOCK_N + (j // 128) * 256 + j % 128
    # (+ 128 for hi); the accumulators acc0 / acc1 use the same column map.
    NB_A: gl.constexpr = NB_OPS and (NB_ROWS or NB_ALT)
    NB_B: gl.constexpr = NB_OPS and NB_ROWS
    nb_ia = pid_m * BLOCK_M + gl.arange(0, BLOCK_M, layout=gl.SliceLayout(1, dot_a))
    if NB_ROWS:
        nb_ra = _nb_hash_bit(nb_ia, nb_key_a)
    else:
        nb_ra = nb_ia * 0
    nb_sg = 0  # constexpr 0 unless NB_TS: the masks below are then the plain / Scheme 1 masks
    if NB_TS:
        # Scheme 4 = Scheme 1 + a random sign sigma per program tile, applied as -S1(-A) on sigma = -1 tiles: the
        # alternation runs in the main loop on unsigned A (in-kernel Scheme 1 XORs the odd 128-K blocks; -A shifts
        # its phase: XOR the even blocks), and the epilogue sign becomes glob ^ sigma. sigma = hash of the canonical
        # tile coordinates (first 256-tile of this program tile) under nb_key_a ^ the device seed (graph replays
        # pick up a new seed). NB_TS 1 (tile) / 3 (one sigma per launch, NUMBUG_S4_GRAN=call / step): ONE main loop
        # (the plain / Scheme 1 loop below) whose A masks are wave-uniform runtime values: K-block 2t gets
        # 0x80 * sigma, 2t + 1 gets 0x80 * (1 - sigma), i.e. the mask of block k is parity(k) ^ sigma. The same bytes
        # reach the same WMMAs in the same order as in the two-copy form (NB_TS 4), so the bits are identical.
        # Perf controls (not production): 2 = two loop copies behind the sigma branch, both Scheme 1 (output =
        # Scheme 1); 4 = the loop-versioned Scheme 4 (two copies with constant masks, one uniform branch).
        gl.static_assert(NB_TS >= 1 and NB_TS <= 4 and NB_OPS == 1 and NB_ALT == 1 and NB_ROWS == 0,
                         "NB_TS: Scheme 4 (in-kernel Scheme 1 + tile sign)")
        gl.static_assert(NB_TSH == 0 or NB_TS == 1, "NB_TSH: content-hash tile sign needs NB_TS=1 (tile)")
        if NB_TSH:
            # PRIMUS_TURBO_S4_SIGN=hash: the key is the role key nb_key_a folded with operand words of this program
            # tile (first A / B row and their scale rows; scalar loads, issued after the prologue TDM copies), not the
            # device seed: same operands -> same sign, whatever the step, call order, rank or recompute.
            nb_m0 = pid_m.to(gl.int64) * BLOCK_M
            nb_n0 = pid_n.to(gl.int64) * BLOCK_N
            nb_ck = _nb_content_key(nb_key_a, a_ptr + nb_m0 * stride_am, K,
                                    a_scale_ptr + (nb_m0 // 128) * stride_scale_a, K * 4,
                                    b_ptr + nb_n0 * stride_bn, K,
                                    b_scale_ptr + (nb_n0 // 128) * stride_scale_b, K * 4)
            nb_sg = _nb_tile_bit(pid_m * 0, pid_m * CTA_M, pid_n * CTA_N, nb_ck)
        elif NB_TS == 3:
            nb_sg = _nb_tile_bit(pid_m * 0, pid_m * 0, pid_n * 0, nb_key_a ^ gl.load(nb_seed_ptr))
        else:
            nb_sg = _nb_tile_bit(pid_m * 0, pid_m * CTA_M, pid_n * CTA_N, nb_key_a ^ gl.load(nb_seed_ptr))
    # A masks of the even / odd 128-K block of every 256-K step: Scheme 1 alternation (NB_ALT) on the row signs
    # (NB_ROWS), XOR the Scheme 4 tile sign (one loop: the mask of block k is parity(k) ^ sigma).
    nb_a0 = ((nb_ra ^ nb_sg) * 0x80).to(gl.uint8)
    nb_a1 = ((nb_ra ^ NB_ALT ^ nb_sg) * 0x80).to(gl.uint8)
    nb_jb = gl.arange(0, BLOCK_N // 2, layout=gl.SliceLayout(0, dot_b))
    nb_nb = pid_n * BLOCK_N + (nb_jb // 128) * 256 + nb_jb % 128
    nb_b_lo = (_nb_hash_bit(nb_nb, nb_key_b) * 0x80).to(gl.uint8)
    nb_b_hi = (_nb_hash_bit(nb_nb + 128, nb_key_b) * 0x80).to(gl.uint8)
    if NB_TS == 2 or NB_TS == 4:
        nb_x = (nb_ia * 0 + 0x80).to(gl.uint8)
        nb_z = (nb_ia * 0).to(gl.uint8)
        if nb_sg != 0:  # sigma = -1: S1(-A) (XOR the even blocks)
            if NB_TS == 2:
                acc0, acc1 = _nb_mainloop(a_buf, b_buf, as_buf, bs_buf, a_desc, b_desc, as_desc, bs_desc, acc0, acc1,
                                          dot_a, dot_b, B2_LOAD_LAYOUT, scale_a_layout, scale_b_layout, scale_b_load,
                                          BLOCK_M, BLOCK_N, CTA_N, CLUSTERED, K, nb_z, nb_x, nb_b_lo, nb_b_hi, 1, 0,
                                          NB_XS)
            else:
                acc0, acc1 = _nb_mainloop(a_buf, b_buf, as_buf, bs_buf, a_desc, b_desc, as_desc, bs_desc, acc0, acc1,
                                          dot_a, dot_b, B2_LOAD_LAYOUT, scale_a_layout, scale_b_layout, scale_b_load,
                                          BLOCK_M, BLOCK_N, CTA_N, CLUSTERED, K, nb_x, nb_z, nb_b_lo, nb_b_hi, 1, 0,
                                          NB_XS)
        else:  # sigma = +1: Scheme 1 (XOR the odd blocks)
            acc0, acc1 = _nb_mainloop(a_buf, b_buf, as_buf, bs_buf, a_desc, b_desc, as_desc, bs_desc, acc0, acc1,
                                      dot_a, dot_b, B2_LOAD_LAYOUT, scale_a_layout, scale_b_layout, scale_b_load,
                                      BLOCK_M, BLOCK_N, CTA_N, CLUSTERED, K, nb_z, nb_x, nb_b_lo, nb_b_hi, 1, 0, NB_XS)
        if NB_TS == 2:
            nb_sg = 0  # perf control: Scheme 1 output
    else:  # plain, Scheme 1 / 3 and Scheme 4 (NB_TS 1 / 3): one main loop
        iter_max: gl.constexpr = K // 256
        data_scale_waitcnt: gl.constexpr = 4
        for _ in range(0, (iter_max - 4) // 6):
            for inner in gl.static_range(6):
                a_desc, b_desc, as_desc, bs_desc, acc0, acc1 = _consume_and_refill(
                    a_buf,
                    b_buf,
                    as_buf,
                    bs_buf,
                    inner % 2,
                    inner % 3,
                    inner % 3,
                    a_desc,
                    b_desc,
                    as_desc,
                    bs_desc,
                    acc0,
                    acc1,
                    dot_a,
                    dot_b,
                    B2_LOAD_LAYOUT,
                    scale_a_layout,
                    scale_a_layout,
                    scale_b_layout,
                    scale_b_load,
                    BLOCK_M,
                    BLOCK_N,
                    CTA_N,
                    True,
                    data_scale_waitcnt,
                    CLUSTERED,
                    nb_a0,
                    nb_a1,
                    nb_b_lo,
                    nb_b_hi,
                    NB_A,
                    NB_B,
                    NB_XS,
                )
        # Cleanup (0-2 pairs) unrolled at trace time, as in the small-tile kernel: a scf.for here would sit between the
        # flat warp-pipeline stages of a 1-trip main loop (canonicalized away) and the residual below, which the
        # TritonAMDGPUWarpPipeline pass rejects ("loop op cannot appear inside a warp_pipeline_stage region"; iter_max 14,
        # K = 3584). Same tiles, slots and WMMA order as the loop form.
        for cleanup_pair in gl.static_range((iter_max - 4) % 6 // 2):
            cleanup_tile = cleanup_pair * 2
            s0 = cleanup_tile % 3
            s1 = (cleanup_tile + 1) % 3
            a_desc, b_desc, as_desc, bs_desc, acc0, acc1 = _consume_and_refill(
                a_buf,
                b_buf,
                as_buf,
                bs_buf,
                0,
                s0,
                s0,
                a_desc,
                b_desc,
                as_desc,
                bs_desc,
                acc0,
                acc1,
                dot_a,
                dot_b,
                B2_LOAD_LAYOUT,
                scale_a_layout,
                scale_a_layout,
                scale_b_layout,
                scale_b_load,
                BLOCK_M,
                BLOCK_N,
                CTA_N,
                True,
                data_scale_waitcnt,
                CLUSTERED,
                nb_a0,
                nb_a1,
                nb_b_lo,
                nb_b_hi,
                NB_A,
                NB_B,
                NB_XS,
            )
            a_desc, b_desc, as_desc, bs_desc, acc0, acc1 = _consume_and_refill(
                a_buf,
                b_buf,
                as_buf,
                bs_buf,
                1,
                s1,
                s1,
                a_desc,
                b_desc,
                as_desc,
                bs_desc,
                acc0,
                acc1,
                dot_a,
                dot_b,
                B2_LOAD_LAYOUT,
                scale_a_layout,
                scale_a_layout,
                scale_b_layout,
                scale_b_load,
                BLOCK_M,
                BLOCK_N,
                CTA_N,
                True,
                data_scale_waitcnt,
                CLUSTERED,
                nb_a0,
                nb_a1,
                nb_b_lo,
                nb_b_hi,
                NB_A,
                NB_B,
                NB_XS,
            )
        residual = iter_max - 4
        s0 = residual % 3
        s1 = (residual + 1) % 3
        a_desc, b_desc, as_desc, bs_desc, acc0, acc1 = _consume_and_refill(
            a_buf,
            b_buf,
            as_buf,
            bs_buf,
            0,
            s0,
            s0,
            a_desc,
            b_desc,
            as_desc,
            bs_desc,
            acc0,
            acc1,
            dot_a,
            dot_b,
            B2_LOAD_LAYOUT,
            scale_a_layout,
            scale_a_layout,
            scale_b_layout,
            scale_b_load,
            BLOCK_M,
            BLOCK_N,
            CTA_N,
            True,
            data_scale_waitcnt,
            CLUSTERED,
            nb_a0,
            nb_a1,
            nb_b_lo,
            nb_b_hi,
            NB_A,
            NB_B,
            NB_XS,
        )
        a_desc, b_desc, as_desc, bs_desc, acc0, acc1 = _consume_and_refill(
            a_buf,
            b_buf,
            as_buf,
            bs_buf,
            1,
            s1,
            s1,
            a_desc,
            b_desc,
            as_desc,
            bs_desc,
            acc0,
            acc1,
            dot_a,
            dot_b,
            B2_LOAD_LAYOUT,
            scale_a_layout,
            scale_a_layout,
            scale_b_layout,
            scale_b_load,
            BLOCK_M,
            BLOCK_N,
            CTA_N,
            False,
            data_scale_waitcnt,
            CLUSTERED,
            nb_a0,
            nb_a1,
            nb_b_lo,
            nb_b_hi,
            NB_A,
            NB_B,
            NB_XS,
        )
        tdm.async_wait(3)
        acc0, acc1 = _consume_tail(
            a_buf,
            b_buf,
            as_buf,
            bs_buf,
            0,
            (iter_max - 2) % 3,
            acc0,
            acc1,
            dot_a,
            dot_b,
            B2_LOAD_LAYOUT,
            scale_a_layout,
            scale_a_layout,
            scale_b_layout,
            scale_b_load,
            BLOCK_M,
            BLOCK_N,
            CTA_N,
            nb_a0,
            nb_a1,
            nb_b_lo,
            nb_b_hi,
            NB_A,
            NB_B,
            NB_XS,
        )
        tdm.async_wait(0)
        acc0, acc1 = _consume_tail(
            a_buf,
            b_buf,
            as_buf,
            bs_buf,
            1,
            (iter_max - 1) % 3,
            acc0,
            acc1,
            dot_a,
            dot_b,
            B2_LOAD_LAYOUT,
            scale_a_layout,
            scale_a_layout,
            scale_b_layout,
            scale_b_load,
            BLOCK_M,
            BLOCK_N,
            CTA_N,
            nb_a0,
            nb_a1,
            nb_b_lo,
            nb_b_hi,
            NB_A,
            NB_B,
            NB_XS,
        )
    if CLUSTERED:
        gl.amd.cdna5.cluster.arrive()
        gl.amd.cdna5.cluster.wait()
    a_buf._keep_alive()
    b_buf._keep_alive()
    as_buf._keep_alive()
    bs_buf._keep_alive()
    tm = pid_m * CTA_M  # first 256x256 tile of this (cluster) tile, in 256-tile units
    tn = pid_n * CTA_N
    # epilogue: upstream _tdm_store_split_n2 (one LDS buffer, two N halves), optional beta = 1 read-add
    cta_m: gl.constexpr = 256
    cta_n: gl.constexpr = 256
    half_n: gl.constexpr = 128
    shared_layout: gl.constexpr = gl.PaddedSharedLayout.with_identity_for(
        [[half_n, 8]], [CTA_M, CTA_N, cta_m, half_n], [3, 2, 1, 0], OUTPUT_CGA_LAYOUT
    )
    shared = gl.allocate_shared_memory(c_ptr.type.element_ty, [CTA_M, CTA_N, cta_m, half_n], shared_layout)
    if SPLIT_AXIS != 0:
        # Split-output epilogue hook: C is the concatenation of two
        # row-major outputs along M (SPLIT_AXIS 1) or N (SPLIT_AXIS 2): rows / cols [0, SPLIT0) go to c_ptr
        # (stride_cm), the rest to c1_ptr (stride_c1m). SPLIT0 % 256 == 0, so a 256x256 tile lies in exactly one
        # output; only the store descriptor and the tile coordinate change, the accumulators are untouched.
        # Sign-scheme output sign (NB_OUT): the row / column keys index the unsplit GEMM (same masks as below).
        if NB_OUT:
            snb_r, snb_c0, snb_c1 = _nb_out_masks(pid_m, pid_n, nb_key_a, nb_key_b, nb_glob, WMMA_LAYOUT, BLOCK_M,
                                                  BLOCK_N, NB_ROWS, nb_sg, NB_TS)
        else:
            snb_r = 0
            snb_c0 = 0
            snb_c1 = 0
        _store_split(
            c_ptr,
            c1_ptr,
            shared,
            shared_layout,
            tm,
            tn,
            M,
            N,
            stride_cm,
            stride_c1m,
            SPLIT_AXIS,
            SPLIT0,
            acc0,
            acc1,
            WMMA_LAYOUT,
            ACCUM,
            CTA_M,
            CTA_N,
            snb_r,
            snb_c0,
            snb_c1,
            NB_OUT,
        )
    else:
        desc = tdm.make_tensor_descriptor(
            base=c_ptr,
            shape=(M // cta_m, N // cta_n, cta_m, cta_n),
            strides=(cta_m * stride_cm, cta_n * stride_cn, stride_cm, stride_cn),
            block_shape=(CTA_M, CTA_N, cta_m, half_n),
            layout=shared_layout,
        )
        # two LDS staging buffers (the operand ring is dead here, 2 x ~70 KB fit): half 1 is written to LDS while
        # half 0's TDM store is in flight; one wait at the end. Same values, same rounding.
        shared1 = gl.allocate_shared_memory(
            c_ptr.type.element_ty, [CTA_M, CTA_N, cta_m, half_n], shared_layout
        )
        if NB_OUT:
            nb_im = pid_m * BLOCK_M + gl.arange(0, BLOCK_M, layout=gl.SliceLayout(1, WMMA_LAYOUT))
            nb_jo = gl.arange(0, BLOCK_N // 2, layout=gl.SliceLayout(0, WMMA_LAYOUT))
            nb_no = pid_n * BLOCK_N + (nb_jo // 128) * 256 + nb_jo % 128
            if NB_ROWS:
                nb_r = _nb_hash_bit(nb_im, nb_key_a) ^ nb_glob
                nb_c0 = _nb_hash_bit(nb_no, nb_key_b)
            elif NB_TS:
                nb_r = nb_im * 0 + (nb_glob ^ nb_sg)  # Scheme 4: -S1(-A) on sigma = -1 tiles
                nb_c0 = nb_no * 0
            else:
                nb_r = nb_im * 0 + nb_glob
                nb_c0 = nb_no * 0
            _store_half(c_ptr, desc, shared, tm, tn, 0, stride_cm, stride_cn, acc0, WMMA_LAYOUT, ACCUM, CTA_M, CTA_N,
                        nb_r, nb_c0, NB_OUT)
            if NB_ROWS:
                nb_c1 = _nb_hash_bit(nb_no + 128, nb_key_b)
            else:
                nb_c1 = nb_c0
            _store_half(c_ptr, desc, shared1, tm, tn, 1, stride_cm, stride_cn, acc1, WMMA_LAYOUT, ACCUM, CTA_M, CTA_N,
                        nb_r, nb_c1, NB_OUT)
        else:
            _store_half(c_ptr, desc, shared, tm, tn, 0, stride_cm, stride_cn, acc0, WMMA_LAYOUT, ACCUM, CTA_M, CTA_N)
            _store_half(c_ptr, desc, shared1, tm, tn, 1, stride_cm, stride_cn, acc1, WMMA_LAYOUT, ACCUM, CTA_M, CTA_N)
        tdm.async_wait(0)
        shared1._keep_alive()


@gluon.jit(do_not_specialize=["nb_key_a", "nb_key_b", "nb_glob"])
def dsv4up_gemm_kernel(
    a_ptr,
    b_ptr,
    c_ptr,
    a_scale_ptr,
    b_scale_ptr,
    M: gl.constexpr,
    N: gl.constexpr,
    K: gl.constexpr,
    stride_am: gl.constexpr,
    stride_bn: gl.constexpr,
    stride_cm: gl.constexpr,
    stride_scale_a: gl.constexpr,
    stride_scale_b: gl.constexpr,
    GRID_MN: gl.constexpr,
    SHARED_LAYOUT_A: gl.constexpr,
    SHARED_LAYOUT_B2: gl.constexpr,
    SHARED_SCALE_A: gl.constexpr,
    SHARED_SCALE_B: gl.constexpr,
    WMMA_LAYOUT: gl.constexpr,
    LOAD_WMMA_LAYOUT: gl.constexpr,
    B2_LOAD_LAYOUT: gl.constexpr,
    OUTPUT_CGA_LAYOUT: gl.constexpr,
    BLOCK_M: gl.constexpr,
    BLOCK_N: gl.constexpr,
    CTA_M: gl.constexpr,
    CTA_N: gl.constexpr,
    ACCUM: gl.constexpr,
    GROUP_M: gl.constexpr = 4,
    NUMBUG_CNEG: gl.constexpr = 0,  # sign scheme: selects the compile that gets C-neg on every WMMA (ops/scheme2.py)
    nb_key_a=0,  # sign-scheme fused signs (NUMBUG_S3_FUSED): int32 bits of scheme2.key(c, "A" / "B"), output sign bit
    nb_key_b=0,
    nb_glob=0,
    NB_ROWS: gl.constexpr = 0,
    NB_ALT: gl.constexpr = 0,
    NB_OUT: gl.constexpr = 0,
    NB_OPS: gl.constexpr = 1,  # 1: XOR the operand signs in-kernel; 0: operands arrive signed (producer-fused)
    nb_seed_ptr=None,  # Scheme 4 (NB_TS): int32 device seed (XORed into nb_key_a; graph replays read the new value)
    NB_TS: gl.constexpr = 0,  # Scheme 4: 1 = random sign per program tile (one main loop, runtime A masks); 3 = one
    # sign per launch; 2 / 4 = two-loop perf controls (see _gemm_tile)
    NB_XS: gl.constexpr = 0,  # A XOR site: 0 = load stage (default), 1 = compute stage (perf comparison)
    NB_TSH: gl.constexpr = 0,  # Scheme 4 (NB_TS=1) tile sign from the operand content (PRIMUS_TURBO_S4_SIGN=hash):
    # nb_key_a = the role key, nb_seed_ptr unused (see _gemm_tile)
):
    gl.static_assert((NB_ALT == 0 and NB_TS == 0) or NUMBUG_CNEG == 1,
                     "sign scheme: NB_ALT / NB_TS need the C-neg compile")
    pid_m, pid_n = _get_xcd_swizzled_pids(M, N, BLOCK_M, BLOCK_N, GRID_MN, 8, GROUP_M)
    _gemm_tile(
        pid_m,
        pid_n,
        a_ptr,
        b_ptr,
        c_ptr,
        a_scale_ptr,
        b_scale_ptr,
        M,
        N,
        K,
        stride_am,
        stride_bn,
        stride_cm,
        stride_scale_a,
        stride_scale_b,
        ACCUM,
        SHARED_LAYOUT_A,
        SHARED_LAYOUT_B2,
        SHARED_SCALE_A,
        SHARED_SCALE_B,
        WMMA_LAYOUT,
        LOAD_WMMA_LAYOUT,
        B2_LOAD_LAYOUT,
        OUTPUT_CGA_LAYOUT,
        BLOCK_M,
        BLOCK_N,
        CTA_M,
        CTA_N,
        nb_key_a=nb_key_a,
        nb_key_b=nb_key_b,
        nb_glob=nb_glob,
        NB_ROWS=NB_ROWS,
        NB_ALT=NB_ALT,
        NB_OUT=NB_OUT,
        NB_OPS=NB_OPS,
        nb_seed_ptr=nb_seed_ptr,
        NB_TS=NB_TS,
        NB_XS=NB_XS,
        NB_TSH=NB_TSH,
    )


@gluon.jit(do_not_specialize=["nb_key_a", "nb_key_b", "nb_glob"])
def dsv4up_split_kernel(
    a_ptr,
    b_ptr,
    c_ptr,
    a_scale_ptr,
    b_scale_ptr,
    c1_ptr,
    M: gl.constexpr,
    N: gl.constexpr,
    K: gl.constexpr,
    stride_am: gl.constexpr,
    stride_bn: gl.constexpr,
    stride_cm: gl.constexpr,
    stride_c1m: gl.constexpr,
    stride_scale_a: gl.constexpr,
    stride_scale_b: gl.constexpr,
    GRID_MN: gl.constexpr,
    SHARED_LAYOUT_A: gl.constexpr,
    SHARED_LAYOUT_B2: gl.constexpr,
    SHARED_SCALE_A: gl.constexpr,
    SHARED_SCALE_B: gl.constexpr,
    WMMA_LAYOUT: gl.constexpr,
    LOAD_WMMA_LAYOUT: gl.constexpr,
    B2_LOAD_LAYOUT: gl.constexpr,
    OUTPUT_CGA_LAYOUT: gl.constexpr,
    BLOCK_M: gl.constexpr,
    BLOCK_N: gl.constexpr,
    CTA_M: gl.constexpr,
    CTA_N: gl.constexpr,
    ACCUM: gl.constexpr,
    SPLIT_AXIS: gl.constexpr,
    SPLIT0: gl.constexpr,
    GROUP_M: gl.constexpr = 4,
    NUMBUG_CNEG: gl.constexpr = 0,  # sign scheme: selects the C-neg compile (ops/scheme2.py), as dsv4up_gemm_kernel
    nb_key_a=0,  # sign-scheme fused signs (as dsv4up_gemm_kernel: runtime int32 args, 0 in a plain launch)
    nb_key_b=0,
    nb_glob=0,
    NB_ROWS: gl.constexpr = 0,
    NB_ALT: gl.constexpr = 0,
    NB_OUT: gl.constexpr = 0,
    NB_OPS: gl.constexpr = 1,
    nb_seed_ptr=None,
    NB_TS: gl.constexpr = 0,
    NB_XS: gl.constexpr = 0,  # A XOR site: 0 = load stage (default), 1 = compute stage (perf comparison)
    NB_TSH: gl.constexpr = 0,  # Scheme 4 (NB_TS=1) tile sign from the operand content (PRIMUS_TURBO_S4_SIGN=hash):
    # nb_key_a = the role key, nb_seed_ptr unused (see _gemm_tile)
):
    # dsv4up_gemm_kernel (same tile order and main loop) whose C is split into two outputs, see _store_split.
    gl.static_assert((NB_ALT == 0 and NB_TS == 0) or NUMBUG_CNEG == 1,
                     "sign scheme: NB_ALT / NB_TS need the C-neg compile")
    pid_m, pid_n = _get_xcd_swizzled_pids(M, N, BLOCK_M, BLOCK_N, GRID_MN, 8, GROUP_M)
    _gemm_tile(
        pid_m,
        pid_n,
        a_ptr,
        b_ptr,
        c_ptr,
        a_scale_ptr,
        b_scale_ptr,
        M,
        N,
        K,
        stride_am,
        stride_bn,
        stride_cm,
        stride_scale_a,
        stride_scale_b,
        ACCUM,
        SHARED_LAYOUT_A,
        SHARED_LAYOUT_B2,
        SHARED_SCALE_A,
        SHARED_SCALE_B,
        WMMA_LAYOUT,
        LOAD_WMMA_LAYOUT,
        B2_LOAD_LAYOUT,
        OUTPUT_CGA_LAYOUT,
        BLOCK_M,
        BLOCK_N,
        CTA_M,
        CTA_N,
        c1_ptr,
        stride_c1m,
        SPLIT_AXIS,
        SPLIT0,
        nb_key_a=nb_key_a,
        nb_key_b=nb_key_b,
        nb_glob=nb_glob,
        NB_ROWS=NB_ROWS,
        NB_ALT=NB_ALT,
        NB_OUT=NB_OUT,
        NB_OPS=NB_OPS,
        nb_seed_ptr=nb_seed_ptr,
        NB_TS=NB_TS,
        NB_XS=NB_XS,
        NB_TSH=NB_TSH,
    )


def shape_supported(M, N, K):
    """cluster = 1 constraints: 256x256 CTA tile, BK256 with an even trip count >= 4."""
    return M > 0 and N > 0 and M % TILE == 0 and N % TILE == 0 and K >= 1024 and K % 512 == 0


_LAYOUTS = {}


def _layouts(cluster):
    lay = _LAYOUTS.get(cluster)
    if lay is None:
        lay = _LAYOUTS[cluster] = build_layouts(cluster)
    return lay


_LS_LABEL = _re.compile(r"^(\d+|[A-Za-z_.$][\w.$]*):")
_LS_BR2 = _re.compile(r"^(\s*)br i1 (%[\w.]+), label %([\w.]+), label %([\w.]+)(.*)$")
_LS_BR1 = _re.compile(r"^\s*br label %([\w.]+)")
LOCKSTEP_STATS = {"kernels": 0, "sites": 0}


def _lockstep_llir(ll: str) -> str:
    """Drop the warp-pipeline phase shift of the dsv4up kernels (LLVM IR, before codegen).

    Triton lowers a warp-pipelined loop with a conditional extra s_barrier for warps 4-7 in front of it (and one for
    warps 0-3 after it), so the two warp groups run one barrier phase apart. On gfx1250, a KFD queue eviction (CWSR
    context save / restore) of such a kernel while TDM loads are in flight corrupts results (stale LDS stages, rarely a
    single accumulator VGPR). With the shift removed, all 8 warps pass the same barriers in lockstep; the per-output K
    order and WMMA sequence are unchanged, so the bits are identical. Each conditional barrier is a branch around a
    block holding only ``llvm.amdgcn.s.barrier`` and is replaced by an unconditional branch past it."""
    if "@dsv4up_gemm_kernel" not in ll and "@dsv4up_split_kernel" not in ll:
        return ll
    lines = ll.split("\n")
    blocks, cur = {}, None
    for line in lines:
        m = _LS_LABEL.match(line)
        if m:
            cur = m.group(1)
            blocks[cur] = []
            continue
        if line.startswith("}"):
            cur = None
        elif cur is not None and line.strip() and not line.strip().startswith(";"):
            blocks[cur].append(line.strip())
    lone = {}
    for b, ins in blocks.items():
        if len(ins) == 2 and ins[0].startswith("tail call void @llvm.amdgcn.s.barrier()") and _LS_BR1.match(ins[1]):
            lone[b] = _LS_BR1.match(ins[1]).group(1)
    n = 0
    for i, line in enumerate(lines):
        m = _LS_BR2.match(line)
        if not m:
            continue
        ind, _c, t, f, rest = m.groups()
        for bar, other in ((t, f), (f, t)):
            if lone.get(bar) == other:
                lines[i] = f"{ind}br label %{other}{rest}"
                n += 1
                break
    LOCKSTEP_STATS["kernels"] += 1
    LOCKSTEP_STATS["sites"] += n
    _lockstep_check(n)
    return "\n".join(lines)


_LS_LOGGED = set()


def _lockstep_check(n):
    """Site count of _lockstep_llir. Plain, Scheme 1 and Scheme 4 (NB_TS 1 / 3: the same single main loop) dsv4up /
    split kernels have a positive even count (2 at cluster 1); none or an odd count there means this Triton lowers the
    warp pipeline differently (warning). The two-loop Scheme 4 perf controls (NB_TS 2 / 4) have none: their loop
    copies run without the warp-pipeline phase shift, so all 8 warps already pass the same unconditional barrier
    sequence (0 is logged once at debug level). An odd count in a Scheme 4 compile raises."""
    from primus_turbo.pytorch.ops import scheme2 as _s2

    s4 = bool(_s2.TILE and _s2._CNEG_COMPILING)
    if n % 2 == 0 and (n > 0 or s4):
        if n == 0 and "s4" not in _LS_LOGGED:
            import logging

            _LS_LOGGED.add("s4")
            logging.getLogger(__name__).debug("dsv4up lockstep: Scheme 4 kernel, no warp-pipeline phase-shift "
                                              "barriers to remove")
        return
    msg = (f"dsv4up lockstep: found {n} warp-pipeline phase-shift barriers (expected a positive even count); the "
           "kernel may not be eviction-safe with this Triton")
    if s4:
        raise RuntimeError("numbug Scheme 4: " + msg)
    import warnings

    warnings.warn(msg)


def _install_lockstep():
    import primus_turbo.common.envs as envs

    if envs.PRIMUS_TURBO_GEMM_EVICT_SAFE:
        from primus_turbo import triton_stage_hooks

        triton_stage_hooks.register_llir("dsv4up_lockstep_v1", _lockstep_llir)


_install_lockstep()


# CWSR-safe TDM issue (v_nop after / duplicate of every TDM): primus_turbo.gluon.tdm_cwsr, an amdgcn-stage hook
# registered on import (PRIMUS_TURBO_GEMM_TDM_VNOP default on, _DUP opt-in).
from primus_turbo.gluon import tdm_cwsr as _tdm_cwsr  # noqa: E402,F401


def cluster_of(M, N, K, split_axis=0, s0=0, cluster=None):
    """CTA cluster edge c (1, 2 or 4) for a dsv4up launch: c x c CTAs of 256x256 share one (256c)x(256c) output tile
    and TDM-multicast A across a cluster row / B across a cluster column (less L2 traffic). Needs M, N (and a split
    point) % 256c and at least PRIMUS_TURBO_DSV4UP_CLUSTER_MIN_CTAS (256) 256x256 tiles, otherwise the next smaller edge
    (small grids lose more to the coarser tile than they gain from the multicast). Same per-output K order and WMMA
    sequence for every c, so the bits are identical. ``cluster`` / PRIMUS_TURBO_DSV4UP_CLUSTER (default 2): preferred
    edge, 1 = one CTA per tile (the old kernel). PRIMUS_TURBO_GEMM_EVICT_SAFE=1 forces 1."""
    import primus_turbo.common.envs as envs

    c = int(envs.PRIMUS_TURBO_DSV4UP_CLUSTER) if cluster is None else cluster
    c = c if c in (1, 2, 4) and not envs.PRIMUS_TURBO_GEMM_EVICT_SAFE else 1
    min_ctas = envs.PRIMUS_TURBO_DSV4UP_CLUSTER_MIN_CTAS
    while c > 1:
        e = TILE * c
        if M % e == 0 and N % e == 0 and (M // TILE) * (N // TILE) >= min_ctas and (not split_axis or s0 % e == 0):
            break
        c //= 2
    return c


def build_layouts(cluster=1):
    """Upstream make_mxfp8_case layout construction for the 256x256x256 CTA tile, cluster x cluster CTAs (1 or 2;
    a 2x2 cluster multicasts A across a cluster row and B across a cluster column through TDM)."""
    assert cluster in (1, 2, 4), cluster
    tile, block_k = TILE, BLOCK_K
    block_m = block_n = tile * cluster
    if cluster == 1:
        cga = []
        output_cga = tuple()
    else:
        from triton._C.libtriton.gluon_ir import make_cga_layout

        cga = make_cga_layout([cluster, cluster], [cluster, cluster], [0, 1])
        output_cga = tuple(tuple(basis) + (0, 0) for basis in cga)
    slice_n = tile // 2
    local_a = gl.PaddedSharedLayout.with_identity_for([[block_k, 16]], [block_m, block_k], [1, 0])
    local_b = gl.PaddedSharedLayout.with_identity_for([[block_k, 16]], [block_n, block_k], [1, 0])
    _, _, local_wmma = gl.amd.cdna5.make_partitioned_dot_layouts(
        block_m,
        block_n,
        local_a,
        local_b,
        8,
        [16, 16, 128],
        a_transposed=False,
        b_transposed=True,
        slice_m=tile,
        slice_n=slice_n,
    )
    load_wmma = gl.amd.AMDWMMALayout(
        3, local_wmma.transposed, local_wmma.warp_bases, local_wmma.reg_bases, local_wmma.instr_shape, cga
    )
    dot_a = gl.DotOperandLayout(0, load_wmma, 16)
    dot_b = gl.DotOperandLayout(1, load_wmma, 16)
    cga_a = dot_a.cga_layout
    cga_b = tuple((basis[1], basis[0]) for basis in dot_b.cga_layout)
    padded_a = gl.PaddedSharedLayout.with_identity_for([[block_k, 16]], [block_m, block_k], [1, 0], cga_a)
    padded_b = gl.PaddedSharedLayout.with_identity_for([[block_k, 16]], [block_n, block_k], [1, 0], cga_b)
    shared_a, shared_b, _ = gl.amd.cdna5.make_partitioned_dot_layouts(
        tile,
        tile,
        padded_a,
        padded_b,
        8,
        [16, 16, 128],
        a_transposed=False,
        b_transposed=True,
        slice_m=tile,
        slice_n=slice_n,
    )
    packed_n = block_n // 2
    local_b = gl.PaddedSharedLayout.with_identity_for([[256, 16]], [packed_n, 256], [1, 0])
    _, _, local_wmma = gl.amd.cdna5.make_partitioned_dot_layouts(
        block_m,
        packed_n,
        local_a,
        local_b,
        8,
        [16, 16, 128],
        a_transposed=False,
        b_transposed=True,
        slice_m=tile,
        slice_n=slice_n,
    )
    wmma = gl.amd.AMDWMMALayout(
        3, local_wmma.transposed, local_wmma.warp_bases, local_wmma.reg_bases, local_wmma.instr_shape, cga
    )
    shared_as = gl.PaddedSharedLayout.with_identity_for([[256, 8]], [block_m // 128, 1024], [1, 0], cga_a)
    shared_bs = gl.PaddedSharedLayout.with_identity_for([[256, 8]], [block_n // 128, 1024], [1, 0], cga_b)
    inner = shared_b.partition_layout
    parent_cga = tuple((basis[0], 0, basis[1]) for basis in inner.cga_layout)
    padded = gl.PaddedSharedLayout.with_identity_for([[256, 16]], [cluster, 64, 256], [2, 1, 0], parent_cga)
    b2_shared = PartitionedSharedLayout(2, 2, 1, padded)
    b2_load = gl.DistributedLinearLayout(
        reg_bases=[
            [1, 0, 0],
            [2, 0, 0],
            [4, 0, 0],
            [8, 0, 0],
            [32, 0, 0],
            [64, 0, 0],
            [0, 0, 16],
            [0, 0, 32],
        ],
        lane_bases=[[0, 0, 1], [0, 0, 2], [0, 0, 4], [0, 0, 8], [16, 0, 0]],
        warp_bases=[[0, 0, 64], [0, 0, 0], [0, 0, 0]],
        block_bases=[[0, 0, 0]] * (cluster.bit_length() - 1) + [[0, 1 << i, 0] for i in range(cluster.bit_length() - 1)],
        shape=[128, cluster, 128],
    )
    return dict(
        SHARED_LAYOUT_A=shared_a,
        SHARED_LAYOUT_B2=b2_shared,
        SHARED_SCALE_A=shared_as,
        SHARED_SCALE_B=shared_bs,
        WMMA_LAYOUT=wmma,
        LOAD_WMMA_LAYOUT=load_wmma,
        B2_LOAD_LAYOUT=b2_load,
        OUTPUT_CGA_LAYOUT=output_cga,
        BLOCK_M=block_m,
        BLOCK_N=block_n,
        CTA_M=cluster,
        CTA_N=cluster,
    )


# (M, N, K, stride_am, stride_bn, stride_cm, c dtype, accumulate) -> launch kwargs (static compile per key)
_PLANS = {}


def _plan(M, N, K, sam, sbn, scm, cdt, accum, cluster=1, group_m=4):
    key = (M, N, K, sam, sbn, scm, cdt, accum, cluster, group_m)
    p = _PLANS.get(key)
    if p is None:
        lay = _layouts(cluster)
        grid_mn = (M // (TILE * cluster)) * (N // (TILE * cluster))
        p = (
            (grid_mn,),
            dict(
                M=M,
                N=N,
                K=K,
                stride_am=sam,
                stride_bn=sbn,
                stride_cm=scm,
                stride_scale_a=K // 32 * 128,
                stride_scale_b=K // 32 * 128,
                GRID_MN=grid_mn,
                ACCUM=accum,
                GROUP_M=group_m,
                num_warps=8,
                waves_per_eu=2,
                num_ctas=cluster * cluster,
                **lay,
            ),
        )
        _PLANS[key] = p
    return p


from primus_turbo import triton_fast_launch as _FL

_FL_GEMM = []
_FL_GEMM_RUNTIME = ("nb_key_a", "nb_key_b", "nb_glob")  # do_not_specialize ints of dsv4up_gemm_kernel


def _fl_gemm(grid, skey, args, kwargs):
    # PRIMUS_TURBO_FAST_LAUNCH=1 launch. _PLANS entries are never removed, so id(kw) is a stable identity of the
    # constexpr / layout kwargs of a plan.
    if not _FL_GEMM:
        _FL_GEMM.append(_FL.FastLaunch(dsv4up_gemm_kernel, runtime=_FL_GEMM_RUNTIME))
    _FL_GEMM[0](grid, skey, args, kwargs)


_S4_CL_LOGGED = set()


def _s4_cluster_note(cl):
    """Scheme 4 draws one tile sign per program tile, so at cluster c > 1 the c x c 256x256 tiles of a cluster share
    the sign of their top-left tile and the output bits differ from cluster 1 (the canonical 256x256 map, e.g.
    PRIMUS_TURBO_GEMM_EVICT_SAFE=1). Same distribution, other bits: logged once per edge, not an error."""
    if cl not in _S4_CL_LOGGED:
        _S4_CL_LOGGED.add(cl)
        print(f"[numbug] Scheme 4 on dsv4up at cluster {cl}: one tile sign per {256 * cl}x{256 * cl} cluster tile; "
              "the bits differ from a cluster-1 run (PRIMUS_TURBO_GEMM_EVICT_SAFE=1 / PRIMUS_TURBO_DSV4UP_CLUSTER=1)",
              flush=True)


def dsv4up_gemm(a, b, a_packed, b_packed, out=None, out_dtype=torch.bfloat16, accumulate=False, cluster=None, group_m=4,
                nb=None):
    """C[M,N] = A[M,K] . B[N,K]^T; a/b fp8 e4m3 K-contiguous; *_packed from gemm_fp8blk_utils (contiguous
    [rows/128, K*4] uint8). accumulate=True: out += A.B^T (fp32 add, one rounding into out's dtype)."""
    M, K = a.shape
    N = b.shape[0]
    assert shape_supported(M, N, K), (M, N, K)
    assert b.shape[1] == K and a.stride(1) == 1 and b.stride(1) == 1
    assert a_packed.shape == (M // 128, K * 4) and b_packed.shape == (N // 128, K * 4)
    assert a_packed.is_contiguous() and b_packed.is_contiguous()
    # accumulate == 2 (dX fan-in): C = bf16(product) + old C in fp32, one rounding -- torch's bf16 add
    acc_mode = 2 if (not isinstance(accumulate, bool) and accumulate == 2) else bool(accumulate)
    if out is None:
        assert not accumulate
        out = torch.empty((M, N), dtype=out_dtype, device=a.device)
    assert tuple(out.shape) == (M, N) and out.stride(1) == 1
    cl = cluster_of(M, N, K, cluster=cluster)
    grid, kw = _plan(M, N, K, a.stride(0), b.stride(0), out.stride(0), out.dtype, acc_mode, cl, group_m)
    from primus_turbo.pytorch.ops import scheme2 as _s2

    _s2.guard("dsv4up_gemm")
    cn = int(_s2.CNEG_NOW)
    _s2._CNEG_COMPILING = cn  # read by the LLVM-IR hook if this launch compiles
    try:  # reset even when the compile / launch raises: a stale 1 would C-negate the next plain compile
        if nb:  # sign-scheme fused signs (scheme2.dense_gemm): runtime keys / glob + constexpr flags; with
            # accumulate the epilogue unsigns the fp32 accumulator before the old C is added
            if cl > 1 and nb.get("NB_TS"):
                _s4_cluster_note(cl)
            if nb.get("NB_TSH"):
                _s2.check_hash_operands("dsv4up_gemm", a, b, a_packed, b_packed)
            if _FL.ENABLED:
                # static key: every nb entry except the per-call runtime ints (all constexpr flags, e.g. NB_OPS)
                skey = (id(kw), cn) + tuple(
                    (k, v) for k, v in nb.items() if k not in _FL_GEMM_RUNTIME + ("nb_seed_ptr",)
                )
                _fl_gemm(grid, skey, (a, b, out, a_packed, b_packed), dict(NUMBUG_CNEG=cn, **nb, **kw))
            else:
                dsv4up_gemm_kernel[grid](a, b, out, a_packed, b_packed, NUMBUG_CNEG=cn, **nb, **kw)
        elif _FL.ENABLED:
            _fl_gemm(grid, (id(kw), cn), (a, b, out, a_packed, b_packed), dict(NUMBUG_CNEG=cn, **kw))
        else:
            dsv4up_gemm_kernel[grid](a, b, out, a_packed, b_packed, NUMBUG_CNEG=cn, **kw)
    finally:
        _s2._CNEG_COMPILING = 0
    return out


_SPLIT_PLANS = {}


def dsv4up_gemm_split(a, b, a_packed, b_packed, out0, out1, axis, accumulate=False, cluster=None, nb=None):
    """One dsv4up GEMM C[M,N] = A[M,K] . B[N,K]^T whose C is two separate row-major outputs (split-output
    epilogue): axis "n" -> out0 [M, N0], out1 [M, N - N0] (columns); axis "m" -> out0 [M0, N], out1 [M - M0, N]
    (rows). The split point (N0 / M0) is a multiple of 256, so every 256x256 tile is stored whole into one output; the
    tiles' accumulators are exactly dsv4up_gemm's (same main loop), so each output has the bits of the GEMM restricted
    to its rows / columns. accumulate: beta 1 into both outputs (same dtype; 2: as dsv4up_gemm). nb: sign-scheme
    fused signs (as dsv4up_gemm; the output sign is indexed by the unsplit GEMM's rows / columns)."""
    from primus_turbo.pytorch.ops import scheme2 as _s2

    _s2.guard("dsv4up_gemm_split")
    M, K = a.shape
    N = b.shape[0]
    assert shape_supported(M, N, K), (M, N, K)
    assert b.shape[1] == K and a.stride(1) == 1 and b.stride(1) == 1
    assert a_packed.shape == (M // 128, K * 4) and b_packed.shape == (N // 128, K * 4)
    assert a_packed.is_contiguous() and b_packed.is_contiguous()
    assert out0.dtype == out1.dtype and out0.stride(1) == 1 and out1.stride(1) == 1
    if axis == "n":
        s0 = out0.shape[1]
        assert out0.shape[0] == M and out1.shape[0] == M and s0 + out1.shape[1] == N, (
            out0.shape,
            out1.shape,
            M,
            N,
        )
        ax = 2
    else:
        s0 = out0.shape[0]
        assert out0.shape[1] == N and out1.shape[1] == N and s0 + out1.shape[0] == M, (
            out0.shape,
            out1.shape,
            M,
            N,
        )
        ax = 1
    assert 0 < s0 and s0 % TILE == 0, s0
    # accumulate == 2: as dsv4up_gemm (product rounded to the outputs' dtype first, then the add of torch)
    acc_mode = 2 if (not isinstance(accumulate, bool) and accumulate == 2) else bool(accumulate)
    for t in (a, b, a_packed, b_packed, out0, out1):  # never hand the kernel a null / foreign address
        assert t.is_cuda and t.data_ptr() != 0 and t.device == a.device, "dsv4up split: bad operand"
    cl = cluster_of(M, N, K, ax, s0, cluster=cluster)
    key = (
        M,
        N,
        K,
        a.stride(0),
        b.stride(0),
        out0.stride(0),
        out1.stride(0),
        out0.dtype,
        acc_mode,
        ax,
        s0,
        cl,
    )
    p = _SPLIT_PLANS.get(key)
    if p is None:
        lay = _layouts(cl)
        grid_mn = (M // (TILE * cl)) * (N // (TILE * cl))
        p = (
            (grid_mn,),
            dict(
                M=M,
                N=N,
                K=K,
                stride_am=a.stride(0),
                stride_bn=b.stride(0),
                stride_cm=out0.stride(0),
                stride_c1m=out1.stride(0),
                stride_scale_a=K // 32 * 128,
                stride_scale_b=K // 32 * 128,
                GRID_MN=grid_mn,
                ACCUM=acc_mode,
                SPLIT_AXIS=ax,
                SPLIT0=s0,
                num_warps=8,
                waves_per_eu=2,
                num_ctas=cl * cl,
                **lay,
            ),
        )
        _SPLIT_PLANS[key] = p
    grid, kw = p
    cn = int(_s2.CNEG_NOW)
    if cn or nb:
        if nb and cl > 1 and nb.get("NB_TS"):
            _s4_cluster_note(cl)
        if nb and nb.get("NB_TSH"):
            _s2.check_hash_operands("dsv4up_gemm_split", a, b, a_packed, b_packed)
        _s2._CNEG_COMPILING = cn  # read by the LLVM-IR hook if this launch compiles
        try:  # reset even when the compile / launch raises (a stale 1 would C-negate the next plain compile)
            dsv4up_split_kernel[grid](a, b, out0, a_packed, b_packed, out1, NUMBUG_CNEG=cn, **(nb or {}), **kw)
        finally:
            _s2._CNEG_COMPILING = 0
    else:
        dsv4up_split_kernel[grid](a, b, out0, a_packed, b_packed, out1, **kw)
    return out0, out1
