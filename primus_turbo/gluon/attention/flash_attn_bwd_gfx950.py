###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""Gluon flash-attention backward for gfx950 (FP16/BF16, head dim 128).

One program owns a 256-row K/V tile of one KV head and loops over every query
row of its query-head group in 64-row outer steps of four 16-row phases:

* score and dP stream over four K32 bands; each band's Q/dO/K operands are
  read from LDS while the previous band's MFMAs run;
* dK fragments stay in AGPRs (``cd_regclass="a"``) for the whole loop, dV is
  carried in registers, and both are written once at the end;
* dQ is reduced per phase into a native-layout BF16 scratch with packed
  16-bit atomics (BF16 for FP16 inputs too: one tile's contribution can
  exceed the FP16 range), one phase late, and converted to the output layout
  afterwards;
* the joint score/dP boundary, the final V residency and the Q/dO refill
  bases go through empty inline asm so LLVM keeps the intended live ranges.

The kernel compiles with ``enable-misched=false``: the emitted order is the
source order above.  dQ is accumulated with 16-bit atomics over N/256 KV tiles:
it is not bitwise deterministic across runs (dK and dV are), and its SNR
against an FP32 reference drops about 3 dB per doubling of N (about 49 dB at
N=1024, 40 dB at N=16384; dK/dV stay near 52.6 dB for BF16 inputs).

dS = P * (dP - Delta) is an MFMA operand in the input dtype.  With FP16 inputs an
entry of dS beyond the FP16 range (about 6.5e4) becomes infinite, and dQ and dK
with it, even where the exact gradients are in range; BF16 inputs have no such
limit.

Supported inputs: ``[B, H, S, D]``-shaped tensors with unit last stride (Q, K
and dO also 16-byte aligned with strides that are multiples of 16 elements),
FP16 or BF16, head dim 128, ``S % 256 == 0``, ``Sq == Skv``, ``HQ % HK == 0``;
FP32 natural-log LSE of shape ``[B, HQ, S]``.  Each batch must fit in signed
32-bit byte offsets (2 GiB per tensor); larger batches run in chunks.
"""

import dataclasses

import torch
import triton
import triton.language as tl
from triton.experimental import gluon
from triton.experimental.gluon import language as gl
from triton.experimental.gluon.language._layouts import DotOperandLayout
from triton.experimental.gluon.language.amd import AMDMFMALayout, cdna4
from triton.experimental.gluon.language.amd.cdna4 import async_copy as cdna4_async

LOG2E = tl.constexpr(1.4426950408889634)


# ---------------------------------------------------------------------------
# Preprocess and dQ conversion kernels
# ---------------------------------------------------------------------------


@gluon.jit
def _bwd_delta(
    O,
    DO,
    Delta,
    LSE,
    LSE_LOG2,
    stride_oz,
    stride_oh,
    stride_om,
    stride_od,
    stride_doz,
    stride_doh,
    stride_dom,
    stride_dod,
    N_CTX: gl.constexpr,
    HEAD_DIM: gl.constexpr,
    BLOCK_M: gl.constexpr,
    BLOCK_D: gl.constexpr,
    SCALE_LSE: gl.constexpr = False,
    DQ_ACC=None,
):
    """Compute Delta[m] = sum_d O[m,d] * dO[m,d].

    With DQ_ACC (contiguous [B, H, N, HEAD_DIM]) also zero those dQ scratch rows.
    """
    pid_m = gl.program_id(0)
    off_h = gl.program_id(1)
    off_z = gl.program_id(2)

    num_warps: gl.constexpr = gl.num_warps()
    layout: gl.constexpr = gl.BlockedLayout(
        size_per_thread=[1, 8],
        threads_per_warp=[16, 4],
        warps_per_cta=[num_warps, 1],
        order=[1, 0],
    )
    m_layout: gl.constexpr = gl.SliceLayout(dim=1, parent=layout)
    d_layout: gl.constexpr = gl.SliceLayout(dim=0, parent=layout)
    offs_m = pid_m * BLOCK_M + gl.arange(0, BLOCK_M, layout=m_layout)
    offs_d = gl.arange(0, BLOCK_D, layout=d_layout)

    o_base = O + off_z * stride_oz + off_h * stride_oh
    do_base = DO + off_z * stride_doz + off_h * stride_doh
    if DQ_ACC is not None:
        # Exact tiles: issue the scratch zeroing first, then unmasked buffer loads.
        gl.static_assert(BLOCK_D == HEAD_DIM and N_CTX % BLOCK_M == 0)
        acc_base = DQ_ACC + ((off_z * gl.num_programs(1) + off_h) * N_CTX).to(gl.int64) * HEAD_DIM
        cdna4.buffer_store(
            gl.zeros([BLOCK_M, BLOCK_D], DQ_ACC.dtype.element_ty, layout),
            acc_base,
            (offs_m[:, None] * HEAD_DIM + offs_d[None, :]).to(gl.int32),
        )
        o = cdna4.buffer_load(
            o_base, (offs_m[:, None] * stride_om + offs_d[None, :] * stride_od).to(gl.int32)
        )
        do = cdna4.buffer_load(
            do_base, (offs_m[:, None] * stride_dom + offs_d[None, :] * stride_dod).to(gl.int32)
        )
        delta = gl.sum(o.to(gl.float32) * do.to(gl.float32), axis=1)
        stats_offsets = (off_z * gl.num_programs(1) + off_h) * N_CTX + offs_m
        gl.store(Delta + stats_offsets, delta)
        if SCALE_LSE:
            gl.store(LSE_LOG2 + stats_offsets, gl.load(LSE + stats_offsets) * LOG2E)
        return
    mask = (offs_m[:, None] < N_CTX) & (offs_d[None, :] < HEAD_DIM)
    o = gl.load(
        o_base + offs_m[:, None] * stride_om + offs_d[None, :] * stride_od,
        mask=mask,
        other=0.0,
    ).to(gl.float32)
    do = gl.load(
        do_base + offs_m[:, None] * stride_dom + offs_d[None, :] * stride_dod,
        mask=mask,
        other=0.0,
    ).to(gl.float32)
    delta = gl.sum(o * do, axis=1)
    stats_offsets = (off_z * gl.num_programs(1) + off_h) * N_CTX + offs_m
    gl.store(Delta + stats_offsets, delta, mask=offs_m < N_CTX)
    if SCALE_LSE:
        # Use one FP32 multiply by binary32 LOG2E (0x3fb8aa3b).
        # This matches the scalar LSE multiply in the main kernel.
        lse = gl.load(LSE + stats_offsets, mask=offs_m < N_CTX, other=0.0)
        gl.store(LSE_LOG2 + stats_offsets, lse * LOG2E, mask=offs_m < N_CTX)


@gluon.jit
def _bwd_dq_convert(
    DQ_ACC,
    DQ,
    stride_az,
    stride_ah,
    stride_am,
    stride_ad,
    stride_dqz,
    stride_dqh,
    stride_dqm,
    stride_dqd,
    N_CTX: gl.constexpr,
    HEAD_DIM: gl.constexpr,
    BLOCK_M: gl.constexpr,
    BLOCK_D: gl.constexpr,
    HK: gl.constexpr = 0,
    SPLIT: gl.constexpr = 1,
    DK_PART=None,
    DV_PART=None,
    DK=None,
    DV=None,
    QR_DKP=None,
    QR_DVP=None,
    stride_dkz=0,
    stride_dkh=0,
    stride_dkn=0,
    stride_dvz=0,
    stride_dvh=0,
    stride_dvn=0,
    TILES: gl.constexpr = 1,
    QR_FULL: gl.constexpr = 0,
    QR_SPLIT: gl.constexpr = 0,
    QR_X: gl.constexpr = 0,
    HKM: gl.constexpr = 0,
    RSUB: gl.constexpr = 4,
):
    """Convert the native dQ scratch to the output layout.

    With DK_PART/DV_PART, programs with head index < HK * RSUB instead reduce
    the SPLIT contiguous [B, HK * SPLIT, N, D] dK/dV partials of KV head
    index // RSUB in a fixed order (one launch for both epilogues; the heavier
    reductions are dispatched first) and the dQ heads follow at HK * RSUB + h.
    """
    gl.static_assert(BLOCK_M == 64 and BLOCK_D == 128)
    gl.static_assert(HEAD_DIM == 128 and N_CTX % (BLOCK_M * TILES) == 0)
    pid_m = gl.program_id(0)
    off_h = gl.program_id(1)
    off_z = gl.program_id(2)
    if QR_SPLIT > 0:
        # Head indices < QR_X sum the two query-range dK/dV partials of the
        # QR_SPLIT tail tiles (128 rows per program); the dQ heads follow.
        if off_h < QR_X:
            item = (off_h * gl.num_programs(2) + off_z) * gl.num_programs(0) + pid_m
            if item < 2 * QR_SPLIT:
                unit = QR_FULL + item // 2
                h = unit % HKM
                tile = (unit // HKM) % (N_CTX // 256)
                z = unit // (HKM * (N_CTX // 256))
                for sub in gl.static_range(2):
                    _reduce_qr_tile(
                        DK_PART,
                        DV_PART,
                        DK,
                        DV,
                        item // 2,
                        (item % 2) * 2 + sub,
                        h,
                        tile,
                        z,
                        stride_dkz,
                        stride_dkh,
                        stride_dkn,
                        stride_dvz,
                        stride_dvh,
                        stride_dvn,
                        HEAD_DIM,
                        BLOCK_M,
                    )
        else:
            for t in gl.static_range(TILES):
                _dq_convert_tile(
                    DQ_ACC,
                    DQ,
                    pid_m * TILES + t,
                    off_h - QR_X,
                    off_z,
                    stride_az,
                    stride_ah,
                    stride_dqz,
                    stride_dqh,
                    stride_dqm,
                    stride_dqd,
                    HEAD_DIM,
                    BLOCK_M,
                    BLOCK_D,
                )
    elif DK_PART is not None:
        # RSUB programs per 64-row block of a KV head, each summing a
        # (128 // RSUB)-row slice of dK or of dV: enough loads in flight.
        if off_h < HK * RSUB:
            sub = off_h % RSUB
            rows: gl.constexpr = 2 * BLOCK_M // RSUB
            row0 = pid_m * BLOCK_M + (sub // 2) * rows
            if sub % 2 == 0:
                _reduce_rows(
                    DK_PART,
                    DK,
                    QR_DKP,
                    row0,
                    off_h // RSUB,
                    off_z,
                    stride_dkz,
                    stride_dkh,
                    stride_dkn,
                    HK,
                    SPLIT,
                    N_CTX,
                    HEAD_DIM,
                    rows,
                    QR_FULL,
                )
            else:
                _reduce_rows(
                    DV_PART,
                    DV,
                    QR_DVP,
                    row0,
                    off_h // RSUB,
                    off_z,
                    stride_dvz,
                    stride_dvh,
                    stride_dvn,
                    HK,
                    SPLIT,
                    N_CTX,
                    HEAD_DIM,
                    rows,
                    QR_FULL,
                )
        else:
            _dq_convert_tile(
                DQ_ACC,
                DQ,
                pid_m,
                off_h - HK * RSUB,
                off_z,
                stride_az,
                stride_ah,
                stride_dqz,
                stride_dqh,
                stride_dqm,
                stride_dqd,
                HEAD_DIM,
                BLOCK_M,
                BLOCK_D,
            )
    else:
        for t in gl.static_range(TILES):
            _dq_convert_tile(
                DQ_ACC,
                DQ,
                pid_m * TILES + t,
                off_h,
                off_z,
                stride_az,
                stride_ah,
                stride_dqz,
                stride_dqh,
                stride_dqm,
                stride_dqd,
                HEAD_DIM,
                BLOCK_M,
                BLOCK_D,
            )


@gluon.jit
def _reduce_rows(
    PART,
    OUT,
    QRP,
    row0,
    off_h_k,
    off_z,
    stride_oz,
    stride_oh,
    stride_on,
    HK: gl.constexpr,
    SPLIT: gl.constexpr,
    N_CTX: gl.constexpr,
    HEAD_DIM: gl.constexpr,
    ROWS: gl.constexpr,
    QR_FULL: gl.constexpr = 0,
):
    """Sum ROWS rows of the SPLIT partials of one KV head in fixed order (FP32), cast once.

    With QRP, a share whose KV-tile work unit is >= QR_FULL ran as two
    query-range halves: its partial is the sum of the two half slots."""
    layout: gl.constexpr = gl.BlockedLayout(
        [1, 8], [64 // (HEAD_DIM // 8), HEAD_DIM // 8], [gl.num_warps(), 1], [1, 0]
    )
    offs_n = row0 + gl.arange(0, ROWS, layout=gl.SliceLayout(dim=1, parent=layout))
    offs_d = gl.arange(0, HEAD_DIM, layout=gl.SliceLayout(dim=0, parent=layout))
    tile = (offs_n[:, None] * HEAD_DIM + offs_d[None, :]).to(gl.int32)
    head = (off_z * HK + off_h_k) * SPLIT
    acc = gl.zeros([ROWS, HEAD_DIM], gl.float32, layout)
    for split_id in gl.static_range(SPLIT):
        part = (head + split_id).to(gl.int64) * (N_CTX * HEAD_DIM)
        if QRP is not None:
            # Grid index of this share (inverse of the main kernel's XCD share remap).
            if HK % 8 == 0:
                x = (off_h_k // 8) * (8 * SPLIT) + split_id * 8 + off_h_k % 8
            else:
                x = off_h_k * SPLIT + split_id
            unit = x + HK * SPLIT * (row0 // 256 + (N_CTX // 256) * off_z)
            if unit >= QR_FULL:
                slot = (unit - QR_FULL).to(gl.int64) * (2 * 256 * HEAD_DIM)
                lt = ((offs_n % 256)[:, None] * HEAD_DIM + offs_d[None, :]).to(gl.int32)
                acc += gl.load(QRP + slot + lt).to(gl.float32) + gl.load(QRP + slot + 256 * HEAD_DIM + lt).to(
                    gl.float32
                )
            else:
                acc += gl.load(PART + part + tile).to(gl.float32)
        else:
            acc += gl.load(PART + part + tile).to(gl.float32)
    out = OUT + off_z * stride_oz + off_h_k * stride_oh + offs_n[:, None] * stride_on + offs_d[None, :]
    gl.store(out, acc.to(OUT.dtype.element_ty))


@gluon.jit
def _reduce_qr_tile(
    DKP,
    DVP,
    DK,
    DV,
    j,
    r,
    h,
    tile,
    z,
    stride_dkz,
    stride_dkh,
    stride_dkn,
    stride_dvz,
    stride_dvh,
    stride_dvn,
    HEAD_DIM: gl.constexpr,
    BLOCK_N: gl.constexpr,
):
    """Rows r*64.. of tail tile j: dK/dV = half 0 + half 1, summed in FP32."""
    layout: gl.constexpr = gl.BlockedLayout([1, 8], [16, 4], [gl.num_warps(), 1], [1, 0])
    offs_n = r * BLOCK_N + gl.arange(0, BLOCK_N, layout=gl.SliceLayout(dim=1, parent=layout))
    offs_d = gl.arange(0, HEAD_DIM, layout=gl.SliceLayout(dim=0, parent=layout))
    tile_offs = (offs_n[:, None] * HEAD_DIM + offs_d[None, :]).to(gl.int32)
    p0 = (j * 2).to(gl.int64) * (256 * HEAD_DIM)
    p1 = p0 + 256 * HEAD_DIM
    dk = gl.load(DKP + p0 + tile_offs).to(gl.float32) + gl.load(DKP + p1 + tile_offs).to(gl.float32)
    dv = gl.load(DVP + p0 + tile_offs).to(gl.float32) + gl.load(DVP + p1 + tile_offs).to(gl.float32)
    rows = tile * 256 + offs_n
    gl.store(
        DK + z * stride_dkz + h * stride_dkh + rows[:, None] * stride_dkn + offs_d[None, :],
        dk.to(DK.dtype.element_ty),
    )
    gl.store(
        DV + z * stride_dvz + h * stride_dvh + rows[:, None] * stride_dvn + offs_d[None, :],
        dv.to(DV.dtype.element_ty),
    )


@gluon.jit
def _dq_convert_tile(
    DQ_ACC,
    DQ,
    pid_m,
    off_h,
    off_z,
    stride_az,
    stride_ah,
    stride_dqz,
    stride_dqh,
    stride_dqm,
    stride_dqd,
    HEAD_DIM: gl.constexpr,
    BLOCK_M: gl.constexpr,
    BLOCK_D: gl.constexpr,
):
    # Each lane loads eight contiguous BF16 of the native scratch, so every
    # wave instruction reads whole 128-byte lines.  The reshape/permute back to
    # logical [M, D] only renames coordinates; one LDS round trip in
    # convert_layout then hands each 16-lane group a full 256-byte output row.
    # Standalone row-14 shape: 16.8 -> 13.0 us (plain copy 11.4 us).
    num_warps: gl.constexpr = gl.num_warps()
    load_layout: gl.constexpr = gl.BlockedLayout([1, 8], [64, 1], [num_warps, 1], [1, 0])
    groups = gl.arange(0, BLOCK_M * BLOCK_D // 8, layout=gl.SliceLayout(1, load_layout))
    elements = gl.arange(0, 8, layout=gl.SliceLayout(0, load_layout))
    native_offsets = (pid_m * BLOCK_M * HEAD_DIM + groups[:, None] * 8 + elements[None, :]).to(gl.int32)
    acc_base = DQ_ACC + off_z * stride_az + off_h * stride_ah
    physical_values = cdna4.buffer_load(acc_base, native_offsets)
    native_values = (
        physical_values.reshape([BLOCK_M // 16, 4, 2, 2, 4, 16, 2])
        .permute(0, 5, 2, 1, 4, 3, 6)
        .reshape([BLOCK_M, BLOCK_D])
    )
    store_layout: gl.constexpr = gl.BlockedLayout([1, 8], [4, 16], [num_warps, 1], [1, 0])
    values = gl.convert_layout(native_values, store_layout)
    store_m_layout: gl.constexpr = gl.SliceLayout(dim=1, parent=store_layout)
    store_d_layout: gl.constexpr = gl.SliceLayout(dim=0, parent=store_layout)
    store_m = pid_m * BLOCK_M + gl.arange(0, BLOCK_M, layout=store_m_layout)
    store_d = gl.arange(0, BLOCK_D, layout=store_d_layout)
    dq_base = DQ + off_z * stride_dqz + off_h * stride_dqh
    gl.store(
        dq_base + store_m[:, None] * stride_dqm + store_d[None, :] * stride_dqd,
        values.to(DQ.dtype.element_ty),
    )


# ---------------------------------------------------------------------------
# Main kernel
# ---------------------------------------------------------------------------


@gluon.jit
def _cat_rows(a, b, layout: gl.constexpr):
    """Concatenate two native fragments along rows without data movement."""
    rows: gl.constexpr = a.type.shape[0]
    cols: gl.constexpr = a.type.shape[1]
    out = gl.join(a, b).permute(2, 0, 1).reshape([2 * rows, cols])
    return gl.convert_layout(out, layout, assert_trivial=True)


@gluon.jit
def _q_head(p, HQ: gl.constexpr, QPAD: gl.constexpr, QGROUP: gl.constexpr):
    """Real query head of padded head index p.

    Uneven split pads every KV group of QGROUP query heads to QPAD slots;
    the padding slots are never computed (only clamped pipeline-tail
    refills and zero dQ adds can reach them)."""
    if QPAD == 0:
        return p
    else:
        return gl.minimum((p // QPAD) * QGROUP + p % QPAD, (HQ // QPAD) * QGROUP - 1)


@gluon.jit
def _outer_map(
    step,
    smap,
    HQ: gl.constexpr,
    HK: gl.constexpr,
    N_CTX: gl.constexpr,
    OUTER_M: gl.constexpr,
    IS_CAUSAL: gl.constexpr,
):
    """(query head in group, 64-row block) of one outer step.

    Causal owners visit only the blocks at or below their KV tile:
    smap = (first block, blocks per head).  Steps past the end wrap onto valid
    tiles (pipeline-retirement refills)."""
    group_size: gl.constexpr = HQ // HK
    if IS_CAUSAL:
        sb, span = smap
        t = step % (group_size * span)
        return t // span, sb + t % span
    else:
        n_outer_blocks: gl.constexpr = N_CTX // OUTER_M
        total_outer_steps: gl.constexpr = group_size * n_outer_blocks
        t = step % total_outer_steps
        return t // n_outer_blocks, t % n_outer_blocks


@gluon.jit
def _issue_qdo_async(
    q_smem,
    do_smem,
    lse_smem,
    delta_smem,
    Q,
    DO,
    LSE,
    Delta,
    off_z,
    off_h_kv,
    step,
    smap,
    stride_qz,
    stride_qh,
    stride_qm,
    stride_qd,
    stride_doz,
    stride_doh,
    stride_dom,
    stride_dod,
    HQ: gl.constexpr,
    HK: gl.constexpr,
    N_CTX: gl.constexpr,
    HEAD_DIM: gl.constexpr,
    BLOCK_M: gl.constexpr,
    OUTER_M: gl.constexpr,
    BLOCK_D: gl.constexpr,
    async_layout: gl.constexpr,
    stats_async_layout: gl.constexpr,
    IS_CAUSAL: gl.constexpr = False,
    QPAD: gl.constexpr = 0,
    QGROUP: gl.constexpr = 0,
):
    """Issue one 64-row Q/dO/stats outer tile as two async groups."""
    group_size: gl.constexpr = HQ // HK
    n_outer_blocks: gl.constexpr = N_CTX // OUTER_M
    total_outer_steps: gl.constexpr = group_size * n_outer_blocks
    # The two tail refills are pipeline-retirement traffic: their data is
    # never consumed.  Wrap them onto valid Q/dO tiles so direct-to-LDS can be
    # unmasked without changing the useful step sequence.  This is modulo 512
    # (a bit-mask after lowering) for the exact target specialization.
    if IS_CAUSAL:
        group_idx, block_m = _outer_map(step, smap, HQ, HK, N_CTX, OUTER_M, True)
    else:
        refill_step = step % total_outer_steps
        group_idx = refill_step // n_outer_blocks
        block_m = refill_step % n_outer_blocks
    off_h_q = _q_head(off_h_kv * group_size + group_idx, HQ, QPAD, QGROUP)
    HQ_R: gl.constexpr = HQ if QPAD == 0 else HQ // QPAD * QGROUP

    sm_layout: gl.constexpr = gl.SliceLayout(dim=2, parent=async_layout)
    slice_layout: gl.constexpr = gl.SliceLayout(dim=1, parent=sm_layout)
    m_layout: gl.constexpr = gl.SliceLayout(dim=0, parent=sm_layout)
    md_layout: gl.constexpr = gl.SliceLayout(dim=0, parent=async_layout)
    d_layout: gl.constexpr = gl.SliceLayout(dim=0, parent=md_layout)
    outer_slice = gl.arange(0, OUTER_M // 16, layout=slice_layout)
    inner_m = gl.arange(0, 16, layout=m_layout)
    offs_d = gl.arange(0, BLOCK_D, layout=d_layout)
    offs_d_md = offs_d[None, :]
    offs_d_3d = offs_d_md[None, :, :]
    offs_m = block_m * OUTER_M + outer_slice[:, None] * 16 + inner_m[None, :]
    q_offsets = (
        off_z * stride_qz + off_h_q * stride_qh + offs_m[:, :, None] * stride_qm + offs_d_3d * stride_qd
    ).to(gl.int32)
    do_offsets = (
        off_z * stride_doz + off_h_q * stride_doh + offs_m[:, :, None] * stride_dom + offs_d_3d * stride_dod
    ).to(gl.int32)
    stats_phase = gl.arange(
        0,
        OUTER_M // BLOCK_M,
        layout=gl.SliceLayout(dim=1, parent=stats_async_layout),
    )
    stats_m = gl.arange(
        0,
        BLOCK_M,
        layout=gl.SliceLayout(dim=0, parent=stats_async_layout),
    )
    stats_offsets = (
        (off_z * HQ_R + off_h_q) * N_CTX
        + block_m * OUTER_M
        + stats_phase[:, None] * BLOCK_M
        + stats_m[None, :]
    ).to(gl.int32)
    cdna4_async.buffer_load_to_shared(q_smem, Q, q_offsets)
    cdna4_async.commit_group()
    # LSE/Delta feed the score front, whereas dO first feeds the later dP
    # MFMA.  Keep one async group but issue its critical stats requests first.
    cdna4_async.buffer_load_to_shared(lse_smem, LSE, stats_offsets)
    cdna4_async.buffer_load_to_shared(delta_smem, Delta, stats_offsets)
    cdna4_async.buffer_load_to_shared(do_smem, DO, do_offsets)
    cdna4_async.commit_group()


@gluon.jit
def _dkdv_store(x, base, offsets, NT: gl.constexpr):
    # NT: nontemporal dK/dV stores.  On MHA B4 (rows 13/14/16) they keep the
    # final outputs from evicting inputs the next chain reads (main kernel
    # 3-5 us faster); on GQA (rows 62/64) the dQ convert gets ~2 us slower.
    if NT:
        cdna4.buffer_store(x, base, offsets, cache=".cs")
    else:
        cdna4.buffer_store(x, base, offsets)


@gluon.jit
def _store_kv_staged(x, base, stride_n, q_smem, do_smem, NT: gl.constexpr = False):
    """Stage a native BF16 tile through the dead Q/dO stages.

    Store four 256x32 chunks with 16 contiguous bytes per lane.
    """
    gl.static_assert(x.type.shape == [256, 128])
    gl.static_assert(x.dtype == gl.bfloat16 or x.dtype == gl.float16)
    stage_layout: gl.constexpr = gl.PaddedSharedLayout(
        interval_padding_pairs=[[512, 32], [1024, 16]],
        # Each lane writes 4 consecutive columns of one row and lanes 0-31
        # cover 32 rows: put the row bits right above the 4-column group so
        # those 8-byte writes fall in distinct banks (row-major staging hit
        # ~250-cycle ds_write2_b64 bank conflicts).
        offset_bases=[
            [0, 1],
            [0, 2],
            [1, 0],
            [2, 0],
            [4, 0],
            [8, 0],
            [16, 0],
            [0, 4],
            [0, 8],
            [0, 16],
            [32, 0],
            [64, 0],
            [128, 0],
        ],
        cga_layout=[],
        shape=[256, 32],
    )
    chunk_layout: gl.constexpr = gl.DistributedLinearLayout(
        reg_bases=[[0, 1], [0, 2], [0, 4], [64, 0], [128, 0]],
        lane_bases=[[0, 8], [0, 16], [1, 0], [2, 0], [4, 0], [8, 0]],
        warp_bases=[[16, 0], [32, 0]],
        block_bases=[],
        shape=[256, 32],
    )
    x = x.reshape([256, 2, 2, 32]).permute(0, 3, 1, 2)
    a, b = gl.split(x)
    x0, x2 = gl.split(a)
    x1, x3 = gl.split(b)
    v0 = q_smem.index(0).reinterpret(x.dtype, [256, 32], stage_layout)
    v1 = q_smem.index(1).reinterpret(x.dtype, [256, 32], stage_layout)
    v2 = do_smem.index(0).reinterpret(x.dtype, [256, 32], stage_layout)
    v3 = do_smem.index(1).reinterpret(x.dtype, [256, 32], stage_layout)
    gl.barrier()
    v0.store(x0)
    v1.store(x1)
    v2.store(x2)
    v3.store(x3)
    gl.barrier()
    rows = gl.arange(0, 256, layout=gl.SliceLayout(1, chunk_layout))
    cols = gl.arange(0, 32, layout=gl.SliceLayout(0, chunk_layout))
    offs = (rows[:, None] * stride_n + cols[None, :]).to(gl.int32)
    _dkdv_store(v0.load(chunk_layout), base, offs, NT)
    _dkdv_store(v1.load(chunk_layout), base, offs + 32, NT)
    _dkdv_store(v2.load(chunk_layout), base, offs + 64, NT)
    _dkdv_store(v3.load(chunk_layout), base, offs + 96, NT)


@gluon.jit
def _store_dq_atomic(
    acc_dq,
    DQ_ACC,
    off_z,
    off_h_kv,
    step,
    smap,
    stride_az,
    stride_ah,
    SM_SCALE: gl.constexpr,
    HQ: gl.constexpr,
    HK: gl.constexpr,
    N_CTX: gl.constexpr,
    HEAD_DIM: gl.constexpr,
    BLOCK_M: gl.constexpr,
    IS_CAUSAL: gl.constexpr = False,
    QPAD: gl.constexpr = 0,
    QGROUP: gl.constexpr = 0,
):
    """Scale one 16-row dQ tile and add it to the native-layout dQ scratch."""
    group_size: gl.constexpr = HQ // HK
    n_m_blocks: gl.constexpr = N_CTX // BLOCK_M
    if IS_CAUSAL:
        n_slices: gl.constexpr = 64 // BLOCK_M
        group_idx, block_m = _outer_map(step // n_slices, smap, HQ, HK, N_CTX, 64, True)
        off_h_q = _q_head(off_h_kv * group_size + group_idx, HQ, QPAD, QGROUP)
        start_m = block_m * 64 + (step % n_slices) * BLOCK_M
    else:
        off_h_q = _q_head(off_h_kv * group_size + step // n_m_blocks, HQ, QPAD, QGROUP)
        start_m = (step % n_m_blocks) * BLOCK_M
    acc_dq *= SM_SCALE
    dq_base = DQ_ACC + ((off_z * stride_az).to(gl.int64) + off_h_q * stride_ah)
    # Scratch coordinates [pair, element] keep the MFMA ownership; the
    # contiguous pair dimension makes the BF16 atomic width provable.
    pair_layout: gl.constexpr = gl.DistributedLinearLayout(
        reg_bases=[[0, 1], [64, 0], [128, 0]],
        lane_bases=[[1, 0], [2, 0], [4, 0], [8, 0], [16, 0], [32, 0]],
        warp_bases=[[256, 0], [512, 0]],
        block_bases=[],
        shape=[1024, 2],
    )
    pair_values = (
        acc_dq.to(DQ_ACC.dtype.element_ty)
        .reshape([16, 2, 4, 4, 2, 2])
        .permute(2, 1, 4, 3, 0, 5)
        .reshape([1024, 2])
    )
    pair_values = gl.convert_layout(pair_values, pair_layout)
    pairs = gl.arange(0, 1024, layout=gl.SliceLayout(1, pair_layout))
    elements = gl.arange(0, 2, layout=gl.SliceLayout(0, pair_layout))
    offsets = (start_m * HEAD_DIM + pairs[:, None] * 2 + elements[None, :]).to(gl.int32)
    cdna4.buffer_atomic_add(dq_base, offsets, pair_values, sem="relaxed", scope="gpu")


_PIN32_V = tl.constexpr(",".join(["=v"] * 32 + [str(i) for i in range(32)]))
_PIN4_A = tl.constexpr("=a,=a,=a,=a,0,1,2,3")


@gluon.jit
def _opaque_base(x, DIVISIBILITY: gl.constexpr):
    """Pass a loop-varying scalar offset through an empty pure asm.

    LLVM can then neither split out its loop-invariant terms nor reassociate
    them with lane offsets into extra loop-carried VGPRs. The divisibility
    hint keeps the buffer offsets built on it provably aligned.
    """
    return gl.multiple_of(gl.inline_asm("", "=s,0", [x], gl.int32, is_pure=True), DIVISIBILITY)


@gluon.jit
def _mfma_p(a, b, acc):
    """Persistent dK MFMA: the accumulator stays in AGPRs."""
    return cdna4.mfma(a, b, acc, cd_regclass="a")


@gluon.jit
def _cat_cols(a, b):
    """Concatenate two fragments along columns without data movement."""
    rows: gl.constexpr = a.type.shape[0]
    cols: gl.constexpr = a.type.shape[1]
    return gl.join(a, b).permute(0, 2, 1).reshape([rows, 2 * cols])


@gluon.jit
def _issue_qdo_slice_async(
    q_dst,
    do_dst,
    lse_outer,
    delta_outer,
    Q,
    DO,
    LSE,
    Delta,
    off_z,
    off_h_kv,
    step,
    smap,
    PHASE: gl.constexpr,
    stride_qz,
    stride_qh,
    stride_qm,
    stride_qd,
    stride_doz,
    stride_doh,
    stride_dom,
    stride_dod,
    HQ: gl.constexpr,
    HK: gl.constexpr,
    N_CTX: gl.constexpr,
    BLOCK_M: gl.constexpr,
    OUTER_M: gl.constexpr,
    BLOCK_D: gl.constexpr,
    slice_async_layout: gl.constexpr,
    stats_async_layout: gl.constexpr,
    IS_CAUSAL: gl.constexpr = False,
    QPAD: gl.constexpr = 0,
    QGROUP: gl.constexpr = 0,
):
    """Refill one consumed Q/dO slice; the last phase also refills the stats."""
    group_size: gl.constexpr = HQ // HK
    n_outer_blocks: gl.constexpr = N_CTX // OUTER_M
    total_outer_steps: gl.constexpr = group_size * n_outer_blocks
    if IS_CAUSAL:
        group_idx, block_m = _outer_map(step, smap, HQ, HK, N_CTX, OUTER_M, True)
        off_h_q = _q_head(off_h_kv * group_size + group_idx, HQ, QPAD, QGROUP)
    else:
        refill_step = step % total_outer_steps
        off_h_q = _q_head(off_h_kv * group_size + refill_step // n_outer_blocks, HQ, QPAD, QGROUP)
        block_m = refill_step % n_outer_blocks
    HQ_R: gl.constexpr = HQ if QPAD == 0 else HQ // QPAD * QGROUP
    m_layout: gl.constexpr = gl.SliceLayout(dim=1, parent=slice_async_layout)
    d_layout: gl.constexpr = gl.SliceLayout(dim=0, parent=slice_async_layout)
    offs_d = gl.arange(0, BLOCK_D, layout=d_layout)
    # Each refill gets one opaque scalar base, so the per-lane offsets are
    # the same for every step and LLVM keeps no extra loop-carried VGPRs.
    row = block_m * OUTER_M + PHASE * BLOCK_M
    q_base = _opaque_base(off_z * stride_qz + off_h_q * stride_qh + row * stride_qm, 16)
    do_base = _opaque_base(off_z * stride_doz + off_h_q * stride_doh + row * stride_dom, 16)
    stats_base = _opaque_base((off_z * HQ_R + off_h_q) * N_CTX + block_m * OUTER_M, 16)
    lane_m = gl.arange(0, BLOCK_M, layout=m_layout)
    q_offsets = (q_base + lane_m[:, None] * stride_qm + offs_d[None, :] * stride_qd).to(gl.int32)
    do_offsets = (do_base + lane_m[:, None] * stride_dom + offs_d[None, :] * stride_dod).to(gl.int32)
    cdna4_async.buffer_load_to_shared(q_dst, Q, q_offsets)
    cdna4_async.buffer_load_to_shared(do_dst, DO, do_offsets)
    if PHASE == OUTER_M // BLOCK_M - 1:
        # One stats element per lane, at offset stats_base + lane.  Rebuild the
        # lane id here from exec (v_mbcnt) instead of keeping it live: LLVM
        # otherwise spills it and the in-loop reload waits on vmcnt(0), i.e.
        # on the Q/dO refills issued just before.
        gl.static_assert(OUTER_M == 64)
        base = gl.full([OUTER_M // BLOCK_M, BLOCK_M], stats_base, gl.int32, stats_async_layout)
        stats_offsets = gl.inline_asm_elementwise(
            "v_mbcnt_lo_u32_b32 $0, -1, 0\nv_mbcnt_hi_u32_b32 $0, -1, $0\nv_add_u32 $0, $1, $0",
            "=&v,v",
            [base],
            dtype=gl.int32,
            is_pure=True,
            pack=1,
        )
        cdna4_async.buffer_load_to_shared(lse_outer, LSE, stats_offsets)
        cdna4_async.buffer_load_to_shared(delta_outer, Delta, stats_offsets)
    cdna4_async.commit_group()


@gluon.jit
def _store_dq_native(
    acc_dq,
    DQ_ACC,
    off_z,
    off_h_kv,
    step,
    smap,
    stride_az,
    stride_ah,
    SM_SCALE: gl.constexpr,
    HQ: gl.constexpr,
    HK: gl.constexpr,
    N_CTX: gl.constexpr,
    HEAD_DIM: gl.constexpr,
    BLOCK_M: gl.constexpr,
    IS_CAUSAL: gl.constexpr = False,
):
    """MHA variant of _store_dq_atomic with an opaque row base (fewer loop-carried VGPRs)."""
    group_size: gl.constexpr = HQ // HK
    n_m_blocks: gl.constexpr = N_CTX // BLOCK_M
    if IS_CAUSAL:
        n_slices: gl.constexpr = 64 // BLOCK_M
        group_idx, block_m = _outer_map(step // n_slices, smap, HQ, HK, N_CTX, 64, True)
        off_h_q = off_h_kv * group_size + group_idx
        start_m = block_m * 64 + (step % n_slices) * BLOCK_M
    else:
        off_h_q = off_h_kv * group_size + step // n_m_blocks
        start_m = (step % n_m_blocks) * BLOCK_M
    acc_dq *= SM_SCALE
    pair_layout: gl.constexpr = gl.DistributedLinearLayout(
        reg_bases=[[0, 1], [64, 0], [128, 0]],
        lane_bases=[[1, 0], [2, 0], [4, 0], [8, 0], [16, 0], [32, 0]],
        warp_bases=[[256, 0], [512, 0]],
        block_bases=[],
        shape=[1024, 2],
    )
    pair_values = (
        acc_dq.to(DQ_ACC.dtype.element_ty)
        .reshape([16, 2, 4, 4, 2, 2])
        .permute(2, 1, 4, 3, 0, 5)
        .reshape([1024, 2])
    )
    pair_values = gl.convert_layout(pair_values, pair_layout)
    pairs = gl.arange(0, 1024, layout=gl.SliceLayout(1, pair_layout))
    elements = gl.arange(0, 2, layout=gl.SliceLayout(0, pair_layout))
    offsets = (_opaque_base(start_m * HEAD_DIM, 16) + pairs[:, None] * 2 + elements[None, :]).to(gl.int32)
    dq_base = DQ_ACC + off_z * stride_az + off_h_q * stride_ah
    cdna4.buffer_atomic_add(dq_base, offsets, pair_values, sem="relaxed", scope="gpu")


@gluon.jit
def _front_stream(
    q_slice,
    do_slice,
    k_smem,
    k_cache,
    v_operand,
    lse_log2,
    delta,
    ds_stage,
    n0,
    m0,
    diag_rt,
    SM_SCALE: gl.constexpr,
    nm_mma_layout: gl.constexpr,
    kv_dot_layout: gl.constexpr,
    qt_dot_layout: gl.constexpr,
    p_dot_layout: gl.constexpr,
    q_out_dot_layout: gl.constexpr,
    DIAG: gl.constexpr = -1,
    EARLY_DQ: gl.constexpr = False,
    prev_ds=None,
    k_lo=None,
    k_mid=None,
    k_band6=None,
    md_mma_layout: gl.constexpr = None,
    ds_dq_dot_layout: gl.constexpr = None,
    HIGH_PREV: gl.constexpr = True,
):
    """Score and dP over four K32 bands, then P and dS for one 16-row phase."""
    # Software-pipelined K32 bands: each band's Q/dO/K operands are read from
    # LDS while the previous band's MFMAs run, so no MFMA waits on its own
    # loads (the scheduler is off; this source order is the emitted order).
    q_t_smem = q_slice.permute([1, 0])
    do_t_smem = do_slice.permute([1, 0])
    s0 = gl.zeros([64, 16], gl.float32, nm_mma_layout)
    s1 = gl.zeros([64, 16], gl.float32, nm_mma_layout)
    s2 = gl.zeros([64, 16], gl.float32, nm_mma_layout)
    s3 = gl.zeros([64, 16], gl.float32, nm_mma_layout)
    p0 = gl.zeros([64, 16], gl.float32, nm_mma_layout)
    p1 = gl.zeros([64, 16], gl.float32, nm_mma_layout)
    p2 = gl.zeros([64, 16], gl.float32, nm_mma_layout)
    p3 = gl.zeros([64, 16], gl.float32, nm_mma_layout)
    rq = cdna4_async.load_shared_relaxed(q_t_smem.slice(0, 32, dim=0), qt_dot_layout)
    rdo = cdna4_async.load_shared_relaxed(do_t_smem.slice(0, 32, dim=0), qt_dot_layout)
    # A diagonal phase (DIAG = its 64-row block within the tile) skips the key
    # bands after the diagonal: every one of their scores is masked.
    ACTIVE: gl.constexpr = 2 if DIAG == -3 else (4 if DIAG < 0 else DIAG + 1)
    if ACTIVE > 1:
        k1 = cdna4_async.load_shared_relaxed(k_smem.slice(64, 64, dim=0).slice(0, 32, dim=1), kv_dot_layout)
    if ACTIVE > 2:
        k2 = cdna4_async.load_shared_relaxed(k_smem.slice(128, 64, dim=0).slice(0, 32, dim=1), kv_dot_layout)
    if ACTIVE > 3:
        k3 = cdna4_async.load_shared_relaxed(k_smem.slice(192, 64, dim=0).slice(0, 32, dim=1), kv_dot_layout)
    for d0 in gl.static_range(0, 128, 32):
        k0 = gl.amd.slice(k_cache, [64, 32], [0, d0])
        s0 = cdna4.mfma(k0, rq, s0)
        p0 = cdna4.mfma(gl.amd.slice(v_operand, [64, 32], [0, d0]), rdo, p0)
        # Next band: Q/dO first (its first MFMAs need them), then the K bands.
        if d0 != 96:
            nrq = cdna4_async.load_shared_relaxed(q_t_smem.slice(d0 + 32, 32, dim=0), qt_dot_layout)
            nrdo = cdna4_async.load_shared_relaxed(do_t_smem.slice(d0 + 32, 32, dim=0), qt_dot_layout)
        if ACTIVE > 1:
            s1 = cdna4.mfma(k1, rq, s1)
            p1 = cdna4.mfma(gl.amd.slice(v_operand, [64, 32], [64, d0]), rdo, p1)
            if d0 != 96:
                nk1 = cdna4_async.load_shared_relaxed(
                    k_smem.slice(64, 64, dim=0).slice(d0 + 32, 32, dim=1), kv_dot_layout
                )
        if ACTIVE > 2:
            s2 = cdna4.mfma(k2, rq, s2)
            p2 = cdna4.mfma(gl.amd.slice(v_operand, [64, 32], [128, d0]), rdo, p2)
            if d0 != 96:
                nk2 = cdna4_async.load_shared_relaxed(
                    k_smem.slice(128, 64, dim=0).slice(d0 + 32, 32, dim=1), kv_dot_layout
                )
        if ACTIVE > 3:
            s3 = cdna4.mfma(k3, rq, s3)
            p3 = cdna4.mfma(gl.amd.slice(v_operand, [64, 32], [192, d0]), rdo, p3)
            if d0 != 96:
                nk3 = cdna4_async.load_shared_relaxed(
                    k_smem.slice(192, 64, dim=0).slice(d0 + 32, 32, dim=1), kv_dot_layout
                )
        if d0 != 96:
            rq = nrq
            rdo = nrdo
            if ACTIVE > 1:
                k1 = nk1
            if ACTIVE > 2:
                k2 = nk2
            if ACTIVE > 3:
                k3 = nk3
    if DIAG == -3:
        # Diagonal steps 0-1: bands 2-3 were skipped; mask band diag_rt.
        neg = gl.full([64, 16], float("-inf"), gl.float32, nm_mma_layout)
        band_rows = gl.arange(0, 64, layout=gl.SliceLayout(dim=1, parent=nm_mma_layout))
        band_cols = gl.arange(0, 16, layout=gl.SliceLayout(dim=0, parent=nm_mma_layout))
        keep = band_rows[:, None] + (n0 + 64 * diag_rt) <= band_cols[None, :] + m0
        if diag_rt == 0:
            s0 = gl.where(keep, s0, neg)
            s1 = neg
        else:
            s1 = gl.where(keep, s1, neg)
        s2 = neg
        s3 = neg
    if DIAG == -2:
        # Runtime diagonal step diag_rt: mask its own band, drop later bands.
        neg = gl.full([64, 16], float("-inf"), gl.float32, nm_mma_layout)
        band_rows = gl.arange(0, 64, layout=gl.SliceLayout(dim=1, parent=nm_mma_layout))
        band_cols = gl.arange(0, 16, layout=gl.SliceLayout(dim=0, parent=nm_mma_layout))
        keep = band_rows[:, None] + (n0 + 64 * diag_rt) <= band_cols[None, :] + m0
        if diag_rt == 0:
            s0 = gl.where(keep, s0, neg)
            s1 = neg
            s2 = neg
            s3 = neg
        elif diag_rt == 1:
            s1 = gl.where(keep, s1, neg)
            s2 = neg
            s3 = neg
        elif diag_rt == 2:
            s2 = gl.where(keep, s2, neg)
            s3 = neg
        else:
            s3 = gl.where(keep, s3, neg)
    if DIAG >= 0:
        neg = gl.full([64, 16], float("-inf"), gl.float32, nm_mma_layout)
        band_rows = gl.arange(0, 64, layout=gl.SliceLayout(dim=1, parent=nm_mma_layout))
        band_cols = gl.arange(0, 16, layout=gl.SliceLayout(dim=0, parent=nm_mma_layout))
        # Key row 64*DIAG + r sees query rows m0 - n0 + c with r <= that.
        keep = band_rows[:, None] + (n0 + 64 * DIAG) <= band_cols[None, :] + m0
        if DIAG == 0:
            s0 = gl.where(keep, s0, neg)
        else:
            s0 = s0
        if DIAG == 1:
            s1 = gl.where(keep, s1, neg)
        elif DIAG < 1:
            s1 = neg
        if DIAG == 2:
            s2 = gl.where(keep, s2, neg)
        elif DIAG < 2:
            s2 = neg
        if DIAG == 3:
            s3 = gl.where(keep, s3, neg)
        elif DIAG < 3:
            s3 = neg
    scores = _cat_rows(_cat_rows(s0, s1, nm_mma_layout), _cat_rows(s2, s3, nm_mma_layout), nm_mma_layout)
    dp = _cat_rows(_cat_rows(p0, p1, nm_mma_layout), _cat_rows(p2, p3, nm_mma_layout), nm_mma_layout)
    # One VGPR boundary: score scaling waits once for every score and dP MFMA.
    joint = _cat_rows(scores, dp, nm_mma_layout)
    if not EARLY_DQ:
        # Read the dK/dV operands while the last score/dP MFMAs drain into the pin.
        q_out = cdna4_async.load_shared_relaxed(q_slice, q_out_dot_layout)
        do_out = cdna4_async.load_shared_relaxed(do_slice, q_out_dot_layout)
    joint = gl.inline_asm("", _PIN32_V, [joint], joint.type, is_pure=True)
    scores = gl.amd.slice(joint, [256, 16], [0, 0])
    dp = gl.amd.slice(joint, [256, 16], [256, 0])
    if not EARLY_DQ:
        # One fused multiply-add per score (v_pk_fma_f32).
        p = gl.exp2(gl.fma(scores, SM_SCALE * LOG2E, -lse_log2[None, :]))
        ds = p * (dp - delta[None, :])
        p_nd = (
            p.to(ds_stage.dtype).reshape([2, 2, 2, 2, 16, 16]).permute([0, 2, 3, 1, 4, 5]).reshape([256, 16])
        )
        p_nd = gl.convert_layout(p_nd, p_dot_layout)
        ds_bf = ds.to(ds_stage.dtype)
        ds_stage.store(ds_bf.permute([1, 0]))
        ds_nd = ds_bf.reshape([2, 2, 2, 2, 16, 16]).permute([0, 2, 3, 1, 4, 5]).reshape([256, 16])
        ds_nd = gl.convert_layout(ds_nd, p_dot_layout)
        return ds_nd, q_out, p_nd, do_out
    else:
        # The previous phase's dQ does not depend on this softmax: issue its MFMAs
        # between the softmax operations so the scalar work hides under them.
        k7 = gl.amd.slice(k_band6, [32, 128], [32, 0])
        dq0 = gl.zeros([16, 64], gl.float32, md_mma_layout)
        dq1 = gl.zeros([16, 64], gl.float32, md_mma_layout)
        a0 = cdna4_async.load_shared_relaxed(prev_ds.slice(0, 32, dim=1), ds_dq_dot_layout)
        a1 = cdna4_async.load_shared_relaxed(prev_ds.slice(32, 32, dim=1), ds_dq_dot_layout)
        p_arg = gl.fma(scores, SM_SCALE * LOG2E, -lse_log2[None, :])
        dq0 = cdna4.mfma(a0, gl.amd.slice(k_lo, [32, 64], [0, 0]), dq0)
        dq1 = cdna4.mfma(a0, gl.amd.slice(k_lo, [32, 64], [0, 64]), dq1)
        a2 = cdna4_async.load_shared_relaxed(prev_ds.slice(64, 32, dim=1), ds_dq_dot_layout)
        p = gl.exp2(p_arg)
        dq0 = cdna4.mfma(a1, gl.amd.slice(k_lo, [32, 64], [32, 0]), dq0)
        dq1 = cdna4.mfma(a1, gl.amd.slice(k_lo, [32, 64], [32, 64]), dq1)
        a3 = cdna4_async.load_shared_relaxed(prev_ds.slice(96, 32, dim=1), ds_dq_dot_layout)
        ds = p * (dp - delta[None, :])
        dq0 = cdna4.mfma(a2, gl.amd.slice(k_lo, [32, 64], [64, 0]), dq0)
        dq1 = cdna4.mfma(a2, gl.amd.slice(k_lo, [32, 64], [64, 64]), dq1)
        if HIGH_PREV:
            a4 = cdna4_async.load_shared_relaxed(prev_ds.slice(128, 32, dim=1), ds_dq_dot_layout)
        p_nd = (
            p.to(ds_stage.dtype).reshape([2, 2, 2, 2, 16, 16]).permute([0, 2, 3, 1, 4, 5]).reshape([256, 16])
        )
        p_nd = gl.convert_layout(p_nd, p_dot_layout)
        dq0 = cdna4.mfma(a3, gl.amd.slice(k_lo, [32, 64], [96, 0]), dq0)
        dq1 = cdna4.mfma(a3, gl.amd.slice(k_lo, [32, 64], [96, 64]), dq1)
        if HIGH_PREV:
            a5 = cdna4_async.load_shared_relaxed(prev_ds.slice(160, 32, dim=1), ds_dq_dot_layout)
        ds_bf = ds.to(ds_stage.dtype)
        if HIGH_PREV:
            dq0 = cdna4.mfma(a4, gl.amd.slice(k_mid, [32, 64], [0, 0]), dq0)
            dq1 = cdna4.mfma(a4, gl.amd.slice(k_mid, [32, 64], [0, 64]), dq1)
            a6 = cdna4_async.load_shared_relaxed(prev_ds.slice(192, 32, dim=1), ds_dq_dot_layout)
        ds_stage.store(ds_bf.permute([1, 0]))
        if HIGH_PREV:
            dq0 = cdna4.mfma(a5, gl.amd.slice(k_mid, [32, 64], [32, 0]), dq0)
            dq1 = cdna4.mfma(a5, gl.amd.slice(k_mid, [32, 64], [32, 64]), dq1)
            a7 = cdna4_async.load_shared_relaxed(prev_ds.slice(224, 32, dim=1), ds_dq_dot_layout)
        ds_nd = ds_bf.reshape([2, 2, 2, 2, 16, 16]).permute([0, 2, 3, 1, 4, 5]).reshape([256, 16])
        if HIGH_PREV:
            dq0 = cdna4.mfma(a6, gl.amd.slice(k_band6, [32, 64], [0, 0]), dq0)
            dq1 = cdna4.mfma(a6, gl.amd.slice(k_band6, [32, 64], [0, 64]), dq1)
        # The dK/dV operands load after the softmax: its live range is the
        # register peak once the dQ chain shares it.
        q_out = cdna4_async.load_shared_relaxed(q_slice, q_out_dot_layout)
        ds_nd = gl.convert_layout(ds_nd, p_dot_layout)
        if HIGH_PREV:
            dq0 = cdna4.mfma(a7, gl.amd.slice(k7, [32, 64], [0, 0]), dq0)
            dq1 = cdna4.mfma(a7, gl.amd.slice(k7, [32, 64], [0, 64]), dq1)
        do_out = cdna4_async.load_shared_relaxed(do_slice, q_out_dot_layout)
        dq = gl.join(dq0, dq1).permute(0, 2, 1).reshape((16, 128))
        dq = gl.convert_layout(dq, md_mma_layout)
        return ds_nd, q_out, p_nd, do_out, dq


@gluon.jit
def _braid(
    ds_nd,
    q_out,
    dk,
    p_nd,
    do_out,
    dv,
    prev_ds,
    ds_dq_dot_layout: gl.constexpr,
    HIGH_ROWS: gl.constexpr = True,
    LOAD_DS: gl.constexpr = True,
):
    """GQA8: interleave dV and dK MFMAs and prefetch the previous dS for dQ."""
    kl0 = gl.amd.slice(ds_nd, [128, 16], [0, 0])
    kl1 = gl.amd.slice(ds_nd, [128, 16], [128, 0])
    vl0 = gl.amd.slice(p_nd, [128, 16], [0, 0])
    vl1 = gl.amd.slice(p_nd, [128, 16], [128, 0])
    k00, k10, k01, k11, k02, k12, k03, k13 = dk
    kr0 = gl.amd.slice(q_out, [16, 32], [0, 0])
    kr1 = gl.amd.slice(q_out, [16, 32], [0, 32])
    kr2 = gl.amd.slice(q_out, [16, 32], [0, 64])
    kr3 = gl.amd.slice(q_out, [16, 32], [0, 96])
    vr0 = gl.amd.slice(do_out, [16, 32], [0, 0])
    vr1 = gl.amd.slice(do_out, [16, 32], [0, 32])
    vr2 = gl.amd.slice(do_out, [16, 32], [0, 64])
    vr3 = gl.amd.slice(do_out, [16, 32], [0, 96])
    v00 = gl.amd.slice(dv, [128, 32], [0, 0])
    v10 = gl.amd.slice(dv, [128, 32], [128, 0])
    v01 = gl.amd.slice(dv, [128, 32], [0, 32])
    v11 = gl.amd.slice(dv, [128, 32], [128, 32])
    v02 = gl.amd.slice(dv, [128, 32], [0, 64])
    v12 = gl.amd.slice(dv, [128, 32], [128, 64])
    v03 = gl.amd.slice(dv, [128, 32], [0, 96])
    v13 = gl.amd.slice(dv, [128, 32], [128, 96])
    if LOAD_DS:
        ds0 = cdna4_async.load_shared_relaxed(prev_ds.slice(0, 32, dim=1), ds_dq_dot_layout)
    v00 = cdna4.mfma(vl0, vr0, v00)
    if HIGH_ROWS:
        v10 = cdna4.mfma(vl1, vr0, v10)
    k00 = _mfma_p(kl0, kr0, k00)
    if HIGH_ROWS:
        k10 = _mfma_p(kl1, kr0, k10)
    if LOAD_DS:
        ds1 = cdna4_async.load_shared_relaxed(prev_ds.slice(32, 32, dim=1), ds_dq_dot_layout)
    v01 = cdna4.mfma(vl0, vr1, v01)
    if HIGH_ROWS:
        v11 = cdna4.mfma(vl1, vr1, v11)
    k01 = _mfma_p(kl0, kr1, k01)
    if HIGH_ROWS:
        k11 = _mfma_p(kl1, kr1, k11)
    if LOAD_DS:
        ds2 = cdna4_async.load_shared_relaxed(prev_ds.slice(64, 32, dim=1), ds_dq_dot_layout)
    v02 = cdna4.mfma(vl0, vr2, v02)
    if HIGH_ROWS:
        v12 = cdna4.mfma(vl1, vr2, v12)
    k02 = _mfma_p(kl0, kr2, k02)
    if HIGH_ROWS:
        k12 = _mfma_p(kl1, kr2, k12)
    if LOAD_DS:
        ds3 = cdna4_async.load_shared_relaxed(prev_ds.slice(96, 32, dim=1), ds_dq_dot_layout)
    v03 = cdna4.mfma(vl0, vr3, v03)
    if HIGH_ROWS:
        v13 = cdna4.mfma(vl1, vr3, v13)
    k03 = _mfma_p(kl0, kr3, k03)
    if HIGH_ROWS:
        k13 = _mfma_p(kl1, kr3, k13)
    row0 = _cat_cols(_cat_cols(v00, v01), _cat_cols(v02, v03))
    row1 = _cat_cols(_cat_cols(v10, v11), _cat_cols(v12, v13))
    new_dv = gl.convert_layout(_cat_rows(row0, row1, dv.type.layout), dv.type.layout)
    if LOAD_DS:
        return (k00, k10, k01, k11, k02, k12, k03, k13), new_dv, (ds0, ds1, ds2, ds3)
    else:
        return (k00, k10, k01, k11, k02, k12, k03, k13), new_dv, None


@gluon.jit
def _dv_half(dv_lhs, dv_rhs, dv, FIRST_HALF: gl.constexpr, HIGH_ROWS: gl.constexpr = True):
    """Update half of dV (columns 0-63 or 64-127) with four MFMAs."""
    lhs0 = gl.amd.slice(dv_lhs, [128, 16], [0, 0])
    lhs1 = gl.amd.slice(dv_lhs, [128, 16], [128, 0])
    c00 = gl.amd.slice(dv, [128, 32], [0, 0])
    c10 = gl.amd.slice(dv, [128, 32], [128, 0])
    c01 = gl.amd.slice(dv, [128, 32], [0, 32])
    c11 = gl.amd.slice(dv, [128, 32], [128, 32])
    c02 = gl.amd.slice(dv, [128, 32], [0, 64])
    c12 = gl.amd.slice(dv, [128, 32], [128, 64])
    c03 = gl.amd.slice(dv, [128, 32], [0, 96])
    c13 = gl.amd.slice(dv, [128, 32], [128, 96])
    if FIRST_HALF:
        rhs0 = gl.amd.slice(dv_rhs, [16, 32], [0, 0])
        rhs1 = gl.amd.slice(dv_rhs, [16, 32], [0, 32])
        c00 = cdna4.mfma(lhs0, rhs0, c00)
        if HIGH_ROWS:
            c10 = cdna4.mfma(lhs1, rhs0, c10)
        c01 = cdna4.mfma(lhs0, rhs1, c01)
        if HIGH_ROWS:
            c11 = cdna4.mfma(lhs1, rhs1, c11)
    else:
        rhs2 = gl.amd.slice(dv_rhs, [16, 32], [0, 64])
        rhs3 = gl.amd.slice(dv_rhs, [16, 32], [0, 96])
        c02 = cdna4.mfma(lhs0, rhs2, c02)
        if HIGH_ROWS:
            c12 = cdna4.mfma(lhs1, rhs2, c12)
        c03 = cdna4.mfma(lhs0, rhs3, c03)
        if HIGH_ROWS:
            c13 = cdna4.mfma(lhs1, rhs3, c13)
    row0 = _cat_cols(_cat_cols(c00, c01), _cat_cols(c02, c03))
    row1 = _cat_cols(_cat_cols(c10, c11), _cat_cols(c12, c13))
    return gl.convert_layout(_cat_rows(row0, row1, dv.type.layout), dv.type.layout)


@gluon.jit
def _dk_frag_prefetch(
    dk_lhs,
    dk_rhs,
    dk,
    prev_ds,
    ds_dq_dot_layout: gl.constexpr,
    HIGH_ROWS: gl.constexpr = True,
    LOAD_DS: gl.constexpr = True,
):
    """Update the carried dK fragments and prefetch the previous dS for dQ."""
    lhs0 = gl.amd.slice(dk_lhs, [128, 16], [0, 0])
    lhs1 = gl.amd.slice(dk_lhs, [128, 16], [128, 0])
    rhs0 = gl.amd.slice(dk_rhs, [16, 32], [0, 0])
    rhs1 = gl.amd.slice(dk_rhs, [16, 32], [0, 32])
    rhs2 = gl.amd.slice(dk_rhs, [16, 32], [0, 64])
    rhs3 = gl.amd.slice(dk_rhs, [16, 32], [0, 96])
    c00, c10, c01, c11, c02, c12, c03, c13 = dk
    if LOAD_DS:
        ds0 = cdna4_async.load_shared_relaxed(prev_ds.slice(0, 32, dim=1), ds_dq_dot_layout)
    c00 = _mfma_p(lhs0, rhs0, c00)
    if HIGH_ROWS:
        c10 = _mfma_p(lhs1, rhs0, c10)
    if LOAD_DS:
        ds1 = cdna4_async.load_shared_relaxed(prev_ds.slice(32, 32, dim=1), ds_dq_dot_layout)
    c01 = _mfma_p(lhs0, rhs1, c01)
    if HIGH_ROWS:
        c11 = _mfma_p(lhs1, rhs1, c11)
    if LOAD_DS:
        ds2 = cdna4_async.load_shared_relaxed(prev_ds.slice(64, 32, dim=1), ds_dq_dot_layout)
    c02 = _mfma_p(lhs0, rhs2, c02)
    if HIGH_ROWS:
        c12 = _mfma_p(lhs1, rhs2, c12)
    if LOAD_DS:
        ds3 = cdna4_async.load_shared_relaxed(prev_ds.slice(96, 32, dim=1), ds_dq_dot_layout)
    c03 = _mfma_p(lhs0, rhs3, c03)
    if HIGH_ROWS:
        c13 = _mfma_p(lhs1, rhs3, c13)
    if LOAD_DS:
        return (c00, c10, c01, c11, c02, c12, c03, c13), (ds0, ds1, ds2, ds3)
    else:
        return (c00, c10, c01, c11, c02, c12, c03, c13), None


@gluon.jit
def _dq_prefetched(
    prev_ds,
    ds_first,
    k_lo,
    k_mid,
    k_band6,
    v_resident,
    md_mma_layout: gl.constexpr,
    ds_dq_dot_layout: gl.constexpr,
    COMMIT: gl.constexpr,
    HIGH_ROWS: gl.constexpr = True,
):
    """Reduce eight K32 bands of the previous dS into one 16-row dQ tile."""
    ds0, ds1, ds2, ds3 = ds_first
    dq0 = gl.zeros([16, 64], gl.float32, md_mma_layout)
    dq1 = gl.zeros([16, 64], gl.float32, md_mma_layout)
    k7 = gl.amd.slice(k_band6, [32, 128], [32, 0])
    # dS slices 0-3 arrive with the dK/dV MFMAs; read 4-7 three slices ahead.
    if HIGH_ROWS:
        ds4 = cdna4_async.load_shared_relaxed(prev_ds.slice(128, 32, dim=1), ds_dq_dot_layout)
    dq0 = cdna4.mfma(ds0, gl.amd.slice(k_lo, [32, 64], [0, 0]), dq0)
    dq1 = cdna4.mfma(ds0, gl.amd.slice(k_lo, [32, 64], [0, 64]), dq1)
    if HIGH_ROWS:
        ds5 = cdna4_async.load_shared_relaxed(prev_ds.slice(160, 32, dim=1), ds_dq_dot_layout)
    dq0 = cdna4.mfma(ds1, gl.amd.slice(k_lo, [32, 64], [32, 0]), dq0)
    dq1 = cdna4.mfma(ds1, gl.amd.slice(k_lo, [32, 64], [32, 64]), dq1)
    if HIGH_ROWS:
        ds6 = cdna4_async.load_shared_relaxed(prev_ds.slice(192, 32, dim=1), ds_dq_dot_layout)
    dq0 = cdna4.mfma(ds2, gl.amd.slice(k_lo, [32, 64], [64, 0]), dq0)
    dq1 = cdna4.mfma(ds2, gl.amd.slice(k_lo, [32, 64], [64, 64]), dq1)
    if HIGH_ROWS:
        ds7 = cdna4_async.load_shared_relaxed(prev_ds.slice(224, 32, dim=1), ds_dq_dot_layout)
    dq0 = cdna4.mfma(ds3, gl.amd.slice(k_lo, [32, 64], [96, 0]), dq0)
    dq1 = cdna4.mfma(ds3, gl.amd.slice(k_lo, [32, 64], [96, 64]), dq1)
    if HIGH_ROWS:
        dq0 = cdna4.mfma(ds4, gl.amd.slice(k_mid, [32, 64], [0, 0]), dq0)
    if HIGH_ROWS:
        dq1 = cdna4.mfma(ds4, gl.amd.slice(k_mid, [32, 64], [0, 64]), dq1)
    if HIGH_ROWS:
        dq0 = cdna4.mfma(ds5, gl.amd.slice(k_mid, [32, 64], [32, 0]), dq0)
    if HIGH_ROWS:
        dq1 = cdna4.mfma(ds5, gl.amd.slice(k_mid, [32, 64], [32, 64]), dq1)
    if HIGH_ROWS:
        dq0 = cdna4.mfma(ds6, gl.amd.slice(k_band6, [32, 64], [0, 0]), dq0)
    if HIGH_ROWS:
        dq1 = cdna4.mfma(ds6, gl.amd.slice(k_band6, [32, 64], [0, 64]), dq1)
    if HIGH_ROWS:
        dq0 = cdna4.mfma(ds7, gl.amd.slice(k7, [32, 64], [0, 0]), dq0)
    if HIGH_ROWS:
        dq1 = cdna4.mfma(ds7, gl.amd.slice(k7, [32, 64], [0, 64]), dq1)
    if COMMIT:
        # Final drain: keep V in AGPRs past the dQ chains.
        v_resident = gl.inline_asm_elementwise(
            "", _PIN4_A, [v_resident], dtype=v_resident.dtype, is_pure=False, pack=8
        )
    dq = gl.join(dq0, dq1).permute(0, 2, 1).reshape((16, 128))
    return gl.convert_layout(dq, md_mma_layout), v_resident


@gluon.jit
def _outer_step(
    dk,
    dv,
    v_operand,
    outer_step,
    q_smem,
    do_smem,
    lse_smem,
    delta_smem,
    ds_smem,
    k_smem,
    k_cache,
    k_lo,
    k_mid,
    k_band6,
    Q,
    DO,
    LSE,
    Delta,
    DQ_ACC,
    off_z,
    off_h_kv,
    pid_n,
    smap,
    stride_qz,
    stride_qh,
    stride_qm,
    stride_qd,
    stride_doz,
    stride_doh,
    stride_dom,
    stride_dod,
    stride_az,
    stride_ah,
    stride_am,
    stride_ad,
    SM_SCALE: gl.constexpr,
    HQ: gl.constexpr,
    HK: gl.constexpr,
    N_CTX: gl.constexpr,
    HEAD_DIM: gl.constexpr,
    BLOCK_M: gl.constexpr,
    OUTER_M: gl.constexpr,
    BLOCK_D: gl.constexpr,
    SKIP_DUMMY_DQ: gl.constexpr,
    nm_mma_layout: gl.constexpr,
    md_mma_layout: gl.constexpr,
    md_layout: gl.constexpr,
    kv_dot_layout: gl.constexpr,
    qt_dot_layout: gl.constexpr,
    p_dot_layout: gl.constexpr,
    q_out_dot_layout: gl.constexpr,
    ds_dq_dot_layout: gl.constexpr,
    qdo_slice_layout: gl.constexpr,
    stats_slice_smem_layout: gl.constexpr,
    score_m_layout: gl.constexpr,
    slice_async_layout: gl.constexpr,
    stats_async_layout: gl.constexpr,
    IS_CAUSAL: gl.constexpr = False,
    DIAG: gl.constexpr = -1,
    diag_rt=0,
    EARLY_DQ: gl.constexpr = False,
    QPAD: gl.constexpr = 0,
    QGROUP: gl.constexpr = 0,
):
    n_slices: gl.constexpr = OUTER_M // BLOCK_M
    # Key rows 128..255 take part unless this is one of the first two
    # diagonal steps; the previous phase of a step's first phase is the
    # preceding step (diagonal step DIAG - 1, or a full step).
    HIGH: gl.constexpr = (DIAG < 0 and DIAG != -3) or DIAG >= 2
    HIGH_PREV0: gl.constexpr = DIAG <= 0 or DIAG >= 3
    n0 = pid_n * 256
    m_base = 0
    if DIAG >= 0 or DIAG == -2 or DIAG == -3:
        _, mask_block = _outer_map(outer_step, smap, HQ, HK, N_CTX, OUTER_M, True)
        m_base = mask_block * OUTER_M
    # GQA8 interleaves dK and dV; other groupings run them in turn.
    BRAID: gl.constexpr = HQ == 8 * HK
    stage = outer_step % 2
    q_tiles = q_smem.index(stage).reinterpret(shape=[n_slices, BLOCK_M, BLOCK_D], layout=qdo_slice_layout)
    do_tiles = do_smem.index(stage).reinterpret(shape=[n_slices, BLOCK_M, BLOCK_D], layout=qdo_slice_layout)
    lse_tiles = lse_smem.index(stage).reinterpret(shape=[n_slices, BLOCK_M], layout=stats_slice_smem_layout)
    delta_tiles = delta_smem.index(stage).reinterpret(
        shape=[n_slices, BLOCK_M], layout=stats_slice_smem_layout
    )
    for phase in gl.static_range(n_slices):
        step = outer_step * n_slices + phase
        lse_log2 = cdna4_async.load_shared_relaxed(lse_tiles.index(phase), score_m_layout)
        delta = cdna4_async.load_shared_relaxed(delta_tiles.index(phase), score_m_layout)
        prev_ds = ds_smem.index(1 - phase % 2)
        if EARLY_DQ:
            ds_nd, q_out, p_nd, do_out, dq_early = _front_stream(
                q_tiles.index(phase),
                do_tiles.index(phase),
                k_smem,
                k_cache,
                v_operand,
                lse_log2,
                delta,
                ds_smem.index(phase % 2),
                n0,
                m_base + phase * BLOCK_M,
                diag_rt,
                SM_SCALE,
                nm_mma_layout,
                kv_dot_layout,
                qt_dot_layout,
                p_dot_layout,
                q_out_dot_layout,
                DIAG,
                True,
                prev_ds,
                k_lo,
                k_mid,
                k_band6,
                md_mma_layout,
                ds_dq_dot_layout,
                HIGH_PREV0 if phase == 0 else HIGH,
            )
        else:
            ds_nd, q_out, p_nd, do_out = _front_stream(
                q_tiles.index(phase),
                do_tiles.index(phase),
                k_smem,
                k_cache,
                v_operand,
                lse_log2,
                delta,
                ds_smem.index(phase % 2),
                n0,
                m_base + phase * BLOCK_M,
                diag_rt,
                SM_SCALE,
                nm_mma_layout,
                kv_dot_layout,
                qt_dot_layout,
                p_dot_layout,
                q_out_dot_layout,
                DIAG,
            )
        if BRAID:
            dk, dv, ds_first = _braid(
                ds_nd, q_out, dk, p_nd, do_out, dv, prev_ds, ds_dq_dot_layout, HIGH, not EARLY_DQ
            )
        else:
            dv = _dv_half(p_nd, do_out, dv, True, HIGH)
            dv = _dv_half(p_nd, do_out, dv, False, HIGH)
            dk, ds_first = _dk_frag_prefetch(ds_nd, q_out, dk, prev_ds, ds_dq_dot_layout, HIGH, not EARLY_DQ)
        if not (SKIP_DUMMY_DQ and phase == 0):
            if EARLY_DQ:
                dq = dq_early
            else:
                dq, v_operand = _dq_prefetched(
                    prev_ds,
                    ds_first,
                    k_lo,
                    k_mid,
                    k_band6,
                    v_operand,
                    md_mma_layout,
                    ds_dq_dot_layout,
                    False,
                    HIGH_PREV0 if phase == 0 else HIGH,
                )
            prev_step = step - 1
            if phase == 0:
                # Step 0 retires the zero-seeded dS: wrap its all-zero dQ onto
                # the last tile instead of row -16.
                if IS_CAUSAL:
                    sb, span = smap
                    total_causal = (HQ // HK) * span * n_slices
                    prev_step = (step + total_causal - 1) % total_causal
                else:
                    total_steps: gl.constexpr = (HQ // HK) * (N_CTX // OUTER_M) * n_slices
                    prev_step = (step + total_steps - 1) % total_steps
            if HQ == HK:
                _store_dq_native(
                    dq,
                    DQ_ACC,
                    off_z,
                    off_h_kv,
                    prev_step,
                    smap,
                    stride_az,
                    stride_ah,
                    SM_SCALE,
                    HQ,
                    HK,
                    N_CTX,
                    HEAD_DIM,
                    BLOCK_M,
                    IS_CAUSAL,
                )
            else:
                _store_dq_atomic(
                    dq,
                    DQ_ACC,
                    off_z,
                    off_h_kv,
                    prev_step,
                    smap,
                    stride_az,
                    stride_ah,
                    SM_SCALE,
                    HQ,
                    HK,
                    N_CTX,
                    HEAD_DIM,
                    BLOCK_M,
                    IS_CAUSAL,
                    QPAD,
                    QGROUP,
                )
        gl.barrier()
        _issue_qdo_slice_async(
            q_tiles.index(phase),
            do_tiles.index(phase),
            lse_smem.index(stage),
            delta_smem.index(stage),
            Q,
            DO,
            LSE,
            Delta,
            off_z,
            off_h_kv,
            outer_step + 2,
            smap,
            phase,
            stride_qz,
            stride_qh,
            stride_qm,
            stride_qd,
            stride_doz,
            stride_doh,
            stride_dom,
            stride_dod,
            HQ,
            HK,
            N_CTX,
            BLOCK_M,
            OUTER_M,
            BLOCK_D,
            slice_async_layout,
            stats_async_layout,
            IS_CAUSAL,
            QPAD,
            QGROUP,
        )
    # Retire the previous step's four slice groups; keep this step's in flight.
    cdna4_async.wait_group(4)
    gl.barrier()
    return dk, dv, v_operand


@gluon.jit
def _fa_bwd_kernel(
    Q,
    K,
    V,
    DO,
    LSE,
    Delta,
    DQ_ACC,
    DK,
    DV,
    stride_qz,
    stride_qh,
    stride_qm,
    stride_qd,
    stride_kz,
    stride_kh,
    stride_kn,
    stride_kd,
    stride_vz,
    stride_vh,
    stride_vn,
    stride_vd,
    stride_doz,
    stride_doh,
    stride_dom,
    stride_dod,
    stride_az,
    stride_ah,
    stride_am,
    stride_ad,
    stride_dkz,
    stride_dkh,
    stride_dkn,
    stride_dkd,
    stride_dvz,
    stride_dvh,
    stride_dvn,
    stride_dvd,
    SM_SCALE: gl.constexpr,
    HQ: gl.constexpr,
    HK: gl.constexpr,
    N_CTX: gl.constexpr,
    HEAD_DIM: gl.constexpr,
    BLOCK_M: gl.constexpr,
    BLOCK_N: gl.constexpr,
    BLOCK_D: gl.constexpr,
    IS_CAUSAL: gl.constexpr = False,
    PAIR_TILES: gl.constexpr = False,
    TILE_SLOW: gl.constexpr = False,
    SPLIT: gl.constexpr = 1,
    EARLY_DQ: gl.constexpr = False,
    QPAD: gl.constexpr = 0,
    QGROUP: gl.constexpr = 0,
    QR_FULL: gl.constexpr = 0,
    QR_SPLIT: gl.constexpr = 0,
    DKP=None,
    DVP=None,
    NT_DKDV: gl.constexpr = False,
):
    gl.static_assert(BLOCK_M == 16 and BLOCK_N == 256 and BLOCK_D == 128 and HEAD_DIM == 128)
    gl.static_assert(N_CTX % BLOCK_N == 0 and HQ % HK == 0)
    gl.static_assert(gl.num_warps() == 4)
    # QR (query-range tail split): a 1-D grid runs QR_FULL whole KV tiles, then
    # the last QR_SPLIT tiles as two query-range halves each (dK/dV partials).
    QR: gl.constexpr = QR_SPLIT > 0
    MAP: gl.constexpr = IS_CAUSAL or QR
    off_h_kv = gl.program_id(0)
    if SPLIT > 1 and (HK // SPLIT) % 8 == 0:
        # Workgroups go to XCD (linear id % 8): give the SPLIT shares of one KV
        # head the same residue so they share its K/V tile in one L2.
        off_h_kv = ((off_h_kv // (8 * SPLIT)) * 8 + off_h_kv % 8) * SPLIT + (off_h_kv // 8) % SPLIT
    if TILE_SLOW:
        # Causal: dispatch every head's longest tile first so short tiles fill in.
        pid_tile = gl.program_id(2)
        off_z = gl.program_id(1)
    elif QR:
        gl.static_assert(not IS_CAUSAL and N_CTX % 128 == 0)
        lin = gl.program_id(0)
        tail = (lin >= QR_FULL).to(gl.int32)
        w = gl.maximum(lin - QR_FULL, 0)
        unit = lin * (1 - tail) + (QR_FULL + w % QR_SPLIT) * tail
        half = (w // QR_SPLIT) * tail - (1 - tail)
        off_h_kv = unit % HK
        if SPLIT > 1 and (HK // SPLIT) % 8 == 0:
            off_h_kv = ((off_h_kv // (8 * SPLIT)) * 8 + off_h_kv % 8) * SPLIT + (off_h_kv // 8) % SPLIT
        pid_tile = (unit // HK) % (N_CTX // BLOCK_N)
        off_z = unit // (HK * (N_CTX // BLOCK_N))
    else:
        pid_tile = gl.program_id(1)
        off_z = gl.program_id(2)
    num_warps: gl.constexpr = gl.num_warps()
    DOT_M: gl.constexpr = 16
    OUTER_M: gl.constexpr = 64

    nm_mma_layout: gl.constexpr = AMDMFMALayout(
        version=4, instr_shape=[16, 16, 32], transposed=True, warps_per_cta=[num_warps, 1]
    )
    nd_mma_layout: gl.constexpr = AMDMFMALayout(
        version=4, instr_shape=[32, 32, 16], transposed=True, warps_per_cta=[num_warps, 1]
    )
    md_mma_layout: gl.constexpr = AMDMFMALayout(
        version=4, instr_shape=[16, 16, 32], transposed=True, warps_per_cta=[1, num_warps]
    )
    kv_dot_layout: gl.constexpr = DotOperandLayout(0, nm_mma_layout, 8)
    qt_dot_layout: gl.constexpr = DotOperandLayout(1, nm_mma_layout, 8)
    p_dot_layout: gl.constexpr = DotOperandLayout(0, nd_mma_layout, 8)
    q_out_dot_layout: gl.constexpr = DotOperandLayout(1, nd_mma_layout, 8)
    ds_dq_dot_layout: gl.constexpr = DotOperandLayout(0, md_mma_layout, 8)
    k_dq_dot_layout: gl.constexpr = DotOperandLayout(1, md_mma_layout, 8)
    v_n_layout: gl.constexpr = gl.SliceLayout(dim=1, parent=kv_dot_layout)
    v_d_layout: gl.constexpr = gl.SliceLayout(dim=0, parent=kv_dot_layout)
    md_layout: gl.constexpr = gl.BlockedLayout(
        size_per_thread=[1, 8], threads_per_warp=[16, 4], warps_per_cta=[1, num_warps], order=[1, 0]
    )
    async_layout: gl.constexpr = gl.DistributedLinearLayout(
        reg_bases=[[0, 0, 1], [0, 0, 2], [0, 0, 4], [1, 0, 0], [2, 0, 0]],
        lane_bases=[[0, 0, 8], [0, 0, 16], [0, 0, 32], [0, 1, 0], [0, 0, 64], [0, 4, 0]],
        warp_bases=[[0, 2, 0], [0, 8, 0]],
        block_bases=[],
        shape=[OUTER_M // BLOCK_M, BLOCK_M, BLOCK_D],
    )
    slice_async_layout: gl.constexpr = gl.DistributedLinearLayout(
        reg_bases=[[0, 1], [0, 2], [0, 4]],
        lane_bases=[[0, 8], [0, 16], [0, 32], [1, 0], [0, 64], [4, 0]],
        warp_bases=[[2, 0], [8, 0]],
        block_bases=[],
        shape=[BLOCK_M, BLOCK_D],
    )
    stats_async_layout: gl.constexpr = gl.DistributedLinearLayout(
        reg_bases=[],
        lane_bases=[[0, 1], [0, 2], [0, 4], [0, 8], [1, 0], [2, 0]],
        warp_bases=[[0, 0], [0, 0]],
        block_bases=[],
        shape=[OUTER_M // BLOCK_M, BLOCK_M],
    )
    k_async_layout: gl.constexpr = gl.DistributedLinearLayout(
        reg_bases=[[0, 1], [0, 2], [0, 4], [8, 0], [4, 0], [64, 0], [128, 0]],
        lane_bases=[[0, 8], [0, 16], [0, 32], [0, 64], [16, 0], [32, 0]],
        warp_bases=[[1, 0], [2, 0]],
        block_bases=[],
        shape=[BLOCK_N, BLOCK_D],
    )
    score_m_layout: gl.constexpr = gl.SliceLayout(dim=0, parent=nm_mma_layout)
    k_smem_layout: gl.constexpr = cdna4.compute_efficient_padded_shared_layout(
        k_dq_dot_layout, [BLOCK_N, BLOCK_D], K.dtype.element_ty, is_k_contig=False
    )
    qdo_smem_layout: gl.constexpr = gl.PaddedSharedLayout(
        interval_padding_pairs=[[512, 32], [1024, 16]],
        offset_bases=[
            [0, 0, 1],
            [0, 0, 2],
            [0, 0, 4],
            [0, 0, 8],
            [0, 0, 16],
            [0, 0, 32],
            [0, 1, 0],
            [0, 0, 64],
            [0, 4, 0],
            [0, 2, 0],
            [0, 8, 0],
            [1, 0, 0],
            [2, 0, 0],
        ],
        cga_layout=[],
        shape=[OUTER_M // BLOCK_M, BLOCK_M, BLOCK_D],
    )
    qdo_slice_layout: gl.constexpr = gl.PaddedSharedLayout(
        interval_padding_pairs=[[512, 32], [1024, 16]],
        offset_bases=[
            [0, 1],
            [0, 2],
            [0, 4],
            [0, 8],
            [0, 16],
            [0, 32],
            [1, 0],
            [0, 64],
            [4, 0],
            [2, 0],
            [8, 0],
        ],
        cga_layout=[],
        shape=[BLOCK_M, BLOCK_D],
    )
    mn_smem_layout: gl.constexpr = gl.PaddedSharedLayout(
        [[512, 16]],
        [[1, 0], [2, 0], [0, 1], [0, 2], [4, 0], [0, 8], [8, 0], [0, 32], [0, 16], [0, 4], [0, 64], [0, 128]],
        [],
        [DOT_M, BLOCK_N],
    )
    stats_smem_layout: gl.constexpr = gl.SwizzledSharedLayout(vec=1, per_phase=1, max_phase=1, order=[1, 0])
    stats_slice_smem_layout: gl.constexpr = gl.SwizzledSharedLayout(
        vec=1, per_phase=1, max_phase=1, order=[0]
    )

    k_smem = gl.allocate_shared_memory(K.dtype.element_ty, [BLOCK_N, BLOCK_D], layout=k_smem_layout)
    q_smem = gl.allocate_shared_memory(
        Q.dtype.element_ty, [2, OUTER_M // BLOCK_M, BLOCK_M, BLOCK_D], layout=qdo_smem_layout
    )
    do_smem = gl.allocate_shared_memory(
        DO.dtype.element_ty, [2, OUTER_M // BLOCK_M, BLOCK_M, BLOCK_D], layout=qdo_smem_layout
    )
    lse_smem = gl.allocate_shared_memory(
        gl.float32, [2, OUTER_M // BLOCK_M, BLOCK_M], layout=stats_smem_layout
    )
    delta_smem = gl.allocate_shared_memory(
        gl.float32, [2, OUTER_M // BLOCK_M, BLOCK_M], layout=stats_smem_layout
    )
    ds_smem = gl.allocate_shared_memory(Q.dtype.element_ty, [2, DOT_M, BLOCK_N], layout=mn_smem_layout)

    N_TILES: gl.constexpr = N_CTX // BLOCK_N
    TILES_PER_PROGRAM: gl.constexpr = 2 if PAIR_TILES else 1
    for tsel in tl.range(0, TILES_PER_PROGRAM, loop_unroll_factor=1):
        if PAIR_TILES:
            # Causal balance: tile i (longest Q range) with tile N_TILES-1-i (shortest).
            # The previous tile's epilogue staged its stores through LDS.
            gl.barrier()
            pid_n = pid_tile + tsel * (N_TILES - 1 - 2 * pid_tile)
        else:
            pid_n = pid_tile
        if IS_CAUSAL:
            # Causal owners start at their own diagonal: query blocks below the
            # KV tile contribute nothing.
            causal_first = pid_n * (BLOCK_N // OUTER_M)
            smap = (causal_first, N_CTX // OUTER_M - causal_first)
        elif QR:
            # Whole tile, or query-range half `half`.
            is_half = (half >= 0).to(gl.int32)
            smap = (gl.maximum(half, 0) * (N_CTX // 128), N_CTX // OUTER_M - is_half * (N_CTX // 128))
        else:
            smap = (0, N_CTX // OUTER_M)
        k_offs_n = pid_n * BLOCK_N + gl.arange(
            0, BLOCK_N, layout=gl.SliceLayout(dim=1, parent=k_async_layout)
        )
        k_offs_d = gl.arange(0, BLOCK_D, layout=gl.SliceLayout(dim=0, parent=k_async_layout))
        k_offsets = (
            off_z * stride_kz
            + (off_h_kv // SPLIT) * stride_kh
            + k_offs_n[:, None] * stride_kn
            + k_offs_d[None, :] * stride_kd
        ).to(gl.int32)
        cdna4_async.buffer_load_to_shared(k_smem, K, k_offsets)
        cdna4_async.commit_group()
        # MHA: load V early. (Every route stages its dK/dV stores through LDS for 16-byte rows.)
        EARLY_V: gl.constexpr = HQ == HK and (
            N_CTX == 1024 or N_CTX == 2048 or N_CTX == 4096 or N_CTX == 16384
        )
        if EARLY_V:
            v_offs_n = pid_n * BLOCK_N + gl.arange(0, BLOCK_N, layout=v_n_layout)
            v_offs_d = gl.arange(0, BLOCK_D, layout=v_d_layout)
            v_base = V + off_z * stride_vz + (off_h_kv // SPLIT) * stride_vh
            v_operand = gl.load(
                v_base + (v_offs_n[:, None] * stride_vn + v_offs_d[None, :] * stride_vd).to(gl.int32)
            )
        _issue_qdo_async(
            q_smem.index(0),
            do_smem.index(0),
            lse_smem.index(0),
            delta_smem.index(0),
            Q,
            DO,
            LSE,
            Delta,
            off_z,
            off_h_kv,
            0,
            smap,
            stride_qz,
            stride_qh,
            stride_qm,
            stride_qd,
            stride_doz,
            stride_doh,
            stride_dom,
            stride_dod,
            HQ,
            HK,
            N_CTX,
            HEAD_DIM,
            BLOCK_M,
            OUTER_M,
            BLOCK_D,
            async_layout,
            stats_async_layout,
            MAP,
            QPAD,
            QGROUP,
        )
        _issue_qdo_async(
            q_smem.index(1),
            do_smem.index(1),
            lse_smem.index(1),
            delta_smem.index(1),
            Q,
            DO,
            LSE,
            Delta,
            off_z,
            off_h_kv,
            1,
            smap,
            stride_qz,
            stride_qh,
            stride_qm,
            stride_qd,
            stride_doz,
            stride_doh,
            stride_dom,
            stride_dod,
            HQ,
            HK,
            N_CTX,
            HEAD_DIM,
            BLOCK_M,
            OUTER_M,
            BLOCK_D,
            async_layout,
            stats_async_layout,
            MAP,
            QPAD,
            QGROUP,
        )
        cdna4_async.wait_group(2)
        # Seed the delayed-dQ stage with zero dS so phase 0 can use the steady bridge.
        # 4x4 per thread, rows fastest: 16 contiguous elements of the padded dS ring.
        seed_layout: gl.constexpr = gl.BlockedLayout([4, 4], [4, 16], [1, num_warps], [0, 1])
        ds_smem.index(1).store(gl.zeros([DOT_M, BLOCK_N], Q.dtype.element_ty, layout=seed_layout))
        gl.barrier()

        if not EARLY_V:
            v_offs_n = pid_n * BLOCK_N + gl.arange(0, BLOCK_N, layout=v_n_layout)
            v_offs_d = gl.arange(0, BLOCK_D, layout=v_d_layout)
            v_base = V + off_z * stride_vz + (off_h_kv // SPLIT) * stride_vh
            v_operand = gl.load(
                v_base + (v_offs_n[:, None] * stride_vn + v_offs_d[None, :] * stride_vd).to(gl.int32)
            )
        # Full attention keeps all 256 K rows resident for dQ, plus rows 0..63 in
        # the score operand layout.
        k_lo = cdna4_async.load_shared_relaxed(k_smem.slice(0, 128, dim=0), k_dq_dot_layout)
        k_mid = cdna4_async.load_shared_relaxed(k_smem.slice(128, 64, dim=0), k_dq_dot_layout)
        k_band6 = cdna4_async.load_shared_relaxed(k_smem.slice(192, 64, dim=0), k_dq_dot_layout)
        k_cache = cdna4_async.load_shared_relaxed(k_smem.slice(0, 64, dim=0), kv_dot_layout)

        dk = (
            gl.zeros([128, 32], gl.float32, nd_mma_layout),
            gl.zeros([128, 32], gl.float32, nd_mma_layout),
            gl.zeros([128, 32], gl.float32, nd_mma_layout),
            gl.zeros([128, 32], gl.float32, nd_mma_layout),
            gl.zeros([128, 32], gl.float32, nd_mma_layout),
            gl.zeros([128, 32], gl.float32, nd_mma_layout),
            gl.zeros([128, 32], gl.float32, nd_mma_layout),
            gl.zeros([128, 32], gl.float32, nd_mma_layout),
        )
        dv = gl.zeros([BLOCK_N, BLOCK_D], gl.float32, nd_mma_layout)
        if IS_CAUSAL:
            if QPAD == 0:
                n_heads = HQ // HK
            else:
                # Uneven split: the last share of a KV group owns fewer query heads.
                n_heads = gl.minimum(HQ // HK, QGROUP - (off_h_kv % SPLIT) * (HQ // HK))
            total_outer_steps = n_heads * smap[1]
            DIAG_STEPS: gl.constexpr = BLOCK_N // OUTER_M
            # Per query head: the masked diagonal steps, then the full steps.
            # Separate loops keep one body per register allocation.
            for g in tl.range(0, n_heads, loop_unroll_factor=1):
                # Diagonal steps 0-1 only reach key bands 0-1.
                for i in tl.range(0, 2, loop_unroll_factor=1):
                    dk, dv, v_operand = _outer_step(
                        dk,
                        dv,
                        v_operand,
                        g * smap[1] + i,
                        q_smem,
                        do_smem,
                        lse_smem,
                        delta_smem,
                        ds_smem,
                        k_smem,
                        k_cache,
                        k_lo,
                        k_mid,
                        k_band6,
                        Q,
                        DO,
                        LSE,
                        Delta,
                        DQ_ACC,
                        off_z,
                        off_h_kv,
                        pid_n,
                        smap,
                        stride_qz,
                        stride_qh,
                        stride_qm,
                        stride_qd,
                        stride_doz,
                        stride_doh,
                        stride_dom,
                        stride_dod,
                        stride_az,
                        stride_ah,
                        stride_am,
                        stride_ad,
                        SM_SCALE,
                        HQ,
                        HK,
                        N_CTX,
                        HEAD_DIM,
                        BLOCK_M,
                        OUTER_M,
                        BLOCK_D,
                        False,
                        nm_mma_layout,
                        md_mma_layout,
                        md_layout,
                        kv_dot_layout,
                        qt_dot_layout,
                        p_dot_layout,
                        q_out_dot_layout,
                        ds_dq_dot_layout,
                        qdo_slice_layout,
                        stats_slice_smem_layout,
                        score_m_layout,
                        slice_async_layout,
                        stats_async_layout,
                        IS_CAUSAL,
                        -3,
                        i,
                        EARLY_DQ,
                        QPAD,
                        QGROUP,
                    )
                for i in tl.range(2, DIAG_STEPS, loop_unroll_factor=1):
                    dk, dv, v_operand = _outer_step(
                        dk,
                        dv,
                        v_operand,
                        g * smap[1] + i,
                        q_smem,
                        do_smem,
                        lse_smem,
                        delta_smem,
                        ds_smem,
                        k_smem,
                        k_cache,
                        k_lo,
                        k_mid,
                        k_band6,
                        Q,
                        DO,
                        LSE,
                        Delta,
                        DQ_ACC,
                        off_z,
                        off_h_kv,
                        pid_n,
                        smap,
                        stride_qz,
                        stride_qh,
                        stride_qm,
                        stride_qd,
                        stride_doz,
                        stride_doh,
                        stride_dom,
                        stride_dod,
                        stride_az,
                        stride_ah,
                        stride_am,
                        stride_ad,
                        SM_SCALE,
                        HQ,
                        HK,
                        N_CTX,
                        HEAD_DIM,
                        BLOCK_M,
                        OUTER_M,
                        BLOCK_D,
                        False,
                        nm_mma_layout,
                        md_mma_layout,
                        md_layout,
                        kv_dot_layout,
                        qt_dot_layout,
                        p_dot_layout,
                        q_out_dot_layout,
                        ds_dq_dot_layout,
                        qdo_slice_layout,
                        stats_slice_smem_layout,
                        score_m_layout,
                        slice_async_layout,
                        stats_async_layout,
                        IS_CAUSAL,
                        -2,
                        i,
                        EARLY_DQ,
                        QPAD,
                        QGROUP,
                    )
                for i in tl.range(DIAG_STEPS, smap[1], loop_unroll_factor=1):
                    dk, dv, v_operand = _outer_step(
                        dk,
                        dv,
                        v_operand,
                        g * smap[1] + i,
                        q_smem,
                        do_smem,
                        lse_smem,
                        delta_smem,
                        ds_smem,
                        k_smem,
                        k_cache,
                        k_lo,
                        k_mid,
                        k_band6,
                        Q,
                        DO,
                        LSE,
                        Delta,
                        DQ_ACC,
                        off_z,
                        off_h_kv,
                        pid_n,
                        smap,
                        stride_qz,
                        stride_qh,
                        stride_qm,
                        stride_qd,
                        stride_doz,
                        stride_doh,
                        stride_dom,
                        stride_dod,
                        stride_az,
                        stride_ah,
                        stride_am,
                        stride_ad,
                        SM_SCALE,
                        HQ,
                        HK,
                        N_CTX,
                        HEAD_DIM,
                        BLOCK_M,
                        OUTER_M,
                        BLOCK_D,
                        False,
                        nm_mma_layout,
                        md_mma_layout,
                        md_layout,
                        kv_dot_layout,
                        qt_dot_layout,
                        p_dot_layout,
                        q_out_dot_layout,
                        ds_dq_dot_layout,
                        qdo_slice_layout,
                        stats_slice_smem_layout,
                        score_m_layout,
                        slice_async_layout,
                        stats_async_layout,
                        IS_CAUSAL,
                        -1,
                        0,
                        EARLY_DQ,
                        QPAD,
                        QGROUP,
                    )
        elif QR:
            if QPAD == 0:
                total_outer_steps = (HQ // HK) * smap[1]
            else:
                share = (off_h_kv % SPLIT) * (HQ // HK)
                total_outer_steps = gl.minimum(HQ // HK, QGROUP - share) * smap[1]
            for outer_step in tl.range(0, total_outer_steps, loop_unroll_factor=1):
                dk, dv, v_operand = _outer_step(
                    dk,
                    dv,
                    v_operand,
                    outer_step,
                    q_smem,
                    do_smem,
                    lse_smem,
                    delta_smem,
                    ds_smem,
                    k_smem,
                    k_cache,
                    k_lo,
                    k_mid,
                    k_band6,
                    Q,
                    DO,
                    LSE,
                    Delta,
                    DQ_ACC,
                    off_z,
                    off_h_kv,
                    pid_n,
                    smap,
                    stride_qz,
                    stride_qh,
                    stride_qm,
                    stride_qd,
                    stride_doz,
                    stride_doh,
                    stride_dom,
                    stride_dod,
                    stride_az,
                    stride_ah,
                    stride_am,
                    stride_ad,
                    SM_SCALE,
                    HQ,
                    HK,
                    N_CTX,
                    HEAD_DIM,
                    BLOCK_M,
                    OUTER_M,
                    BLOCK_D,
                    False,
                    nm_mma_layout,
                    md_mma_layout,
                    md_layout,
                    kv_dot_layout,
                    qt_dot_layout,
                    p_dot_layout,
                    q_out_dot_layout,
                    ds_dq_dot_layout,
                    qdo_slice_layout,
                    stats_slice_smem_layout,
                    score_m_layout,
                    slice_async_layout,
                    stats_async_layout,
                    True,
                    -1,
                    0,
                    EARLY_DQ,
                    QPAD,
                    QGROUP,
                )
        else:
            if QPAD == 0:
                total_outer_steps: gl.constexpr = (HQ // HK) * (N_CTX // OUTER_M)
            else:
                # Uneven split: the last share of a KV group owns fewer query heads.
                share = (off_h_kv % SPLIT) * (HQ // HK)
                total_outer_steps = gl.minimum(HQ // HK, QGROUP - share) * (N_CTX // OUTER_M)
            # No peeled first step: its delayed dQ adds the zero-seeded dS to the last tile.
            for outer_step in tl.range(0, total_outer_steps, loop_unroll_factor=1):
                dk, dv, v_operand = _outer_step(
                    dk,
                    dv,
                    v_operand,
                    outer_step,
                    q_smem,
                    do_smem,
                    lse_smem,
                    delta_smem,
                    ds_smem,
                    k_smem,
                    k_cache,
                    k_lo,
                    k_mid,
                    k_band6,
                    Q,
                    DO,
                    LSE,
                    Delta,
                    DQ_ACC,
                    off_z,
                    off_h_kv,
                    pid_n,
                    smap,
                    stride_qz,
                    stride_qh,
                    stride_qm,
                    stride_qd,
                    stride_doz,
                    stride_doh,
                    stride_dom,
                    stride_dod,
                    stride_az,
                    stride_ah,
                    stride_am,
                    stride_ad,
                    SM_SCALE,
                    HQ,
                    HK,
                    N_CTX,
                    HEAD_DIM,
                    BLOCK_M,
                    OUTER_M,
                    BLOCK_D,
                    False,
                    nm_mma_layout,
                    md_mma_layout,
                    md_layout,
                    kv_dot_layout,
                    qt_dot_layout,
                    p_dot_layout,
                    q_out_dot_layout,
                    ds_dq_dot_layout,
                    qdo_slice_layout,
                    stats_slice_smem_layout,
                    score_m_layout,
                    slice_async_layout,
                    stats_async_layout,
                    False,
                    -1,
                    0,
                    EARLY_DQ,
                    QPAD,
                    QGROUP,
                )

        # Only the final dS has no following dK: drain it, completing dQ while V stays live.
        ds_first = (
            cdna4_async.load_shared_relaxed(ds_smem.index(1).slice(0, 32, dim=1), ds_dq_dot_layout),
            cdna4_async.load_shared_relaxed(ds_smem.index(1).slice(32, 32, dim=1), ds_dq_dot_layout),
            cdna4_async.load_shared_relaxed(ds_smem.index(1).slice(64, 32, dim=1), ds_dq_dot_layout),
            cdna4_async.load_shared_relaxed(ds_smem.index(1).slice(96, 32, dim=1), ds_dq_dot_layout),
        )
        dq, v_operand = _dq_prefetched(
            ds_smem.index(1), ds_first, k_lo, k_mid, k_band6, v_operand, md_mma_layout, ds_dq_dot_layout, True
        )
        _store_dq_atomic(
            dq,
            DQ_ACC,
            off_z,
            off_h_kv,
            total_outer_steps * (OUTER_M // BLOCK_M) - 1,
            smap,
            stride_az,
            stride_ah,
            SM_SCALE,
            HQ,
            HK,
            N_CTX,
            HEAD_DIM,
            BLOCK_M,
            MAP,
            QPAD,
            QGROUP,
        )
        cdna4_async.wait_group(0)

        c00, c10, c01, c11, c02, c12, c03, c13 = dk
        row0 = _cat_cols(_cat_cols(c00, c01), _cat_cols(c02, c03))
        row1 = _cat_cols(_cat_cols(c10, c11), _cat_cols(c12, c13))
        acc_dk = gl.convert_layout(_cat_rows(row0, row1, nd_mma_layout), nd_mma_layout)

        dk_base = DK + off_z * stride_dkz + off_h_kv * stride_dkh
        dv_base = DV + off_z * stride_dvz + off_h_kv * stride_dvh
        acc_dk = (
            acc_dk.reshape([2, 2, 2, 2, 16, BLOCK_D]).permute([0, 3, 1, 2, 4, 5]).reshape([BLOCK_N, BLOCK_D])
        )
        acc_dk *= SM_SCALE
        STAGE_KV_STORE: gl.constexpr = N_CTX <= 8192
        acc_dv = dv.reshape([2, 2, 2, 2, 16, BLOCK_D]).permute([0, 3, 1, 2, 4, 5]).reshape([BLOCK_N, BLOCK_D])
        if QR and not STAGE_KV_STORE:
            dk_ptr = dk_base + pid_n * BLOCK_N * stride_dkn
            dv_ptr = dv_base + pid_n * BLOCK_N * stride_dvn
            if half >= 0:
                slot = ((unit - QR_FULL) * 2 + half) * (BLOCK_N * BLOCK_D)
                dk_ptr = DKP + slot
                dv_ptr = DVP + slot
            sdk = gl.where(half >= 0, BLOCK_D, stride_dkn)
            sdv = gl.where(half >= 0, BLOCK_D, stride_dvn)
            dk_layout_q: gl.constexpr = acc_dk.type.layout
            qn = gl.arange(0, BLOCK_N, layout=gl.SliceLayout(dim=1, parent=dk_layout_q))
            qd = gl.arange(0, BLOCK_D, layout=gl.SliceLayout(dim=0, parent=dk_layout_q))
            _dkdv_store(
                acc_dk.to(DK.dtype.element_ty),
                dk_ptr,
                (qn[:, None] * sdk + qd[None, :] * stride_dkd).to(gl.int32),
                NT_DKDV,
            )
            dv_layout_q: gl.constexpr = acc_dv.type.layout
            vn = gl.arange(0, BLOCK_N, layout=gl.SliceLayout(dim=1, parent=dv_layout_q))
            vd = gl.arange(0, BLOCK_D, layout=gl.SliceLayout(dim=0, parent=dv_layout_q))
            _dkdv_store(
                acc_dv.to(DV.dtype.element_ty),
                dv_ptr,
                (vn[:, None] * sdv + vd[None, :] * stride_dvd).to(gl.int32),
                NT_DKDV,
            )
        elif QR:
            dk_ptr = dk_base + pid_n * BLOCK_N * stride_dkn
            dv_ptr = dv_base + pid_n * BLOCK_N * stride_dvn
            if half >= 0:
                # Query-range halves write [BLOCK_N, BLOCK_D] partial slots (unit - QR_FULL) * 2 + half.
                slot = ((unit - QR_FULL) * 2 + half) * (BLOCK_N * BLOCK_D)
                dk_ptr = DKP + slot
                dv_ptr = DVP + slot
            sdk = gl.where(half >= 0, BLOCK_D, stride_dkn)
            sdv = gl.where(half >= 0, BLOCK_D, stride_dvn)
            _store_kv_staged(acc_dk.to(DK.dtype.element_ty), dk_ptr, sdk, q_smem, do_smem, NT_DKDV)
            _store_kv_staged(acc_dv.to(DV.dtype.element_ty), dv_ptr, sdv, q_smem, do_smem, NT_DKDV)
        elif STAGE_KV_STORE:
            # The dead Q/dO stages carry 16-byte row stores.
            _store_kv_staged(
                acc_dk.to(DK.dtype.element_ty),
                dk_base + pid_n * BLOCK_N * stride_dkn,
                stride_dkn,
                q_smem,
                do_smem,
                NT_DKDV,
            )
            _store_kv_staged(
                acc_dv.to(DV.dtype.element_ty),
                dv_base + pid_n * BLOCK_N * stride_dvn,
                stride_dvn,
                q_smem,
                do_smem,
                NT_DKDV,
            )
        else:
            dk_layout: gl.constexpr = acc_dk.type.layout
            dk_n = pid_n * BLOCK_N + gl.arange(0, BLOCK_N, layout=gl.SliceLayout(dim=1, parent=dk_layout))
            dk_d = gl.arange(0, BLOCK_D, layout=gl.SliceLayout(dim=0, parent=dk_layout))
            _dkdv_store(
                acc_dk.to(DK.dtype.element_ty),
                dk_base,
                (dk_n[:, None] * stride_dkn + dk_d[None, :] * stride_dkd).to(gl.int32),
                NT_DKDV,
            )
            dv_layout: gl.constexpr = acc_dv.type.layout
            dv_n = pid_n * BLOCK_N + gl.arange(0, BLOCK_N, layout=gl.SliceLayout(dim=1, parent=dv_layout))
            dv_d = gl.arange(0, BLOCK_D, layout=gl.SliceLayout(dim=0, parent=dv_layout))
            _dkdv_store(
                acc_dv.to(DV.dtype.element_ty),
                dv_base,
                (dv_n[:, None] * stride_dvn + dv_d[None, :] * stride_dvd).to(gl.int32),
                NT_DKDV,
            )


# ---------------------------------------------------------------------------
# Host pipeline
# ---------------------------------------------------------------------------

# AMDGPU register-pressure trackers and no pre-RA machine scheduler, so the
# loop keeps the source order.
_COMPILE_OPTIONS = {"llvm_cl_opts": "amdgpu-use-amdgpu-trackers,enable-misched=false"}
_MAX_OFFSET_BYTES = 2**31


@dataclasses.dataclass
class BackwardBuffers:
    delta: torch.Tensor  # [B, HQ, N] FP32, rowsum(O * dO)
    lse_log2: torch.Tensor  # [B, HQ, N] FP32, LSE * log2(e)
    dq_acc: torch.Tensor  # [B, HQ, N, D] native-layout dQ scratch (contiguous), see _dq_scratch_dtype
    dq: torch.Tensor
    dk: torch.Tensor
    dv: torch.Tensor


def _check_inputs(q, k, v, o, do, lse):
    for name, t in (("q", q), ("k", k), ("v", v), ("o", o), ("do", do)):
        if t.dim() != 4:
            raise ValueError(f"{name} must be a 4-D bhsd tensor, got shape {tuple(t.shape)}")
        if t.dtype not in (torch.bfloat16, torch.float16) or t.dtype != q.dtype:
            raise TypeError(f"{name} must be bfloat16 or float16 like q, got {t.dtype}")
        if t.stride(-1) != 1:
            raise ValueError(f"{name} must have unit stride in the head dimension")
        strides = [st for size, st in zip(t.shape[:-1], t.stride()[:-1]) if size > 1]
        if name in ("q", "k", "do") and (any(st % 16 for st in strides) or t.data_ptr() % 16):
            # Direct-to-LDS loads need 16-byte rows the compiler can prove aligned.
            raise ValueError(f"{name} must be 16-byte aligned with strides that are multiples of 16 elements")
        if t.device != q.device:
            raise ValueError("all inputs must be on the same device")
    b, hq, n, d = q.shape
    if o.shape != q.shape or do.shape != q.shape:
        raise ValueError("o and do must have the shape of q")
    if k.shape != v.shape or k.shape[0] != b or k.shape[2:] != q.shape[2:]:
        raise ValueError("k and v must have shape [B, HK, N, D] matching q")
    hk = k.shape[1]
    if d != 128:
        raise ValueError(f"head dim must be 128, got {d}")
    if n < 256 or n % 256:
        raise ValueError(f"sequence length must be a positive multiple of 256, got {n}")
    if hq % hk:
        raise ValueError(f"query heads ({hq}) must be a multiple of KV heads ({hk})")
    if lse.shape != (b, hq, n) or lse.dtype != torch.float32 or lse.device != q.device:
        raise ValueError("lse must be float32 with shape [B, HQ, N] on the inputs' device")


def _dq_scratch_dtype(dtype):
    """dQ is summed across key tiles in the scratch.  Two FP16 tile contributions can each
    exceed the FP16 range while their sum does not (inf - inf = NaN), so the scratch is BF16
    for both input dtypes: the FP32 exponent range in the same 16 bits per element, at
    BF16's 8-bit mantissa.  (An FP32 scratch measured 2.1x slower over the FP16 shapes.)"""
    return torch.bfloat16


def _partial_dtype(dtype):
    """dK/dV partials of one KV head are summed after the main kernel.  As for dQ, FP16
    partials could each overflow where their sum does not, so they are BF16 as well."""
    return torch.bfloat16


def allocate_buffers(q, k, v):
    b, hq, n, _ = q.shape
    stats = lambda: torch.empty((b, hq, n), device=q.device, dtype=torch.float32)  # noqa: E731
    return BackwardBuffers(
        delta=stats(),
        lse_log2=stats(),
        dq_acc=torch.empty(q.shape, device=q.device, dtype=_dq_scratch_dtype(q.dtype)),
        dq=torch.empty_like(q),
        dk=torch.empty_like(k),
        dv=torch.empty_like(v),
    )


def _launch_delta(o, do, lse, buffers, zero_dq=False):
    b, hq, n, d = o.shape
    _bwd_delta[(triton.cdiv(n, 128), hq, b)](
        o,
        do,
        buffers.delta,
        lse,
        buffers.lse_log2,
        *o.stride(),
        *do.stride(),
        N_CTX=n,
        HEAD_DIM=d,
        BLOCK_M=128,
        BLOCK_D=d,
        SCALE_LSE=True,
        DQ_ACC=buffers.dq_acc if zero_dq else None,
        num_warps=4,
    )


def _strides(t):
    """Strides with 0 for size-1 dimensions: those are never indexed, and an odd
    stride there would still defeat the kernel's 16-element alignment proofs."""
    return tuple(0 if size == 1 else st for size, st in zip(t.shape, t.stride()))


def _launch_main(q, k, v, do, lse_log2, delta, dq_acc, dk, dv, causal=False, split=1, qr=None):
    """With split > 1 every KV head's query group is divided over `split`
    programs (virtual KV heads hk * split); dk/dv are then the
    [B, HK * split, N, D] partial buffers."""
    b, hq, n, d = q.shape
    hk = k.shape[1] * split
    group = hq // k.shape[1]
    qpad = {}
    if group % split:
        # Uneven split: pad each query group to split * chunk head slots.
        chunk = -(-group // split)
        qpad = dict(QPAD=split * chunk, QGROUP=group)
        hq = hk * chunk
    # Pair causal tiles once the unpaired grid exceeds one CTA per CU.
    # Causal programs differ in length; dispatch every head's longest KV tile
    # first so the short tiles fill in behind them.  (PAIR_TILES pairs tile i
    # with tile N/256-1-i in one program instead; it raises register pressure
    # and is slower on the measured shapes.)
    pair = False
    grid = (hk, n // 256, b)
    if causal:
        grid = (hk, b, n // 256)
    qr_kw = {}
    if qr is not None:
        qr_full, qr_split, dkp, dvp = qr
        grid = (qr_full + 2 * qr_split,)
        qr_kw = dict(QR_FULL=qr_full, QR_SPLIT=qr_split, DKP=dkp, DVP=dvp)
    _fa_bwd_kernel[grid](
        q,
        k,
        v,
        do,
        lse_log2,
        delta,
        dq_acc,
        dk,
        dv,
        *_strides(q),
        *_strides(k),
        *_strides(v),
        *_strides(do),
        *_strides(dq_acc),
        *_strides(dk),
        *_strides(dv),
        SM_SCALE=d**-0.5,
        HQ=hq,
        HK=hk,
        N_CTX=n,
        HEAD_DIM=d,
        BLOCK_M=16,
        BLOCK_N=256,
        BLOCK_D=128,
        num_warps=4,
        **({"IS_CAUSAL": True, "PAIR_TILES": pair, "TILE_SLOW": not pair} if causal else {}),
        **({"SPLIT": split} if split > 1 else {}),
        EARLY_DQ=True,
        **qpad,
        **qr_kw,
        **({"NT_DKDV": True} if b >= 4 and hq == k.shape[1] and split == 1 and qr is None else {}),
        **_COMPILE_OPTIONS,
    )


def _launch_convert(buffers, dk_part=None, dv_part=None, split=1, qr=None):
    """dQ convert; with dK/dV partials the same launch also reduces them."""
    b, hq, n, d = buffers.dq.shape
    reduce = {}
    hk = 0
    if dk_part is not None:
        hk = buffers.dk.shape[1]
        reduce = dict(
            HK=hk,
            SPLIT=split,
            DK_PART=dk_part,
            DV_PART=dv_part,
            DK=buffers.dk,
            DV=buffers.dv,
            stride_dkz=buffers.dk.stride(0),
            stride_dkh=buffers.dk.stride(1),
            stride_dkn=buffers.dk.stride(2),
            stride_dvz=buffers.dv.stride(0),
            stride_dvh=buffers.dv.stride(1),
            stride_dvn=buffers.dv.stride(2),
        )
    # Without the reduction every program converts two 64-row tiles (fewer, longer programs).
    tiles = 1 if reduce or n % 128 else 2
    if reduce:
        hk = hk * 4  # RSUB reduction programs per KV head
    if qr is not None and dk_part is not None:
        reduce.update(QR_FULL=qr[0], QR_DKP=qr[2], QR_DVP=qr[3])
    elif qr is not None:
        qr_full, qr_split, dkp, dvp = qr
        tiles = 2
        hk = -(-2 * qr_split // (b * (n // 128)))
        reduce = dict(
            QR_FULL=qr_full,
            QR_SPLIT=qr_split,
            QR_X=hk,
            HKM=buffers.dk.shape[1],
            DK_PART=dkp,
            DV_PART=dvp,
            DK=buffers.dk,
            DV=buffers.dv,
            stride_dkz=buffers.dk.stride(0),
            stride_dkh=buffers.dk.stride(1),
            stride_dkn=buffers.dk.stride(2),
            stride_dvz=buffers.dv.stride(0),
            stride_dvh=buffers.dv.stride(1),
            stride_dvn=buffers.dv.stride(2),
        )
    _bwd_dq_convert[(triton.cdiv(n, 64 * tiles), hq + hk, b)](
        buffers.dq_acc,
        buffers.dq,
        *buffers.dq_acc.stride(),
        *buffers.dq.stride(),
        N_CTX=n,
        HEAD_DIM=d,
        BLOCK_M=64,
        BLOCK_D=128,
        num_warps=4,
        TILES=tiles,
        **reduce,
    )


def _batch_bytes(t):
    """Bytes spanned by one batch entry of a strided tensor."""
    return (
        1 + sum((size - 1) * stride for size, stride in zip(t.shape[1:], t.stride()[1:]))
    ) * t.element_size()


def _batch_chunk(tensors):
    """Largest batch count whose span fits in signed 32-bit byte offsets for every tensor."""
    chunk = None
    for t in tensors:
        span = _batch_bytes(t)
        if span > _MAX_OFFSET_BYTES:
            raise ValueError(f"one batch entry spans {span} bytes; at most 2 GiB per tensor is supported")
        step = abs(t.stride(0)) * t.element_size()
        fit = t.shape[0] if step == 0 else (_MAX_OFFSET_BYTES - span) // step + 1
        chunk = fit if chunk is None else min(chunk, fit)
    return max(1, chunk)


def _check_buffers(q, k, buffers):
    b, hq, n, _ = q.shape
    for name, t, shape in (
        ("dq_acc", buffers.dq_acc, q.shape),
        ("dq", buffers.dq, q.shape),
        ("dk", buffers.dk, k.shape),
        ("dv", buffers.dv, k.shape),
    ):
        dtype = _dq_scratch_dtype(q.dtype) if name == "dq_acc" else q.dtype
        if t.shape != shape or t.dtype != dtype or t.device != q.device:
            raise ValueError(
                f"buffers.{name} must be {dtype} with shape {tuple(shape)} on the inputs' device"
            )
    for name, t in (("delta", buffers.delta), ("lse_log2", buffers.lse_log2)):
        if t.shape != (b, hq, n) or t.dtype != torch.float32 or not t.is_contiguous():
            raise ValueError(f"buffers.{name} must be contiguous float32 with shape {(b, hq, n)}")
    if buffers.dq_acc.data_ptr() == buffers.dq.data_ptr():
        raise ValueError("buffers.dq_acc must not alias buffers.dq; use allocate_buffers")
    if not buffers.dq_acc.is_contiguous() or buffers.dq_acc.data_ptr() % 16:
        # dQ atomics and the convert address each head's scratch as one aligned [N, D] block.
        raise ValueError("buffers.dq_acc must be contiguous and 16-byte aligned; use allocate_buffers")
    if buffers.dk.stride(-1) != 1 or buffers.dv.stride(-1) != 1:
        raise ValueError("buffers.dk and buffers.dv must have unit stride in the head dimension")


def run_pipeline(q, k, v, o, do, lse, buffers, causal=False, split=1):
    """Preprocess (Delta, log2 LSE), zero dQ scratch, main kernel, dQ convert.

    ``causal`` masks keys after each query row.  ``split`` divides every KV
    head's query group over that many programs (dK/dV partials, then a
    deterministic reduction).  It must divide HQ // HK, or else the last of
    the ceil(group / split)-head shares gets fewer heads (every share keeps
    at least one).
    """
    group = q.shape[1] // k.shape[1]
    if split < 1 or split > group or (group % split and (split - 1) * -(-group // split) >= group):
        raise ValueError(
            f"split ({split}) must divide the query group ({group}) or leave every share a query head"
        )
    return _run_pipeline(q, k, v, o, do, lse, buffers, causal, split)


def _qr_plan(units, causal, q, n, d, stored_dtype):
    """Query-range tail split: (full units, split units, dK partials, dV partials) or None.

    When the KV-tile work units exceed the CU count by at most half a round,
    the last units run as two query-range halves each so the final round
    fills every CU.  The kernel stores whole units and halves in one dtype
    (`stored_dtype`); when that is not the partial dtype (FP16 outputs without
    a query-group split) the halves could overflow, and the tail is not split."""
    cus = torch.cuda.get_device_properties(q.device).multi_processor_count
    if causal or n % 128 or units <= cus or not 0 < units % cus <= cus // 2:
        return None
    if stored_dtype != _partial_dtype(q.dtype):
        return None
    qr_split = units % cus
    dkp = torch.empty((2 * qr_split, 256, d), device=q.device, dtype=_partial_dtype(q.dtype))
    return units - qr_split, qr_split, dkp, torch.empty_like(dkp)


def _run_pipeline(q, k, v, o, do, lse, buffers, causal, split):
    """Batch-chunked body of run_pipeline.

    All kernels address memory with signed 32-bit offsets from the tensor
    base, so the batch runs in chunks whose tensors each fit in 2 GiB.
    """
    _check_inputs(q, k, v, o, do, lse)
    _check_buffers(q, k, buffers)
    # The preprocess indexes LSE as a contiguous [B, HQ, N] tensor.
    lse = lse.contiguous()
    b, hq, n, d = q.shape
    chunk = _batch_chunk((q, k, v, o, do, buffers.dq_acc, buffers.dq, buffers.dk, buffers.dv))
    for b0 in range(0, b, chunk):
        sl = slice(b0, min(b, b0 + chunk))
        part = dataclasses.replace(
            buffers,
            delta=buffers.delta[sl],
            lse_log2=buffers.lse_log2[sl],
            dq_acc=buffers.dq_acc[sl],
            dq=buffers.dq[sl],
            dk=buffers.dk[sl],
            dv=buffers.dv[sl],
        )
        # The preprocess also zeroes the dQ scratch (one launch fewer than a memset).
        _launch_delta(o[sl], do[sl], lse[sl], part, zero_dq=True)
        if split > 1:
            bs, hk_, n_, d_ = part.dk.shape
            dk_part = torch.empty((bs, hk_ * split, n_, d_), device=q.device, dtype=_partial_dtype(q.dtype))
            dv_part = torch.empty((bs, hk_ * split, n_, d_), device=q.device, dtype=_partial_dtype(q.dtype))
            qr = _qr_plan(bs * hk_ * split * (n_ // 256), causal, q, n_, d_, dk_part.dtype)
            _launch_main(
                q[sl],
                k[sl],
                v[sl],
                do[sl],
                part.lse_log2,
                part.delta,
                part.dq_acc,
                dk_part,
                dv_part,
                causal=causal,
                split=split,
                qr=qr,
            )
            _launch_convert(part, dk_part, dv_part, split, qr=qr)
        else:
            qr = _qr_plan(
                part.dk.shape[0] * part.dk.shape[1] * (part.dk.shape[2] // 256),
                causal,
                q,
                part.dk.shape[2],
                part.dk.shape[3],
                part.dk.dtype,
            )
            _launch_main(
                q[sl],
                k[sl],
                v[sl],
                do[sl],
                part.lse_log2,
                part.delta,
                part.dq_acc,
                part.dk,
                part.dv,
                causal=causal,
                qr=qr,
            )
            _launch_convert(part, qr=qr)


def attention_backward(q, k, v, o, do, lse, causal=False, split=1):
    """Return (dq, dk, dv) for softmax(Q K^T / sqrt(D)) V given O, dO and the
    natural-log row LSE of the forward pass."""
    _check_inputs(q, k, v, o, do, lse)
    buffers = allocate_buffers(q, k, v)
    run_pipeline(q, k, v, o, do, lse, buffers, causal=causal, split=split)
    return buffers.dq, buffers.dk, buffers.dv


# ---------------------------------------------------------------------------
# Raw backward boundary
# ---------------------------------------------------------------------------

# Query-group split measured fastest on MI350X for these exact
# (dtype, causal, B, HQ, HK, S) shapes; every other shape takes _default_split.
_MEASURED_SPLITS = {
    (torch.bfloat16, True, 1, 32, 32, 1024): 1,
    (torch.float16, True, 1, 32, 32, 1024): 1,
    (torch.bfloat16, True, 1, 32, 8, 1024): 4,
    (torch.float16, True, 1, 32, 8, 1024): 4,
    (torch.bfloat16, True, 2, 32, 8, 1024): 4,
    (torch.float16, True, 2, 32, 8, 1024): 4,
    (torch.bfloat16, True, 1, 28, 4, 1024): 7,
    (torch.float16, True, 1, 28, 4, 1024): 7,
    (torch.bfloat16, True, 2, 28, 4, 1024): 7,
    (torch.bfloat16, True, 2, 32, 32, 1024): 1,
    (torch.bfloat16, False, 2, 32, 32, 1024): 1,
    (torch.float16, True, 2, 32, 32, 1024): 1,
    (torch.float16, False, 2, 32, 32, 1024): 1,
    (torch.bfloat16, True, 3, 32, 32, 1024): 1,
    (torch.bfloat16, False, 3, 32, 32, 1024): 1,
    (torch.float16, True, 3, 32, 32, 1024): 1,
    (torch.float16, False, 3, 32, 32, 1024): 1,
    (torch.bfloat16, True, 4, 32, 32, 1024): 1,
    (torch.bfloat16, False, 4, 32, 32, 1024): 1,
    (torch.float16, True, 4, 32, 32, 1024): 1,
    (torch.float16, False, 4, 32, 32, 1024): 1,
    (torch.bfloat16, True, 1, 64, 8, 1024): 8,
    (torch.bfloat16, False, 1, 64, 8, 1024): 8,
    (torch.float16, True, 1, 64, 8, 1024): 8,
    (torch.float16, False, 1, 64, 8, 1024): 8,
    (torch.bfloat16, True, 2, 64, 8, 1024): 8,
    (torch.bfloat16, False, 2, 64, 8, 1024): 4,
    (torch.float16, True, 2, 64, 8, 1024): 8,
    (torch.float16, False, 2, 64, 8, 1024): 4,
    (torch.bfloat16, True, 3, 64, 8, 1024): 4,
    (torch.bfloat16, False, 3, 64, 8, 1024): 4,
    (torch.float16, True, 3, 64, 8, 1024): 4,
    (torch.float16, False, 3, 64, 8, 1024): 4,
    (torch.bfloat16, True, 4, 64, 8, 1024): 4,
    (torch.bfloat16, False, 4, 64, 8, 1024): 2,
    (torch.float16, True, 4, 64, 8, 1024): 4,
    (torch.float16, False, 4, 64, 8, 1024): 2,
    (torch.bfloat16, False, 2, 32, 8, 1024): 4,
    (torch.float16, False, 2, 32, 8, 1024): 4,
    (torch.bfloat16, True, 3, 32, 8, 1024): 4,
    (torch.bfloat16, False, 3, 32, 8, 1024): 4,
    (torch.float16, True, 3, 32, 8, 1024): 4,
    (torch.float16, False, 3, 32, 8, 1024): 4,
    (torch.bfloat16, True, 4, 32, 8, 1024): 4,
    (torch.bfloat16, False, 4, 32, 8, 1024): 2,
    (torch.float16, True, 4, 32, 8, 1024): 4,
    (torch.float16, False, 4, 32, 8, 1024): 2,
    (torch.bfloat16, False, 2, 28, 4, 1024): 7,
    (torch.float16, True, 2, 28, 4, 1024): 7,
    (torch.float16, False, 2, 28, 4, 1024): 7,
    (torch.bfloat16, True, 3, 28, 4, 1024): 7,
    (torch.bfloat16, False, 3, 28, 4, 1024): 7,
    (torch.float16, True, 3, 28, 4, 1024): 7,
    (torch.float16, False, 3, 28, 4, 1024): 7,
    (torch.bfloat16, True, 4, 28, 4, 1024): 7,
    (torch.bfloat16, False, 4, 28, 4, 1024): 4,
    (torch.float16, True, 4, 28, 4, 1024): 7,
    (torch.float16, False, 4, 28, 4, 1024): 4,
    (torch.bfloat16, True, 1, 48, 8, 1024): 6,
    (torch.bfloat16, False, 1, 48, 8, 1024): 6,
    (torch.float16, True, 1, 48, 8, 1024): 6,
    (torch.float16, False, 1, 48, 8, 1024): 6,
    (torch.bfloat16, True, 2, 48, 8, 1024): 6,
    (torch.bfloat16, False, 2, 48, 8, 1024): 6,
    (torch.float16, True, 2, 48, 8, 1024): 6,
    (torch.float16, False, 2, 48, 8, 1024): 6,
    (torch.bfloat16, True, 3, 48, 8, 1024): 6,
    (torch.bfloat16, False, 3, 48, 8, 1024): 2,
    (torch.float16, True, 3, 48, 8, 1024): 6,
    (torch.float16, False, 3, 48, 8, 1024): 2,
    (torch.bfloat16, True, 4, 48, 8, 1024): 3,
    (torch.bfloat16, False, 4, 48, 8, 1024): 2,
    (torch.float16, True, 4, 48, 8, 1024): 3,
    (torch.float16, False, 4, 48, 8, 1024): 2,
    (torch.bfloat16, True, 1, 64, 8, 2048): 8,
    (torch.bfloat16, False, 1, 64, 8, 2048): 4,
    (torch.float16, True, 1, 64, 8, 2048): 8,
    (torch.float16, False, 1, 64, 8, 2048): 4,
    (torch.bfloat16, True, 2, 64, 8, 2048): 4,
    (torch.bfloat16, False, 2, 64, 8, 2048): 2,
    (torch.float16, True, 2, 64, 8, 2048): 4,
    (torch.float16, False, 2, 64, 8, 2048): 2,
    (torch.bfloat16, True, 3, 64, 8, 2048): 4,
    (torch.bfloat16, False, 3, 64, 8, 2048): 2,
    (torch.float16, True, 3, 64, 8, 2048): 4,
    (torch.float16, False, 3, 64, 8, 2048): 2,
    (torch.bfloat16, True, 4, 64, 8, 2048): 2,
    (torch.bfloat16, False, 4, 64, 8, 2048): 2,
    (torch.float16, True, 4, 64, 8, 2048): 2,
    (torch.float16, False, 4, 64, 8, 2048): 2,
}


def compiler_unsupported_reason():
    """Why the installed Triton cannot build this kernel, or None."""
    try:
        from triton.backends.amd.compiler import HIPOptions
    except ImportError as exc:
        return f"Triton has no AMD backend ({exc})"
    if "llvm_cl_opts" not in HIPOptions.__dataclass_fields__:
        return "Triton's AMD backend has no per-kernel llvm_cl_opts (needs triton-lang/triton#12382)"
    return None


def _default_split(q, k):
    """Split for a shape outside the measured table: the largest even division of the query
    group whose programs still fit the device's CUs in one round (a 1x28-over-4-heads S=1024
    call is 16 programs unsplit and 112 at split 7, which is 4.8x faster)."""
    group = q.shape[1] // k.shape[1]
    cus = torch.cuda.get_device_properties(q.device).multi_processor_count
    units = q.shape[0] * k.shape[1] * (q.shape[2] // 256)
    return max((s for s in range(1, group + 1) if group % s == 0 and units * s <= cus), default=1)


def _backward(q, k, v, o, do, lse, causal):
    split = _MEASURED_SPLITS.get((q.dtype, causal, q.shape[0], q.shape[1], k.shape[1], q.shape[2]))
    if split is None:
        split = _default_split(q, k)
    return attention_backward(q, k, v, o, do, lse, causal=causal, split=split)


def flash_attn_gluon_backward_raw(q, k, v, o, do, lse, causal=False):
    """Return (dq, dk, dv) for [B, H, S, D]-shaped q/k/v/o/do and natural-log FP32 lse [B, HQ, S].

    Head dims 128/128/128 run the kernel in this file; QK 192 with V 128 runs the kernels of
    flash_attn_bwd_gfx950_qk192_v128.  The tensors may be views of another storage order (for
    example the transpose of BSHD storage); the gradients come back with the strides of
    q, k and v.  Repeated calls with the same shapes, strides and dtype replay
    a cached launch plan instead of re-specializing every kernel launch.
    """
    from . import launch_plan

    tensors = (q, k, v, o, do, lse)
    causal = bool(causal)
    if q.shape[-1] == 192 and v.shape[-1] == 128:
        from .flash_attn_bwd_gfx950_qk192_v128 import attention_backward as run
    else:
        run = _backward
    return launch_plan.run(
        launch_plan.signature(tensors, (causal,)),
        tensors,
        lambda ts: run(ts[0], ts[1], ts[2], ts[3], ts[4], ts[5], causal),
    )
