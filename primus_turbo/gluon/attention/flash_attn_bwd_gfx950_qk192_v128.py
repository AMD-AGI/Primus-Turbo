###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""Gluon flash-attention backward for gfx950 (FP16/BF16, QK head dim 192, V head dim 128).

Three launches: a preprocess (Delta = rowsum(O * dO), dQ scratch zeroing), one main kernel,
and a dQ conversion.

* ``_bwd_kernel_k128``: one program owns a 128-row K/V tile (causal: a low tile and its
  mirrored high tile, so every program does the same work) and loops over the query rows in
  32-row steps.  dK and dV stay in registers and are written once; dQ is accumulated per
  step into a native-layout scratch with 16-bit atomics.
* ``_bwd_kernel_k192``: the same with 192-row tiles: 1.5x the work per program at lower
  cost per row, for grids that fill the device several times over.
* ``_bwd_dq_unshuffle`` turns the dQ scratch into the output layout.

dQ is accumulated with 16-bit BF16 atomics across key tiles: its last bits vary between
runs (dK and dV are bitwise repeatable).  dS = P * (dP - Delta) is an MFMA operand in the
input dtype: with FP16 inputs an entry beyond the FP16 range makes dQ and dK non-finite.

Supported inputs: ``[B, H, S, D]``-shaped tensors with unit last stride, FP16 or BF16,
Q/K head dim 192, V/O/dO head dim 128, ``Sq == Skv`` a multiple of 256, as many query
heads as KV heads; FP32 natural-log LSE of shape ``[B, H, S]``.
"""

import torch
import triton
import triton.language as tl
from triton.experimental import gluon
from triton.experimental.gluon import language as gl
from triton.experimental.gluon.language._layouts import (
    DistributedLinearLayout,
    DotOperandLayout,
    PaddedSharedLayout,
    SharedLinearLayout,
)
from triton.experimental.gluon.language.amd import AMDMFMALayout
from triton.experimental.gluon.language.amd.cdna4 import async_copy as cdna4_async
from triton.experimental.gluon.language.amd.cdna4 import buffer_atomic_add, buffer_load, buffer_store
from triton.experimental.gluon.language.amd.cdna4 import buffer_store as _buffer_store_default
from triton.experimental.gluon.language.amd.cdna4 import mfma as _mfma_cdna4
from triton.experimental.gluon.language.amd.cdna4 import mfma as mfma_cdna4


@gluon.jit
def _bwd_preprocess(
    O,
    DO,
    Delta,
    DQ_ACC,
    stride_oz,
    stride_oh,
    stride_om,
    stride_ok,
    stride_doz,
    stride_doh,
    stride_dom,
    stride_dok,
    stride_dz,
    stride_dh,
    stride_dm,
    stride_az,
    stride_ah,
    stride_am,
    stride_ak,
    BLOCK_M: gl.constexpr = 64,
    FULL_ROWS: gl.constexpr = False,
):
    """Aligned preprocess for the native Dqk=192, Dv=128 path."""
    start_m = gl.program_id(0)
    off_h = gl.program_id(1)
    off_z = gl.program_id(2)
    # Visit (b, h) in reverse launch order: the main kernel starts on the low
    # heads, so their dQ scratch zeros and O/dO lines are the most recently
    # touched (cache-resident) when it begins.  A single-batch launch is
    # slower with it and keeps the forward order.
    if gl.num_programs(2) > 1:
        off_h = gl.num_programs(1) - 1 - off_h
        off_z = gl.num_programs(2) - 1 - off_z
    if FULL_ROWS:
        # Whole-line image: 16 lanes own one 256-byte O/dO row and 8 lanes
        # one 128-byte D64 plane of the scratch row, which is zeroed before
        # the O/dO loads are issued.
        nw: gl.constexpr = gl.num_warps()
        row_layout: gl.constexpr = gl.BlockedLayout([1, 8], [4, 16], [nw, 1], [1, 0])
        plane_layout: gl.constexpr = gl.BlockedLayout([1, 8], [8, 8], [nw, 1], [1, 0])
        rows = start_m * BLOCK_M + gl.arange(0, BLOCK_M, layout=gl.SliceLayout(1, row_layout))
        cols = gl.arange(0, 128, layout=gl.SliceLayout(0, row_layout))
        zrows = start_m * BLOCK_M + gl.arange(0, BLOCK_M, layout=gl.SliceLayout(1, plane_layout))
        zcols = gl.arange(0, 64, layout=gl.SliceLayout(0, plane_layout))
        a_base = DQ_ACC + off_z * stride_az + off_h * stride_ah
        zero = gl.zeros([BLOCK_M, 64], DQ_ACC.dtype.element_ty, plane_layout)
        for plane in gl.static_range(3):
            buffer_store(zero, a_base, zrows[:, None] * stride_am + (plane * 64 + zcols[None, :]) * stride_ak)
        o = buffer_load(
            O + off_z * stride_oz + off_h * stride_oh, rows[:, None] * stride_om + cols[None, :] * stride_ok
        ).to(gl.float32)
        do = buffer_load(
            DO + off_z * stride_doz + off_h * stride_doh,
            rows[:, None] * stride_dom + cols[None, :] * stride_dok,
        ).to(gl.float32)
        delta = gl.sum(o * do, axis=1)
        gl.store(Delta + off_z * stride_dz + off_h * stride_dh + rows * stride_dm, delta)
    else:
        gl.static_assert(BLOCK_M == 64)

        body_layout: gl.constexpr = gl.BlockedLayout(
            size_per_thread=[1, 8], threads_per_warp=[16, 4], warps_per_cta=[4, 1], order=[1, 0]
        )
        body_m_layout: gl.constexpr = gl.SliceLayout(dim=1, parent=body_layout)
        body_d_layout: gl.constexpr = gl.SliceLayout(dim=0, parent=body_layout)
        offs_m = start_m * 64 + gl.arange(0, 64, layout=body_m_layout)
        offs_d = gl.arange(0, 128, layout=body_d_layout)

        o_base = O + off_z * stride_oz + off_h * stride_oh
        do_base = DO + off_z * stride_doz + off_h * stride_doh
        a_base = DQ_ACC + off_z * stride_az + off_h * stride_ah
        o_ptrs = o_base + offs_m[:, None] * stride_om + offs_d[None, :] * stride_ok
        do_ptrs = do_base + offs_m[:, None] * stride_dom + offs_d[None, :] * stride_dok
        a_ptrs = a_base + offs_m[:, None] * stride_am + offs_d[None, :] * stride_ak

        o = gl.load(o_ptrs).to(gl.float32)
        do = gl.load(do_ptrs).to(gl.float32)
        gl.store(a_ptrs, 0.0)
        delta = gl.sum(o * do, axis=1)

        # Dv=128 supplies exactly the live reduction columns.  Zero the remaining
        # 64 FP32 dQ-accumulator columns with a second, independently distributed
        # image instead of padding O/dO to D=256 and masking all four operations.
        high_layout: gl.constexpr = gl.BlockedLayout(
            size_per_thread=[1, 4], threads_per_warp=[16, 4], warps_per_cta=[4, 1], order=[1, 0]
        )
        high_m_layout: gl.constexpr = gl.SliceLayout(dim=1, parent=high_layout)
        high_d_layout: gl.constexpr = gl.SliceLayout(dim=0, parent=high_layout)
        high_m = start_m * 64 + gl.arange(0, 64, layout=high_m_layout)
        high_d = gl.arange(0, 64, layout=high_d_layout)
        high_ptrs = a_base + high_m[:, None] * stride_am + (128 + high_d[None, :]) * stride_ak
        gl.store(high_ptrs, 0.0)
        gl.store(Delta + off_z * stride_dz + off_h * stride_dh + offs_m * stride_dm, delta)


_LOG2E = tl.constexpr(1.44269504089)


@gluon.jit
def issue_async_load_v(
    v_smem,
    v_base,
    start_n,
    stride_vk,
    stride_vn,
    seqlen_k,
    MAX_SEQLENS_K: gl.constexpr,
    BLOCK_N: gl.constexpr,
    BLOCK_DMODEL: gl.constexpr,
    ACTUAL_BLOCK_DMODEL: gl.constexpr,
    v_async_layout: gl.constexpr,
    COMMIT: gl.constexpr = True,
):
    SEQK = MAX_SEQLENS_K
    v_offs_n_layout: gl.constexpr = gl.SliceLayout(dim=1, parent=v_async_layout)
    v_offs_d_layout: gl.constexpr = gl.SliceLayout(dim=0, parent=v_async_layout)
    v_offs_n = gl.arange(0, BLOCK_N, layout=v_offs_n_layout)
    v_offs_d = gl.arange(0, BLOCK_DMODEL, layout=v_offs_d_layout)
    v_offsets = (start_n + v_offs_n[:, None]) * stride_vk + v_offs_d[None, :] * stride_vn

    v_mask = (start_n + v_offs_n[:, None]) < SEQK
    if ACTUAL_BLOCK_DMODEL != BLOCK_DMODEL:
        v_mask = v_mask & (v_offs_d[None, :] < ACTUAL_BLOCK_DMODEL)
    cdna4_async.buffer_load_to_shared(v_smem, v_base, v_offsets, mask=v_mask, other=0.0)
    if COMMIT:
        cdna4_async.commit_group()


@gluon.jit
def _issue_d192_q32_xor_async(
    dst,
    base,
    start_m,
    stride_m,
    stride_d,
    MAX_SEQLENS_Q: gl.constexpr,
    BLOCK_M: gl.constexpr,
    DH: gl.constexpr,
    async_layout: gl.constexpr,
    COMMIT: gl.constexpr,
):
    """Load Q/dO pre-permuted for a row8/column16 XOR LDS view."""
    row_layout: gl.constexpr = gl.SliceLayout(dim=1, parent=async_layout)
    col_layout: gl.constexpr = gl.SliceLayout(dim=0, parent=async_layout)
    offs_m = gl.arange(0, BLOCK_M, layout=row_layout)
    offs_d = gl.arange(0, DH, layout=col_layout)
    source_d = offs_d[None, :] ^ ((offs_m[:, None] & 8) << 1)
    offsets = (start_m + offs_m[:, None]) * stride_m + source_d * stride_d
    offsets = gl.max_contiguous(offsets, [1, 8])
    offsets = gl.multiple_of(offsets, [1, 8])
    row_mask = (start_m + offs_m[:, None]) < MAX_SEQLENS_Q
    cdna4_async.buffer_load_to_shared(dst, base, offsets, mask=row_mask, other=0.0)
    if COMMIT:
        cdna4_async.commit_group()


@gluon.jit
def do_mma(MMA_TYPE: gl.constexpr, a, b, c):
    """MI350 path: always use CDNA4 MFMA."""
    return mfma_cdna4(a, b, c)


@gluon.jit
def _k128_rot_score_dp(
    k_lo_dot,
    k_hi_dot,
    v_lo_dot,
    q_lo_s,
    q_hi_s,
    do_lo_s,
    qt_op1_nm,
    dot_op1_nm,
    mma_nm,
    BLOCK_N: gl.constexpr,
    BLOCK_M: gl.constexpr,
):
    """Raw score S^T = K Q^T and dP^T = V dO^T for one staged Q32 block."""
    qt_lo = cdna4_async.load_shared_relaxed(q_lo_s.permute([1, 0]), qt_op1_nm)
    st = gl.zeros([BLOCK_N, BLOCK_M], dtype=gl.float32, layout=mma_nm)
    st = do_mma("mfma_cdna4", k_lo_dot, qt_lo, st)
    qt_hi = cdna4_async.load_shared_relaxed(q_hi_s.permute([1, 0]), qt_op1_nm)
    st = do_mma("mfma_cdna4", k_hi_dot, qt_hi, st)
    dot_lo = cdna4_async.load_shared_relaxed(do_lo_s.permute([1, 0]), dot_op1_nm)
    dpt = gl.zeros([BLOCK_N, BLOCK_M], dtype=gl.float32, layout=mma_nm)
    dpt = do_mma("mfma_cdna4", v_lo_dot, dot_lo, dpt)
    return st, dpt


@gluon.jit
def _atomic_d192_native_dq64(
    dqacc_base, values, m_start, PLANE: gl.constexpr, MAX_SEQLENS_Q: gl.constexpr, mask=True
):
    """Publish one native MFMA D64 fragment into packed A16 scratch."""
    gl.static_assert(dqacc_base.dtype.element_ty == gl.bfloat16 or dqacc_base.dtype.element_ty == gl.float16)
    values = values.to(dqacc_base.dtype.element_ty)
    values = values.reshape([2, 2, 2, 2, 2, 2, 2, 2, 2, 2])
    values = values.permute([4, 5, 8, 6, 7, 0, 1, 2, 3, 9])
    values = values.reshape([16 * 64])
    swizzled_layout: gl.constexpr = values.type.layout
    offsets = PLANE * MAX_SEQLENS_Q * 64 + m_start * 64 + gl.arange(0, 16 * 64, layout=swizzled_layout)
    buffer_atomic_add(dqacc_base, offsets, values, mask=mask, sem="relaxed", scope="gpu")


@gluon.jit
def _publish_d192_dq16_fragment(
    ds_q,
    k_smem,
    dqacc_base,
    dq_off,
    dq_mask,
    m_start,
    k_op1_md,
    mma_md,
    SM_SCALE: gl.constexpr,
    PLANE: gl.constexpr,
    MAX_SEQLENS_Q: gl.constexpr,
):
    """Compute and publish one short-lived M16xD64 dQ contribution."""
    kt_q = cdna4_async.load_shared_relaxed(k_smem, k_op1_md)
    d_q_frag = gl.zeros([16, 64], dtype=gl.float32, layout=mma_md)
    d_q_frag = do_mma("mfma_cdna4", ds_q, kt_q, d_q_frag) * SM_SCALE
    if dqacc_base.dtype.element_ty == gl.bfloat16 or dqacc_base.dtype.element_ty == gl.float16:
        _atomic_d192_native_dq64(dqacc_base, d_q_frag, m_start, PLANE, MAX_SEQLENS_Q)
    else:
        buffer_atomic_add(dqacc_base, dq_off, d_q_frag, mask=dq_mask, sem="relaxed", scope="gpu")


@gluon.jit
def _k128_acc_mma(a, b, acc, ACC_CLASS: gl.constexpr = 0):
    """Persistent dK/dV update with an optional register class (1=AGPR, 2=VGPR)."""
    if ACC_CLASS == 1:
        return _mfma_cdna4(a, b, acc, cd_regclass="a")
    if ACC_CLASS == 2:
        return _mfma_cdna4(a, b, acc, cd_regclass="v")
    return do_mma("mfma_cdna4", a, b, acc)


@gluon.jit
def _dkdv_fused_wide_iter_rot(
    m_blk,
    n0,
    qk_scale,
    lse_base,
    de_base,
    dqacc_base,
    stride_lm,
    stride_dem,
    stride_am,
    stride_ak,
    k_lo_smem,
    k_hi_smem,
    k_lo_dot,
    k_hi_dot,
    v_lo_dot,
    q_lo_s,
    q_hi_s,
    do_lo_s,
    q_lo_n,
    q_hi_n,
    do_lo_n,
    ds_smem,
    st,
    dpt,
    lse_m,
    de_m,
    dk_lo,
    dk_hi,
    dv_lo,
    qt_op1_nm,
    dot_op1_nm,
    pt_op0_nd,
    do_op1_nd,
    dst_op0_nd,
    q_op1_nd,
    dq16_ds_op0_md,
    dq16_k_op1_md,
    dq16_mma_md,
    dq16_m,
    dq16_d,
    mma_nm,
    nm_row,
    nm_col,
    SM_SCALE: gl.constexpr,
    DH: gl.constexpr,
    MAX_SEQLENS_Q: gl.constexpr,
    MAX_SEQLENS_K: gl.constexpr,
    IS_CAUSAL: gl.constexpr,
    BLOCK_M: gl.constexpr,
    BLOCK_N: gl.constexpr,
    Qdt: gl.constexpr,
    DOdt: gl.constexpr,
    HAS_NEXT: gl.constexpr,
    K128_ACC_CLASS: gl.constexpr = 0,
):
    """One rotated K128 Q32 step.

    The raw score/dP of this block arrive from the previous step; the next
    block's score/dP MFMAs are issued first so they can overlap this block's
    softmax and dS VALU work.
    """
    m0 = m_blk * BLOCK_M
    offs_m_col = m0 + gl.arange(0, BLOCK_M, layout=nm_col)
    if HAS_NEXT:
        # Next block's statistics: a full step of latency cover.
        lse_n = gl.load(lse_base + (offs_m_col + BLOCK_M) * stride_lm)
        de_n = gl.load(de_base + (offs_m_col + BLOCK_M) * stride_dem)
    else:
        lse_n = lse_m
        de_n = de_m
    if HAS_NEXT:
        st_n, dpt_n = _k128_rot_score_dp(
            k_lo_dot,
            k_hi_dot,
            v_lo_dot,
            q_lo_n,
            q_hi_n,
            do_lo_n,
            qt_op1_nm,
            dot_op1_nm,
            mma_nm,
            BLOCK_N,
            BLOCK_M,
        )
    else:
        st_n = st
        dpt_n = dpt
    st_scaled = st * qk_scale - lse_m[None, :] * _LOG2E
    if IS_CAUSAL:
        if (n0 + BLOCK_N - 1) > (m0 + (MAX_SEQLENS_K - MAX_SEQLENS_Q)):
            offs_n_r = n0 + gl.arange(0, BLOCK_N, layout=nm_row)
            boundary = offs_m_col[None, :] + (MAX_SEQLENS_K - MAX_SEQLENS_Q)
            st_scaled = gl.where(
                offs_n_r[:, None] <= boundary,
                st_scaled,
                gl.full([BLOCK_N, BLOCK_M], float("-inf"), dtype=gl.float32, layout=mma_nm),
            )
    pt = gl.exp2(st_scaled)
    dst = pt * (dpt - de_m[None, :])
    dst_c = dst.to(Qdt)

    gl.barrier()
    ds_smem.store(dst_c)
    gl.barrier()
    ds_q0 = cdna4_async.load_shared_relaxed(ds_smem.permute([1, 0]).slice(0, 16, dim=0), dq16_ds_op0_md)
    m_q0 = m0 + gl.arange(0, 16, layout=dq16_m)
    m_q1 = m_q0 + 16
    d_q64 = gl.arange(0, 64, layout=dq16_d)
    dq_off0 = (m_q0[:, None] * stride_am + d_q64[None, :] * stride_ak).to(gl.int32)
    dq_off1 = (m_q1[:, None] * stride_am + d_q64[None, :] * stride_ak).to(gl.int32)
    dq_mask0 = m_q0[:, None] < MAX_SEQLENS_Q
    dq_mask1 = m_q1[:, None] < MAX_SEQLENS_Q
    _publish_d192_dq16_fragment(
        ds_q0,
        k_lo_smem.slice(0, 64, dim=1),
        dqacc_base,
        dq_off0,
        dq_mask0,
        m0,
        dq16_k_op1_md,
        dq16_mma_md,
        SM_SCALE,
        0,
        MAX_SEQLENS_Q,
    )
    _publish_d192_dq16_fragment(
        ds_q0,
        k_lo_smem.slice(64, 64, dim=1),
        dqacc_base,
        dq_off0 + 64 * stride_ak,
        dq_mask0,
        m0,
        dq16_k_op1_md,
        dq16_mma_md,
        SM_SCALE,
        1,
        MAX_SEQLENS_Q,
    )
    _publish_d192_dq16_fragment(
        ds_q0,
        k_hi_smem,
        dqacc_base,
        dq_off0 + DH * stride_ak,
        dq_mask0,
        m0,
        dq16_k_op1_md,
        dq16_mma_md,
        SM_SCALE,
        2,
        MAX_SEQLENS_Q,
    )
    pt_d = gl.convert_layout(pt.to(DOdt), pt_op0_nd)
    do_lo_r = cdna4_async.load_shared_relaxed(do_lo_s, do_op1_nd)
    dv_lo = _k128_acc_mma(pt_d, do_lo_r, dv_lo, K128_ACC_CLASS)
    ds_q1 = cdna4_async.load_shared_relaxed(ds_smem.permute([1, 0]).slice(16, 16, dim=0), dq16_ds_op0_md)
    _publish_d192_dq16_fragment(
        ds_q1,
        k_lo_smem.slice(0, 64, dim=1),
        dqacc_base,
        dq_off1,
        dq_mask1,
        m0 + 16,
        dq16_k_op1_md,
        dq16_mma_md,
        SM_SCALE,
        0,
        MAX_SEQLENS_Q,
    )
    _publish_d192_dq16_fragment(
        ds_q1,
        k_lo_smem.slice(64, 64, dim=1),
        dqacc_base,
        dq_off1 + 64 * stride_ak,
        dq_mask1,
        m0 + 16,
        dq16_k_op1_md,
        dq16_mma_md,
        SM_SCALE,
        1,
        MAX_SEQLENS_Q,
    )
    _publish_d192_dq16_fragment(
        ds_q1,
        k_hi_smem,
        dqacc_base,
        dq_off1 + DH * stride_ak,
        dq_mask1,
        m0 + 16,
        dq16_k_op1_md,
        dq16_mma_md,
        SM_SCALE,
        2,
        MAX_SEQLENS_Q,
    )
    dst_d = gl.convert_layout(dst_c, dst_op0_nd)
    q_lo_r = cdna4_async.load_shared_relaxed(q_lo_s, q_op1_nd)
    dk_lo = _k128_acc_mma(dst_d, q_lo_r, dk_lo, K128_ACC_CLASS)
    q_hi_r = cdna4_async.load_shared_relaxed(q_hi_s, q_op1_nd)
    dk_hi = _k128_acc_mma(dst_d, q_hi_r, dk_hi, K128_ACC_CLASS)
    return dk_lo, dk_hi, dv_lo, st_n, dpt_n, lse_n, de_n


@gluon.jit
def _k128_wait_vmcnt_12():
    """Wait for all but the 12 youngest vector-memory ops.

    In the rotated K128 loop every step issues its far Q/dO stage first (held
    in place by a sched_barrier), then two statistics loads and exactly 12 dQ
    atomics (six M16xD64 fragments, two packed atomics each).  Leaving those
    12 in flight still retires the stage the next step reads, without
    draining the previous step's atomics.
    """
    return gl.inline_asm_elementwise("s_waitcnt vmcnt(12)", "=s", [], dtype=gl.int32, is_pure=False, pack=1)


@gluon.jit
def _k128_settle(x):
    """Opaque identity that reads x here, so its pending global load is
    retired at this point instead of at a later use behind newer loads."""
    return gl.inline_asm_elementwise("", "=v,0", [x], dtype=x.dtype, is_pure=False, pack=1)


@gluon.jit
def _compute_d192_dq16_fragment(ds_q, k_smem, k_op1_md, mma_md, SM_SCALE: gl.constexpr):
    """Compute one M16xD64 dQ tile without publishing it yet."""
    kt_q = cdna4_async.load_shared_relaxed(k_smem, k_op1_md)
    d_q_frag = gl.zeros([16, 64], dtype=gl.float32, layout=mma_md)
    return do_mma("mfma_cdna4", ds_q, kt_q, d_q_frag) * SM_SCALE


@gluon.jit
def _dkdv_fused_wide_iter(
    m_blk,
    n0,
    qk_scale,
    q_base,
    do_base,
    lse_base,
    de_base,
    dqacc_base,
    stride_qm,
    stride_qk,
    stride_dom,
    stride_dok,
    stride_lm,
    stride_dem,
    stride_am,
    stride_ak,
    k_lo_smem,
    k_hi_smem,
    v_lo_smem,
    k_lo_dot,
    k_hi_dot,
    v_lo_dot,
    q_lo_smem,
    q_hi_smem,
    do_lo_smem,
    ds_smem,
    next_do_smem,
    next_m0,
    prefetched_lse,
    dk_lo,
    dk_hi,
    dv_lo,
    dq_pending,
    dq_pending_off,
    publish_pending,
    k_op0_nm,
    qt_op1_nm,
    v_op0_nm,
    dot_op1_nm,
    pt_op0_nd,
    do_op1_nd,
    dst_op0_nd,
    q_op1_nd,
    kt_op0_dm,
    dst_op1_dm,
    dq16_ds_op0_md,
    dq16_k_op1_md,
    dq16_mma_md,
    dq16_m,
    dq16_d,
    mma_nm,
    mma_nd,
    mma_dm,
    nm_row,
    nm_col,
    dm_row,
    dm_col,
    q_async_layout,
    SM_SCALE: gl.constexpr,
    DH: gl.constexpr,
    ACTUAL_BLOCK_DMODEL: gl.constexpr,
    MAX_SEQLENS_Q: gl.constexpr,
    MAX_SEQLENS_K: gl.constexpr,
    IS_CAUSAL: gl.constexpr,
    BLOCK_M: gl.constexpr,
    BLOCK_N: gl.constexpr,
    Qdt: gl.constexpr,
    DOdt: gl.constexpr,
    PREFETCH_NEXT: gl.constexpr,
    TAIL: gl.constexpr,
    PREFETCH_LSE: gl.constexpr,
    DELAY_FINAL_DQ: gl.constexpr,
    K128_ACC_CLASS: gl.constexpr = 0,
):
    m0 = m_blk * BLOCK_M
    ADVANCE_NEXT_DO: gl.constexpr = PREFETCH_NEXT and DELAY_FINAL_DQ and MAX_SEQLENS_Q >= 1024

    offs_m_col = m0 + gl.arange(0, BLOCK_M, layout=nm_col)
    m_keep = offs_m_col < MAX_SEQLENS_Q
    if PREFETCH_LSE:
        lse_m = prefetched_lse.slice(0, BLOCK_M, dim=0).load(nm_col)
    else:
        lse_m = gl.load(lse_base + offs_m_col * stride_lm, mask=m_keep, other=0.0)
    de_m = gl.load(de_base + offs_m_col * stride_dem, mask=m_keep, other=0.0)

    st = gl.zeros([BLOCK_N, BLOCK_M], dtype=gl.float32, layout=mma_nm)
    qt_lo = cdna4_async.load_shared_relaxed(q_lo_smem.permute([1, 0]), qt_op1_nm)
    if ADVANCE_NEXT_DO:
        # Long underfilled paired-causal owners give next-dO one score MFMA
        # more lead time before the following input handoff.  Shorter loops
        # retain the later request because they do not amortize this move.
        _issue_d192_q32_xor_async(
            next_do_smem,
            do_base,
            next_m0,
            stride_dom,
            stride_dok,
            MAX_SEQLENS_Q,
            BLOCK_M,
            DH,
            q_async_layout,
            True,
        )
    st = do_mma("mfma_cdna4", k_lo_dot, qt_lo, st)
    if PREFETCH_NEXT and not ADVANCE_NEXT_DO:
        _issue_d192_q32_xor_async(
            next_do_smem,
            do_base,
            next_m0,
            stride_dom,
            stride_dok,
            MAX_SEQLENS_Q,
            BLOCK_M,
            DH,
            q_async_layout,
            True,
        )
    EARLY_DS_REUSE_FENCE: gl.constexpr = (
        PREFETCH_LSE and MAX_SEQLENS_Q >= 768 and (MAX_SEQLENS_Q % BLOCK_M == 0)
    )
    if EARLY_DS_REUSE_FENCE:
        # Long paired loops can cover the mandatory dS-reuse fence with the
        # first score MFMA and next-dO request.  Short loops retain the later
        # parent fence because their different wait schedule does not amortize
        # this move.
        gl.barrier()

    if DELAY_FINAL_DQ:
        # Publish the preceding Q32 iteration's final M16xD64 dQ fragment
        # after the first score MFMA. The independent high-score recurrence,
        # softmax, and dP work can now cover this atomic request. The first
        # iteration predicates the synthetic pending fragment off.
        if dqacc_base.dtype.element_ty == gl.bfloat16 or dqacc_base.dtype.element_ty == gl.float16:
            _atomic_d192_native_dq64(dqacc_base, dq_pending, m0 - 16, 2, MAX_SEQLENS_Q, publish_pending)
        else:
            buffer_atomic_add(
                dqacc_base, dq_pending_off, dq_pending, mask=publish_pending, sem="relaxed", scope="gpu"
            )

    # Exact D64 high slice: unlike the generic staged path, this avoids a
    # zero-padded D128 score reduction.
    qt_hi = cdna4_async.load_shared_relaxed(q_hi_smem.permute([1, 0]), qt_op1_nm)
    st = do_mma("mfma_cdna4", k_hi_dot, qt_hi, st)

    st_scaled = st * qk_scale - lse_m[None, :] * _LOG2E
    if TAIL:
        st_scaled = gl.where(
            m_keep[None, :],
            st_scaled,
            gl.full([BLOCK_N, BLOCK_M], float("-inf"), dtype=gl.float32, layout=mma_nm),
        )
    if MAX_SEQLENS_K % BLOCK_N != 0:
        if (n0 + BLOCK_N) > MAX_SEQLENS_K:
            offs_n_r = n0 + gl.arange(0, BLOCK_N, layout=nm_row)
            st_scaled = gl.where(
                offs_n_r[:, None] < MAX_SEQLENS_K,
                st_scaled,
                gl.full([BLOCK_N, BLOCK_M], float("-inf"), dtype=gl.float32, layout=mma_nm),
            )
    if IS_CAUSAL:
        if (n0 + BLOCK_N - 1) > (m0 + (MAX_SEQLENS_K - MAX_SEQLENS_Q)):
            offs_n_r = n0 + gl.arange(0, BLOCK_N, layout=nm_row)
            boundary = offs_m_col[None, :] + (MAX_SEQLENS_K - MAX_SEQLENS_Q)
            st_scaled = gl.where(
                offs_n_r[:, None] <= boundary,
                st_scaled,
                gl.full([BLOCK_N, BLOCK_M], float("-inf"), dtype=gl.float32, layout=mma_nm),
            )
    pt = gl.exp2(st_scaled)

    dpt = gl.zeros([BLOCK_N, BLOCK_M], dtype=gl.float32, layout=mma_nm)
    dot_lo = cdna4_async.load_shared_relaxed(do_lo_smem.permute([1, 0]), dot_op1_nm)
    dpt = do_mma("mfma_cdna4", v_lo_dot, dot_lo, dpt)
    dst = pt * (dpt - de_m[None, :])
    dst_c = dst.to(Qdt)

    # dQ^T[D,M] += K^T[D,N] @ dS^T[N,M]. The two fp32 atomics use disjoint
    # D ranges, and the high MFMA computes only the real D64 slice.
    # Paired schedules have enough work per CTA to repay an explicit striped
    # dS handoff; it removes most bank conflicts from the compiler-generated
    # cross-wave conversion. Underfilled schedules retain the cheaper convert.
    if not EARLY_DS_REUSE_FENCE:
        gl.barrier()
    ds_smem.store(dst_c)
    gl.barrier()
    # Publish dQ as six M16xD64 fragments.  This retains the production
    # Q32 score/dK/dV tile, while shortening each dQ accumulator lifetime
    # and exposing atomics between MFMA groups to the scheduler.
    ds_q0 = cdna4_async.load_shared_relaxed(ds_smem.permute([1, 0]).slice(0, 16, dim=0), dq16_ds_op0_md)
    m_q0 = m0 + gl.arange(0, 16, layout=dq16_m)
    m_q1 = m_q0 + 16
    d_q64 = gl.arange(0, 64, layout=dq16_d)
    dq_off0 = (m_q0[:, None] * stride_am + d_q64[None, :] * stride_ak).to(gl.int32)
    dq_off1 = (m_q1[:, None] * stride_am + d_q64[None, :] * stride_ak).to(gl.int32)
    dq_mask0 = m_q0[:, None] < MAX_SEQLENS_Q
    dq_mask1 = m_q1[:, None] < MAX_SEQLENS_Q

    _publish_d192_dq16_fragment(
        ds_q0,
        k_lo_smem.slice(0, 64, dim=1),
        dqacc_base,
        dq_off0,
        dq_mask0,
        m0,
        dq16_k_op1_md,
        dq16_mma_md,
        SM_SCALE,
        0,
        MAX_SEQLENS_Q,
    )
    _publish_d192_dq16_fragment(
        ds_q0,
        k_lo_smem.slice(64, 64, dim=1),
        dqacc_base,
        dq_off0 + 64 * stride_ak,
        dq_mask0,
        m0,
        dq16_k_op1_md,
        dq16_mma_md,
        SM_SCALE,
        1,
        MAX_SEQLENS_Q,
    )
    _publish_d192_dq16_fragment(
        ds_q0,
        k_hi_smem,
        dqacc_base,
        dq_off0 + DH * stride_ak,
        dq_mask0,
        m0,
        dq16_k_op1_md,
        dq16_mma_md,
        SM_SCALE,
        2,
        MAX_SEQLENS_Q,
    )

    # Drain the first M-half's atomics behind the independent dV update.
    pt_d = gl.convert_layout(pt.to(DOdt), pt_op0_nd)
    do_lo_r = cdna4_async.load_shared_relaxed(do_lo_smem, do_op1_nd)
    dv_lo = _k128_acc_mma(pt_d, do_lo_r, dv_lo, K128_ACC_CLASS)

    ds_q1 = cdna4_async.load_shared_relaxed(ds_smem.permute([1, 0]).slice(16, 16, dim=0), dq16_ds_op0_md)
    _publish_d192_dq16_fragment(
        ds_q1,
        k_lo_smem.slice(0, 64, dim=1),
        dqacc_base,
        dq_off1,
        dq_mask1,
        m0 + 16,
        dq16_k_op1_md,
        dq16_mma_md,
        SM_SCALE,
        0,
        MAX_SEQLENS_Q,
    )
    _publish_d192_dq16_fragment(
        ds_q1,
        k_lo_smem.slice(64, 64, dim=1),
        dqacc_base,
        dq_off1 + 64 * stride_ak,
        dq_mask1,
        m0 + 16,
        dq16_k_op1_md,
        dq16_mma_md,
        SM_SCALE,
        1,
        MAX_SEQLENS_Q,
    )
    if DELAY_FINAL_DQ and PREFETCH_NEXT:
        # Carry only the final D64 fragment (four FP32 values per thread)
        # into the next query iteration. The peeled final iteration keeps
        # the original immediate publication, so no extra drain phase is
        # required after the loop.
        dq_pending = _compute_d192_dq16_fragment(ds_q1, k_hi_smem, dq16_k_op1_md, dq16_mma_md, SM_SCALE)
        dq_pending_off = dq_off1 + DH * stride_ak
    else:
        _publish_d192_dq16_fragment(
            ds_q1,
            k_hi_smem,
            dqacc_base,
            dq_off1 + DH * stride_ak,
            dq_mask1,
            m0 + 16,
            dq16_k_op1_md,
            dq16_mma_md,
            SM_SCALE,
            2,
            MAX_SEQLENS_Q,
        )

    # Drain the second M-half's atomics behind the two dK updates.
    dst_d = gl.convert_layout(dst_c, dst_op0_nd)
    q_lo_r = cdna4_async.load_shared_relaxed(q_lo_smem, q_op1_nd)
    dk_lo = _k128_acc_mma(dst_d, q_lo_r, dk_lo, K128_ACC_CLASS)
    q_hi_r = cdna4_async.load_shared_relaxed(q_hi_smem, q_op1_nd)
    dk_hi = _k128_acc_mma(dst_d, q_hi_r, dk_hi, K128_ACC_CLASS)
    return dk_lo, dk_hi, dv_lo, dq_pending, dq_pending_off


@gluon.jit
def _issue_d192_lse_async(
    dst,
    base,
    start_m,
    stride_m,
    MAX_SEQLENS_Q: gl.constexpr,
    BLOCK_M: gl.constexpr,
    async_layout: gl.constexpr,
):
    """Attach one FP32 LSE row to the current Q async-copy group."""
    offs_m = gl.arange(0, 2 * BLOCK_M, layout=async_layout)
    logical_m = start_m + (offs_m & (BLOCK_M - 1))
    offsets = (logical_m * stride_m).to(gl.int32)
    cdna4_async.buffer_load_to_shared(dst, base, offsets, mask=logical_m < MAX_SEQLENS_Q, other=0.0)


@gluon.jit
def _bwd_kernel_k128(
    Q,
    K,
    V,
    DO,
    LSE,
    Delta,
    DK,
    DV,
    DQ_ACC,
    SM_SCALE: gl.constexpr,
    stride_qz,
    stride_qh,
    stride_qm,
    stride_qk,
    stride_kz,
    stride_kh,
    stride_kn,
    stride_kk,
    stride_vz,
    stride_vh,
    stride_vn,
    stride_vk,
    stride_doz,
    stride_doh,
    stride_dom,
    stride_dok,
    stride_lz,
    stride_lh,
    stride_lm,
    stride_dez,
    stride_deh,
    stride_dem,
    stride_dkz,
    stride_dkh,
    stride_dkn,
    stride_dkk,
    stride_dvz,
    stride_dvh,
    stride_dvn,
    stride_dvk,
    stride_az,
    stride_ah,
    stride_am,
    stride_ak,
    HQ: gl.constexpr,
    HK: gl.constexpr,
    ACTUAL_BLOCK_DMODEL: gl.constexpr,
    VALUE_HEAD_DIM: gl.constexpr,
    MAX_SEQLENS_Q: gl.constexpr,
    MAX_SEQLENS_K: gl.constexpr,
    IS_CAUSAL: gl.constexpr,
    BLOCK_M: gl.constexpr,
    BLOCK_N: gl.constexpr,
    PAIR_CAUSAL: gl.constexpr = False,
    ALTERNATE_PAIR_ORDER: gl.constexpr = False,
    OVERLAP_FIRST_PROLOGUE: gl.constexpr = False,
    K128_ACC_CLASS: gl.constexpr = 0,
    ROTATE_SCORE: gl.constexpr = False,
):
    num_warps: gl.constexpr = gl.num_warps()
    gl.static_assert(ACTUAL_BLOCK_DMODEL == 192)
    gl.static_assert(VALUE_HEAD_DIM == 128)
    gl.static_assert(BLOCK_M == 32 and BLOCK_N == 128 and num_warps == 4)
    pid_n = gl.program_id(0)
    off_h_q = gl.program_id(1)
    off_z = gl.program_id(2)
    off_h_k = off_h_q * HK // HQ
    DH: gl.constexpr = 128
    QK_HI: gl.constexpr = ACTUAL_BLOCK_DMODEL - DH
    qk_scale: gl.constexpr = SM_SCALE * _LOG2E
    # Let the existing Q input handoff cover the score-critical LSE request.
    # Delta stays direct because dS consumes it later. Restrict the extra LDS
    # stage to the same underfilled aligned topology as the prologue overlap.
    PARENT_STAGE_ROW_LSE: gl.constexpr = (
        OVERLAP_FIRST_PROLOGUE and MAX_SEQLENS_Q >= 768 and MAX_SEQLENS_Q % BLOCK_M == 0
    )
    STAGE_ROW_LSE: gl.constexpr = PARENT_STAGE_ROW_LSE
    DELAY_FINAL_DQ: gl.constexpr = PARENT_STAGE_ROW_LSE and PAIR_CAUSAL
    # Direct input-dtype publication needs the same explicit M16xD64 dQ
    # fragments and native permutation as the paired owner, even when this
    # K128 launch assigns only one key tile to each CTA.  The ordinary
    # unpaired FP32 path keeps its wider D128xM32 accumulation layout.
    gl.static_assert(DQ_ACC.dtype.element_ty == gl.bfloat16 or DQ_ACC.dtype.element_ty == gl.float16)
    # The completed dK/dV rows are not consumed again in this kernel.  In the
    # measured paired-causal cache-working-set band, mark their stores as
    # streaming so they do not displace Q/dO rows reused by the second tile
    # pass.  Short and longer loops retain the default temporal policy.
    STREAM_PAIRED_OUTPUT: gl.constexpr = PAIR_CAUSAL and MAX_SEQLENS_Q >= 768 and MAX_SEQLENS_Q <= 1024

    mma_nm: gl.constexpr = AMDMFMALayout(
        version=4, instr_shape=[16, 16, 32], transposed=True, warps_per_cta=[num_warps, 1]
    )
    mma_nd: gl.constexpr = AMDMFMALayout(
        version=4, instr_shape=[16, 16, 32], transposed=True, warps_per_cta=[num_warps, 1]
    )
    mma_dm: gl.constexpr = AMDMFMALayout(
        version=4, instr_shape=[16, 16, 32], transposed=True, warps_per_cta=[num_warps, 1]
    )
    KW: gl.constexpr = 8
    k_op0_nm: gl.constexpr = DotOperandLayout(0, mma_nm, k_width=KW)
    qt_op1_nm: gl.constexpr = DotOperandLayout(1, mma_nm, k_width=KW)
    v_op0_nm: gl.constexpr = DotOperandLayout(0, mma_nm, k_width=KW)
    dot_op1_nm: gl.constexpr = DotOperandLayout(1, mma_nm, k_width=KW)
    pt_op0_nd: gl.constexpr = DotOperandLayout(0, mma_nd, k_width=KW)
    do_op1_nd: gl.constexpr = DotOperandLayout(1, mma_nd, k_width=KW)
    dst_op0_nd: gl.constexpr = DotOperandLayout(0, mma_nd, k_width=KW)
    q_op1_nd: gl.constexpr = DotOperandLayout(1, mma_nd, k_width=KW)
    kt_op0_dm: gl.constexpr = DotOperandLayout(0, mma_dm, k_width=KW)
    dst_op1_dm: gl.constexpr = DotOperandLayout(1, mma_dm, k_width=KW)
    dq16_mma_md: gl.constexpr = AMDMFMALayout(
        version=4, instr_shape=[16, 16, 32], transposed=True, warps_per_cta=[1, num_warps]
    )
    dq16_ds_op0_md: gl.constexpr = DotOperandLayout(0, dq16_mma_md, k_width=KW)
    dq16_k_op1_md: gl.constexpr = DotOperandLayout(1, dq16_mma_md, k_width=KW)
    nm_row: gl.constexpr = gl.SliceLayout(dim=1, parent=mma_nm)
    nm_col: gl.constexpr = gl.SliceLayout(dim=0, parent=mma_nm)
    dm_row: gl.constexpr = gl.SliceLayout(dim=1, parent=mma_dm)
    dm_col: gl.constexpr = gl.SliceLayout(dim=0, parent=mma_dm)
    dq16_m: gl.constexpr = gl.SliceLayout(dim=1, parent=dq16_mma_md)
    dq16_d: gl.constexpr = gl.SliceLayout(dim=0, parent=dq16_mma_md)

    # 128x128 K/V DMA: same proven 64-row mapping plus a per-thread row-64 bit.
    kv_async_layout: gl.constexpr = DistributedLinearLayout(
        reg_bases=[[0, 1], [0, 2], [0, 4], [8, 0], [4, 0], [64, 0]],
        lane_bases=[[0, 8], [0, 16], [0, 32], [0, 64], [16, 0], [32, 0]],
        warp_bases=[[1, 0], [2, 0]],
        block_bases=[],
        shape=[BLOCK_N, DH],
    )
    kv_offset_bases: gl.constexpr = [
        [0, 1],
        [0, 2],
        [0, 4],
        [0, 8],
        [0, 16],
        [0, 32],
        [0, 64],
        [16, 0],
        [32, 0],
        [64, 0],
        [1, 0],
        [2, 0],
        [4, 0],
        [8, 0],
    ]
    kv_smem_layout: gl.constexpr = PaddedSharedLayout(
        interval_padding_pairs=[[512, 32]], offset_bases=kv_offset_bases, cga_layout=[], shape=[BLOCK_N, DH]
    )

    # Store K as row-major 16x16 tiles.  bf16x8 global transactions stay
    # contiguous, while the upper D bits move behind the low N bits so normal
    # score reads and transposed dQ reads do not hammer the same LDS banks.
    k_lo_offset_bases: gl.constexpr = [
        [0, 1],
        [0, 2],
        [0, 4],
        [0, 8],
        [1, 0],
        [2, 0],
        [4, 0],
        [8, 0],
        [0, 16],
        [0, 32],
        [0, 64],
        [16, 0],
        [32, 0],
        [64, 0],
    ]
    k_lo_smem_layout: gl.constexpr = SharedLinearLayout(
        offset_bases=k_lo_offset_bases, block_bases=[], alignment=16
    )
    k_lo_async_layout: gl.constexpr = DistributedLinearLayout(
        reg_bases=[[0, 1], [0, 2], [0, 4], [16, 0], [32, 0], [64, 0]],
        lane_bases=[[0, 8], [1, 0], [2, 0], [4, 0], [8, 0], [0, 16]],
        warp_bases=[[0, 32], [0, 64]],
        block_bases=[],
        shape=[BLOCK_N, DH],
    )

    # Exact [N128,D64] high-K layout. Keeping D64 physical (not merely masked)
    # lets both the score and dQ high MFMAs emit half as many instructions.
    hi_async_layout: gl.constexpr = DistributedLinearLayout(
        reg_bases=[[0, 1], [0, 2], [0, 4], [8, 0], [4, 0]],
        lane_bases=[[0, 8], [0, 16], [0, 32], [16, 0], [32, 0], [64, 0]],
        warp_bases=[[1, 0], [2, 0]],
        block_bases=[],
        shape=[BLOCK_N, QK_HI],
    )
    hi_offset_bases: gl.constexpr = [
        [0, 1],
        [0, 2],
        [0, 4],
        [0, 8],
        [0, 16],
        [0, 32],
        [16, 0],
        [32, 0],
        [64, 0],
        [1, 0],
        [2, 0],
        [4, 0],
        [8, 0],
    ]
    hi_smem_layout: gl.constexpr = PaddedSharedLayout(
        interval_padding_pairs=[[512, 32]],
        offset_bases=hi_offset_bases,
        cga_layout=[],
        shape=[BLOCK_N, QK_HI],
    )
    # Q=32 is the nearest legal output-accumulation tile: gfx950's 16x16x32
    # MFMA needs a full K=32 reduction for dK/dV to carry its accumulator.
    # Q/dO are consumed both normally and transposed on every Q32 iteration.
    # Write through a coalesced 16x16-tiled alias and read through HipKittens'
    # row8/column16 XOR alias; the source permutation preserves logical values.
    q32_load_bases: gl.constexpr = [
        [0, 1],
        [0, 2],
        [0, 4],
        [0, 8],
        [0, 16],
        [1, 0],
        [2, 0],
        [4, 0],
        [8, 0],
        [0, 32],
        [0, 64],
        [16, 0],
    ]
    q32_xor_bases: gl.constexpr = [
        [0, 1],
        [0, 2],
        [0, 4],
        [0, 8],
        [0, 16],
        [1, 0],
        [2, 0],
        [4, 0],
        [8, 16],
        [0, 32],
        [0, 64],
        [16, 0],
    ]
    q32_load_smem_layout: gl.constexpr = SharedLinearLayout(
        offset_bases=q32_load_bases, block_bases=[], alignment=16
    )
    q32_xor_smem_layout: gl.constexpr = SharedLinearLayout(
        offset_bases=q32_xor_bases, block_bases=[], alignment=16
    )
    q32_async_layout: gl.constexpr = DistributedLinearLayout(
        reg_bases=[[0, 1], [0, 2], [0, 4], [16, 0]],
        lane_bases=[[0, 8], [0, 16], [1, 0], [2, 0], [4, 0], [8, 0]],
        warp_bases=[[0, 32], [0, 64]],
        block_bases=[],
        shape=[BLOCK_M, DH],
    )
    lse_smem_layout: gl.constexpr = SharedLinearLayout(
        offset_bases=[[1], [2], [4], [8], [16], [32]], block_bases=[], alignment=4
    )
    lse_async_layout: gl.constexpr = DistributedLinearLayout(
        reg_bases=[],
        lane_bases=[[1], [2], [4], [8], [16], [32]],
        # One participating wave writes two physical copies of the 32 logical
        # values. Redundant warp bits predicate the other three waves, matching
        # the established Q16 staged-statistics lowering.
        warp_bases=[[0], [0]],
        block_bases=[],
        shape=[2 * BLOCK_M],
    )
    # Stage the D64 high-Q slice beside the existing D128 image. It is consumed
    # twice per softmax tile (Q^T for scores and Q for dK), so one async copy
    # removes two repeated global loads. The low/high copies share one async
    # commit group and therefore preserve the established ping-pong waits.
    qhi_load_bases: gl.constexpr = [
        [0, 1],
        [0, 2],
        [0, 4],
        [0, 8],
        [0, 16],
        [1, 0],
        [2, 0],
        [4, 0],
        [8, 0],
        [0, 32],
        [16, 0],
    ]
    qhi_xor_bases: gl.constexpr = [
        [0, 1],
        [0, 2],
        [0, 4],
        [0, 8],
        [0, 16],
        [1, 0],
        [2, 0],
        [4, 0],
        [8, 16],
        [0, 32],
        [16, 0],
    ]
    qhi_load_smem_layout: gl.constexpr = SharedLinearLayout(
        offset_bases=qhi_load_bases, block_bases=[], alignment=16
    )
    qhi_xor_smem_layout: gl.constexpr = SharedLinearLayout(
        offset_bases=qhi_xor_bases, block_bases=[], alignment=16
    )
    qhi_async_layout: gl.constexpr = DistributedLinearLayout(
        reg_bases=[[0, 1], [0, 2], [0, 4]],
        lane_bases=[[0, 8], [0, 16], [1, 0], [2, 0], [4, 0], [8, 0]],
        warp_bases=[[0, 32], [16, 0]],
        block_bases=[],
        shape=[BLOCK_M, QK_HI],
    )
    # 16x4 dS stripes, extended from M16 to M32. The pad after
    # every 128 logical values rotates successive stripes across LDS banks.
    ds_offset_bases: gl.constexpr = [
        [0, 1],
        [0, 2],
        [1, 0],
        [2, 0],
        [4, 0],
        [8, 0],
        [0, 4],
        [0, 8],
        [0, 16],
        [16, 0],
        [32, 0],
        [64, 0],
    ]
    ds_smem_layout: gl.constexpr = PaddedSharedLayout(
        interval_padding_pairs=[[128, 16]],
        offset_bases=ds_offset_bases,
        cga_layout=[],
        shape=[BLOCK_N, BLOCK_M],
    )

    q_base = Q + off_z * stride_qz + off_h_q * stride_qh
    k_base = K + off_z * stride_kz + off_h_k * stride_kh
    v_base = V + off_z * stride_vz + off_h_k * stride_vh
    do_base = DO + off_z * stride_doz + off_h_q * stride_doh
    lse_base = LSE + off_z * stride_lz + off_h_q * stride_lh
    de_base = Delta + off_z * stride_dez + off_h_q * stride_deh
    dqacc_base = DQ_ACC + off_z * stride_az + off_h_q * stride_ah

    k_lo_smem = gl.allocate_shared_memory(K.dtype.element_ty, [BLOCK_N, DH], k_lo_smem_layout)
    k_hi_smem = gl.allocate_shared_memory(K.dtype.element_ty, [BLOCK_N, QK_HI], hi_smem_layout)
    v_lo_smem = gl.allocate_shared_memory(V.dtype.element_ty, [BLOCK_N, DH], kv_smem_layout)
    RING: gl.constexpr = 3 if ROTATE_SCORE else 2
    q_lo_load_smem = gl.allocate_shared_memory(Q.dtype.element_ty, [RING, BLOCK_M, DH], q32_load_smem_layout)
    q_lo_smem = q_lo_load_smem.reinterpret(shape=[RING, BLOCK_M, DH], layout=q32_xor_smem_layout)
    q_hi_load_smem = gl.allocate_shared_memory(
        Q.dtype.element_ty, [RING, BLOCK_M, QK_HI], qhi_load_smem_layout
    )
    q_hi_smem = q_hi_load_smem.reinterpret(shape=[RING, BLOCK_M, QK_HI], layout=qhi_xor_smem_layout)
    do_lo_load_smem = gl.allocate_shared_memory(
        DO.dtype.element_ty, [RING, BLOCK_M, DH], q32_load_smem_layout
    )
    do_lo_smem = do_lo_load_smem.reinterpret(shape=[RING, BLOCK_M, DH], layout=q32_xor_smem_layout)
    ds_smem = gl.allocate_shared_memory(Q.dtype.element_ty, [BLOCK_N, BLOCK_M], ds_smem_layout)
    if STAGE_ROW_LSE:
        lse_smem = gl.allocate_shared_memory(gl.float32, [2, 2 * BLOCK_M], lse_smem_layout)

    # Balance causal work: one CTA owns
    # a low-N tile with a long M loop and its symmetric high-N tile with a
    # short M loop.  Each pass stores its accumulators before the LDS aliases
    # are reused, so dK/dV ownership and dQ atomic semantics are unchanged.
    NUM_N_TILES: gl.constexpr = (MAX_SEQLENS_K + BLOCK_N - 1) // BLOCK_N
    TILE_PASSES: gl.constexpr = 2 if PAIR_CAUSAL else 1
    for tile_pass in range(TILE_PASSES):
        if ROTATE_SCORE:
            # The grid's linear order sends every pid_n of a (b, h) pair
            # class to the same two XCDs (4 pairs, 8 XCDs). Rotating the pair
            # index per head pair mixes long/short pair kinds on each XCD;
            # per-CTA timestamps showed a 7% CTA-duration spread before.
            pair_id = (pid_n + off_h_q // 2 + off_z) % (NUM_N_TILES // 2)
        else:
            pair_id = pid_n
        low_tile_id = pair_id
        high_tile_id = NUM_N_TILES - 1 - pair_id
        if ALTERNATE_PAIR_ORDER:
            # Neighboring heads begin opposite halves of the symmetric pair.
            # This keeps the same ownership and arithmetic while desynchronizing
            # their long/short Q phases and the resulting atomic/LDS bursts.
            reverse_pair = (off_h_q + off_z) & 1
        else:
            reverse_pair = 0
        if tile_pass == 0:
            tile_id = low_tile_id + reverse_pair * (high_tile_id - low_tile_id)
        else:
            tile_id = high_tile_id + reverse_pair * (low_tile_id - high_tile_id)
        n0 = tile_id * BLOCK_N
        dq_publish_base = dqacc_base
        # The unconditional barrier below is sufficient for aligned tiles.
        # A partial second tile first zero-fills LDS, so it needs a barrier
        # before that zero-fill can overwrite operands from the first pass.
        if tile_pass != 0 and MAX_SEQLENS_K % BLOCK_N != 0:
            gl.barrier()

        # Masked DMA does not define masked-out LDS elements. A partial N tile needs
        # explicit zeros in every K/V buffer before its masked overwrite.
        if MAX_SEQLENS_K % BLOCK_N != 0:
            if (n0 + BLOCK_N) > MAX_SEQLENS_K:
                k_lo_smem.store(gl.zeros([BLOCK_N, DH], dtype=K.dtype.element_ty, layout=k_lo_async_layout))
                k_hi_smem.store(gl.zeros([BLOCK_N, QK_HI], dtype=K.dtype.element_ty, layout=hi_async_layout))
                v_lo_smem.store(gl.zeros([BLOCK_N, DH], dtype=V.dtype.element_ty, layout=kv_async_layout))
        gl.barrier()
        issue_async_load_v(
            k_lo_smem,
            k_base,
            n0,
            stride_kn,
            stride_kk,
            MAX_SEQLENS_K,
            MAX_SEQLENS_K,
            BLOCK_N,
            DH,
            DH,
            k_lo_async_layout,
        )
        issue_async_load_v(
            k_hi_smem,
            k_base + DH * stride_kk,
            n0,
            stride_kn,
            stride_kk,
            MAX_SEQLENS_K,
            MAX_SEQLENS_K,
            BLOCK_N,
            QK_HI,
            QK_HI,
            hi_async_layout,
        )
        issue_async_load_v(
            v_lo_smem,
            v_base,
            n0,
            stride_vn,
            stride_vk,
            MAX_SEQLENS_K,
            MAX_SEQLENS_K,
            BLOCK_N,
            DH,
            DH,
            kv_async_layout,
        )
        if OVERLAP_FIRST_PROLOGUE:
            # Underfilled paired grids cannot hide two serial input
            # prologues with other CTAs. Q/dO and K/V use disjoint buffers, so
            # launch both groups before the common wait. The host enables this
            # only below the measured three-fifths-wave boundary.
            paired_full_m_blocks: gl.constexpr = MAX_SEQLENS_Q // BLOCK_M
            paired_causal_shift: gl.constexpr = MAX_SEQLENS_K - MAX_SEQLENS_Q
            paired_start_m_blk = gl.maximum((n0 - paired_causal_shift) // BLOCK_M, 0)
            paired_first_m0 = paired_start_m_blk * BLOCK_M
            if paired_start_m_blk < paired_full_m_blocks:
                _issue_d192_q32_xor_async(
                    q_lo_load_smem.index(0),
                    q_base,
                    paired_first_m0,
                    stride_qm,
                    stride_qk,
                    MAX_SEQLENS_Q,
                    BLOCK_M,
                    DH,
                    q32_async_layout,
                    False,
                )
                if STAGE_ROW_LSE:
                    _issue_d192_lse_async(
                        lse_smem.index(0),
                        lse_base,
                        paired_first_m0,
                        stride_lm,
                        MAX_SEQLENS_Q,
                        BLOCK_M,
                        lse_async_layout,
                    )
                _issue_d192_q32_xor_async(
                    q_hi_load_smem.index(0),
                    q_base + DH * stride_qk,
                    paired_first_m0,
                    stride_qm,
                    stride_qk,
                    MAX_SEQLENS_Q,
                    BLOCK_M,
                    QK_HI,
                    qhi_async_layout,
                    True,
                )
                _issue_d192_q32_xor_async(
                    do_lo_load_smem.index(0),
                    do_base,
                    paired_first_m0,
                    stride_dom,
                    stride_dok,
                    MAX_SEQLENS_Q,
                    BLOCK_M,
                    DH,
                    q32_async_layout,
                    True,
                )
        cdna4_async.wait_group(0)
        # With dK/dV accumulators in AGPR, keep the score/value K/V operands in
        # VGPR across the M loop and eliminate three repeated LDS reads per tile.
        k_lo_dot = cdna4_async.load_shared_relaxed(k_lo_smem, k_op0_nm)
        k_hi_dot = cdna4_async.load_shared_relaxed(k_hi_smem, k_op0_nm)
        v_lo_dot = cdna4_async.load_shared_relaxed(v_lo_smem, v_op0_nm)

        if ROTATE_SCORE:
            gl.static_assert(not STAGE_ROW_LSE and not DELAY_FINAL_DQ)
            gl.static_assert(MAX_SEQLENS_Q % BLOCK_M == 0)
            gl.static_assert(MAX_SEQLENS_K % BLOCK_N == 0)
            Qdt: gl.constexpr = Q.dtype.element_ty
            DOdt: gl.constexpr = DO.dtype.element_ty
            full_m_blocks: gl.constexpr = MAX_SEQLENS_Q // BLOCK_M
            dk_lo = gl.zeros([BLOCK_N, DH], dtype=gl.float32, layout=mma_nd)
            dk_hi = gl.zeros([BLOCK_N, QK_HI], dtype=gl.float32, layout=mma_nd)
            dv_lo = gl.zeros([BLOCK_N, DH], dtype=gl.float32, layout=mma_nd)
            if IS_CAUSAL:
                causal_shift: gl.constexpr = MAX_SEQLENS_K - MAX_SEQLENS_Q
                start_m_blk = gl.maximum((n0 - causal_shift) // BLOCK_M, 0)
            else:
                start_m_blk = 0
            n_steps = full_m_blocks - start_m_blk
            for pre in gl.static_range(2):
                pre_m0 = (start_m_blk + pre) * BLOCK_M
                _issue_d192_q32_xor_async(
                    q_lo_load_smem.index(pre),
                    q_base,
                    pre_m0,
                    stride_qm,
                    stride_qk,
                    MAX_SEQLENS_Q,
                    BLOCK_M,
                    DH,
                    q32_async_layout,
                    False,
                )
                _issue_d192_q32_xor_async(
                    q_hi_load_smem.index(pre),
                    q_base + DH * stride_qk,
                    pre_m0,
                    stride_qm,
                    stride_qk,
                    MAX_SEQLENS_Q,
                    BLOCK_M,
                    QK_HI,
                    qhi_async_layout,
                    True,
                )
                _issue_d192_q32_xor_async(
                    do_lo_load_smem.index(pre),
                    do_base,
                    pre_m0,
                    stride_dom,
                    stride_dok,
                    MAX_SEQLENS_Q,
                    BLOCK_M,
                    DH,
                    q32_async_layout,
                    True,
                )
            cdna4_async.wait_group(2)
            gl.barrier()
            st_c, dpt_c = _k128_rot_score_dp(
                k_lo_dot,
                k_hi_dot,
                v_lo_dot,
                q_lo_smem.index(0),
                q_hi_smem.index(0),
                do_lo_smem.index(0),
                qt_op1_nm,
                dot_op1_nm,
                mma_nm,
                BLOCK_N,
                BLOCK_M,
            )
            first_offs = start_m_blk * BLOCK_M + gl.arange(0, BLOCK_M, layout=nm_col)
            lse_c = gl.load(lse_base + first_offs * stride_lm)
            de_c = gl.load(de_base + first_offs * stride_dem)
            # The in-loop wait keeps only the 12 youngest VMEM ops (the
            # previous step's dQ atomics) in flight; start from a drained queue
            # so stage 1 is complete before the first step reads it.
            cdna4_async.wait_group(0)
            n_main = n_steps - 1
            n_tri = n_main // 3
            for tri in range(0, n_tri):
                for sub in gl.static_range(3):
                    step = tri * 3 + sub
                    u_cur = sub
                    u_nxt = (sub + 1) % 3
                    u_far = (sub + 2) % 3
                    m_blk = start_m_blk + step
                    # Stage step+1 landed; every wave left step-1 (stage far).
                    _k128_wait_vmcnt_12()
                    gl.barrier()
                    lse_c = _k128_settle(lse_c)
                    de_c = _k128_settle(de_c)
                    gl.amd.hint.sched_barrier()
                    far_m0 = (m_blk + 2) * BLOCK_M
                    _issue_d192_q32_xor_async(
                        q_lo_load_smem.index(u_far),
                        q_base,
                        far_m0,
                        stride_qm,
                        stride_qk,
                        MAX_SEQLENS_Q,
                        BLOCK_M,
                        DH,
                        q32_async_layout,
                        False,
                    )
                    _issue_d192_q32_xor_async(
                        q_hi_load_smem.index(u_far),
                        q_base + DH * stride_qk,
                        far_m0,
                        stride_qm,
                        stride_qk,
                        MAX_SEQLENS_Q,
                        BLOCK_M,
                        QK_HI,
                        qhi_async_layout,
                        True,
                    )
                    _issue_d192_q32_xor_async(
                        do_lo_load_smem.index(u_far),
                        do_base,
                        far_m0,
                        stride_dom,
                        stride_dok,
                        MAX_SEQLENS_Q,
                        BLOCK_M,
                        DH,
                        q32_async_layout,
                        True,
                    )
                    gl.amd.hint.sched_barrier()
                    dk_lo, dk_hi, dv_lo, st_c, dpt_c, lse_c, de_c = _dkdv_fused_wide_iter_rot(
                        m_blk,
                        n0,
                        qk_scale,
                        lse_base,
                        de_base,
                        dq_publish_base,
                        stride_lm,
                        stride_dem,
                        stride_am,
                        stride_ak,
                        k_lo_smem,
                        k_hi_smem,
                        k_lo_dot,
                        k_hi_dot,
                        v_lo_dot,
                        q_lo_smem.index(u_cur),
                        q_hi_smem.index(u_cur),
                        do_lo_smem.index(u_cur),
                        q_lo_smem.index(u_nxt),
                        q_hi_smem.index(u_nxt),
                        do_lo_smem.index(u_nxt),
                        ds_smem,
                        st_c,
                        dpt_c,
                        lse_c,
                        de_c,
                        dk_lo,
                        dk_hi,
                        dv_lo,
                        qt_op1_nm,
                        dot_op1_nm,
                        pt_op0_nd,
                        do_op1_nd,
                        dst_op0_nd,
                        q_op1_nd,
                        dq16_ds_op0_md,
                        dq16_k_op1_md,
                        dq16_mma_md,
                        dq16_m,
                        dq16_d,
                        mma_nm,
                        nm_row,
                        nm_col,
                        SM_SCALE,
                        DH,
                        MAX_SEQLENS_Q,
                        MAX_SEQLENS_K,
                        IS_CAUSAL,
                        BLOCK_M,
                        BLOCK_N,
                        Qdt,
                        DOdt,
                        True,
                        K128_ACC_CLASS,
                    )
            for step in range(n_tri * 3, n_main):
                cur = step % 3
                nxt = (step + 1) % 3
                far = (step + 2) % 3
                m_blk = start_m_blk + step
                # Stage step+1 landed; every wave left step-1 (stage far).
                _k128_wait_vmcnt_12()
                gl.barrier()
                lse_c = _k128_settle(lse_c)
                de_c = _k128_settle(de_c)
                gl.amd.hint.sched_barrier()
                far_m0 = (m_blk + 2) * BLOCK_M
                _issue_d192_q32_xor_async(
                    q_lo_load_smem.index(far),
                    q_base,
                    far_m0,
                    stride_qm,
                    stride_qk,
                    MAX_SEQLENS_Q,
                    BLOCK_M,
                    DH,
                    q32_async_layout,
                    False,
                )
                _issue_d192_q32_xor_async(
                    q_hi_load_smem.index(far),
                    q_base + DH * stride_qk,
                    far_m0,
                    stride_qm,
                    stride_qk,
                    MAX_SEQLENS_Q,
                    BLOCK_M,
                    QK_HI,
                    qhi_async_layout,
                    True,
                )
                _issue_d192_q32_xor_async(
                    do_lo_load_smem.index(far),
                    do_base,
                    far_m0,
                    stride_dom,
                    stride_dok,
                    MAX_SEQLENS_Q,
                    BLOCK_M,
                    DH,
                    q32_async_layout,
                    True,
                )
                gl.amd.hint.sched_barrier()
                dk_lo, dk_hi, dv_lo, st_c, dpt_c, lse_c, de_c = _dkdv_fused_wide_iter_rot(
                    m_blk,
                    n0,
                    qk_scale,
                    lse_base,
                    de_base,
                    dq_publish_base,
                    stride_lm,
                    stride_dem,
                    stride_am,
                    stride_ak,
                    k_lo_smem,
                    k_hi_smem,
                    k_lo_dot,
                    k_hi_dot,
                    v_lo_dot,
                    q_lo_smem.index(cur),
                    q_hi_smem.index(cur),
                    do_lo_smem.index(cur),
                    q_lo_smem.index(nxt),
                    q_hi_smem.index(nxt),
                    do_lo_smem.index(nxt),
                    ds_smem,
                    st_c,
                    dpt_c,
                    lse_c,
                    de_c,
                    dk_lo,
                    dk_hi,
                    dv_lo,
                    qt_op1_nm,
                    dot_op1_nm,
                    pt_op0_nd,
                    do_op1_nd,
                    dst_op0_nd,
                    q_op1_nd,
                    dq16_ds_op0_md,
                    dq16_k_op1_md,
                    dq16_mma_md,
                    dq16_m,
                    dq16_d,
                    mma_nm,
                    nm_row,
                    nm_col,
                    SM_SCALE,
                    DH,
                    MAX_SEQLENS_Q,
                    MAX_SEQLENS_K,
                    IS_CAUSAL,
                    BLOCK_M,
                    BLOCK_N,
                    Qdt,
                    DOdt,
                    True,
                    K128_ACC_CLASS,
                )
            last = (n_steps - 1) % 3
            dk_lo, dk_hi, dv_lo, st_c, dpt_c, lse_c, de_c = _dkdv_fused_wide_iter_rot(
                full_m_blocks - 1,
                n0,
                qk_scale,
                lse_base,
                de_base,
                dq_publish_base,
                stride_lm,
                stride_dem,
                stride_am,
                stride_ak,
                k_lo_smem,
                k_hi_smem,
                k_lo_dot,
                k_hi_dot,
                v_lo_dot,
                q_lo_smem.index(last),
                q_hi_smem.index(last),
                do_lo_smem.index(last),
                q_lo_smem.index(last),
                q_hi_smem.index(last),
                do_lo_smem.index(last),
                ds_smem,
                st_c,
                dpt_c,
                lse_c,
                de_c,
                dk_lo,
                dk_hi,
                dv_lo,
                qt_op1_nm,
                dot_op1_nm,
                pt_op0_nd,
                do_op1_nd,
                dst_op0_nd,
                q_op1_nd,
                dq16_ds_op0_md,
                dq16_k_op1_md,
                dq16_mma_md,
                dq16_m,
                dq16_d,
                mma_nm,
                nm_row,
                nm_col,
                SM_SCALE,
                DH,
                MAX_SEQLENS_Q,
                MAX_SEQLENS_K,
                IS_CAUSAL,
                BLOCK_M,
                BLOCK_N,
                Qdt,
                DOdt,
                False,
                K128_ACC_CLASS,
            )
            cdna4_async.wait_group(0)
            gl.barrier()
        else:
            dk_lo = gl.zeros([BLOCK_N, DH], dtype=gl.float32, layout=mma_nd)
            dk_hi = gl.zeros([BLOCK_N, QK_HI], dtype=gl.float32, layout=mma_nd)
            dv_lo = gl.zeros([BLOCK_N, DH], dtype=gl.float32, layout=mma_nd)
            dq_pending = gl.zeros([16, 64], dtype=gl.float32, layout=dq16_mma_md)
            dq_pending_off = gl.zeros([16, 64], dtype=gl.int32, layout=dq16_mma_md)
            full_m_blocks: gl.constexpr = MAX_SEQLENS_Q // BLOCK_M
            HAS_TAIL: gl.constexpr = MAX_SEQLENS_Q % BLOCK_M != 0
            Qdt: gl.constexpr = Q.dtype.element_ty
            DOdt: gl.constexpr = DO.dtype.element_ty
            if IS_CAUSAL:
                causal_shift: gl.constexpr = MAX_SEQLENS_K - MAX_SEQLENS_Q
                start_m_blk = gl.maximum((n0 - causal_shift) // BLOCK_M, 0)
            else:
                start_m_blk = 0

            # Two-stage Q/dO ping-pong. The hot loop issues Q(next), waits until the
            # current Q/dO pair is ready, then the helper issues dO(next) after the
            # first score MFMA. Both transfers overlap the rest of the current tile.
            first_m0 = start_m_blk * BLOCK_M
            if not OVERLAP_FIRST_PROLOGUE:
                if start_m_blk < full_m_blocks:
                    _issue_d192_q32_xor_async(
                        q_lo_load_smem.index(0),
                        q_base,
                        first_m0,
                        stride_qm,
                        stride_qk,
                        MAX_SEQLENS_Q,
                        BLOCK_M,
                        DH,
                        q32_async_layout,
                        False,
                    )
                    if STAGE_ROW_LSE:
                        _issue_d192_lse_async(
                            lse_smem.index(0),
                            lse_base,
                            first_m0,
                            stride_lm,
                            MAX_SEQLENS_Q,
                            BLOCK_M,
                            lse_async_layout,
                        )
                    _issue_d192_q32_xor_async(
                        q_hi_load_smem.index(0),
                        q_base + DH * stride_qk,
                        first_m0,
                        stride_qm,
                        stride_qk,
                        MAX_SEQLENS_Q,
                        BLOCK_M,
                        QK_HI,
                        qhi_async_layout,
                        True,
                    )
                    _issue_d192_q32_xor_async(
                        do_lo_load_smem.index(0),
                        do_base,
                        first_m0,
                        stride_dom,
                        stride_dok,
                        MAX_SEQLENS_Q,
                        BLOCK_M,
                        DH,
                        q32_async_layout,
                        True,
                    )

            hot_end: gl.constexpr = full_m_blocks if HAS_TAIL else full_m_blocks - 1
            for m_blk in range(start_m_blk, hot_end):
                l_idx = (m_blk - start_m_blk) % 2
                g_idx = 1 - l_idx
                next_m0 = (m_blk + 1) * BLOCK_M
                if HAS_TAIL:
                    if m_blk == full_m_blocks - 1:
                        q_lo_load_smem.index(g_idx).store(
                            gl.zeros([BLOCK_M, DH], dtype=Qdt, layout=q32_async_layout)
                        )
                        q_hi_load_smem.index(g_idx).store(
                            gl.zeros([BLOCK_M, QK_HI], dtype=Qdt, layout=qhi_async_layout)
                        )
                        do_lo_load_smem.index(g_idx).store(
                            gl.zeros([BLOCK_M, DH], dtype=DOdt, layout=q32_async_layout)
                        )
                        gl.barrier()
                _issue_d192_q32_xor_async(
                    q_lo_load_smem.index(g_idx),
                    q_base,
                    next_m0,
                    stride_qm,
                    stride_qk,
                    MAX_SEQLENS_Q,
                    BLOCK_M,
                    DH,
                    q32_async_layout,
                    False,
                )
                if STAGE_ROW_LSE:
                    _issue_d192_lse_async(
                        lse_smem.index(g_idx),
                        lse_base,
                        next_m0,
                        stride_lm,
                        MAX_SEQLENS_Q,
                        BLOCK_M,
                        lse_async_layout,
                    )
                _issue_d192_q32_xor_async(
                    q_hi_load_smem.index(g_idx),
                    q_base + DH * stride_qk,
                    next_m0,
                    stride_qm,
                    stride_qk,
                    MAX_SEQLENS_Q,
                    BLOCK_M,
                    QK_HI,
                    qhi_async_layout,
                    True,
                )
                cdna4_async.wait_group(1)
                if STAGE_ROW_LSE:
                    prefetched_lse = lse_smem.index(l_idx)
                else:
                    prefetched_lse = ds_smem
                (dk_lo, dk_hi, dv_lo, dq_pending, dq_pending_off) = _dkdv_fused_wide_iter(
                    m_blk,
                    n0,
                    qk_scale,
                    q_base,
                    do_base,
                    lse_base,
                    de_base,
                    dq_publish_base,
                    stride_qm,
                    stride_qk,
                    stride_dom,
                    stride_dok,
                    stride_lm,
                    stride_dem,
                    stride_am,
                    stride_ak,
                    k_lo_smem,
                    k_hi_smem,
                    v_lo_smem,
                    k_lo_dot,
                    k_hi_dot,
                    v_lo_dot,
                    q_lo_smem.index(l_idx),
                    q_hi_smem.index(l_idx),
                    do_lo_smem.index(l_idx),
                    ds_smem,
                    do_lo_load_smem.index(g_idx),
                    next_m0,
                    prefetched_lse,
                    dk_lo,
                    dk_hi,
                    dv_lo,
                    dq_pending,
                    dq_pending_off,
                    m_blk != start_m_blk,
                    k_op0_nm,
                    qt_op1_nm,
                    v_op0_nm,
                    dot_op1_nm,
                    pt_op0_nd,
                    do_op1_nd,
                    dst_op0_nd,
                    q_op1_nd,
                    kt_op0_dm,
                    dst_op1_dm,
                    dq16_ds_op0_md,
                    dq16_k_op1_md,
                    dq16_mma_md,
                    dq16_m,
                    dq16_d,
                    mma_nm,
                    mma_nd,
                    mma_dm,
                    nm_row,
                    nm_col,
                    dm_row,
                    dm_col,
                    q32_async_layout,
                    SM_SCALE,
                    DH,
                    ACTUAL_BLOCK_DMODEL,
                    MAX_SEQLENS_Q,
                    MAX_SEQLENS_K,
                    IS_CAUSAL,
                    BLOCK_M,
                    BLOCK_N,
                    Qdt,
                    DOdt,
                    True,
                    False,
                    STAGE_ROW_LSE,
                    DELAY_FINAL_DQ,
                    K128_ACC_CLASS=K128_ACC_CLASS,
                )

            if not HAS_TAIL:
                if start_m_blk < full_m_blocks:
                    last_m_blk: gl.constexpr = full_m_blocks - 1
                    l_idx = (last_m_blk - start_m_blk) % 2
                    cdna4_async.wait_group(0)
                    if STAGE_ROW_LSE:
                        prefetched_lse = lse_smem.index(l_idx)
                    else:
                        prefetched_lse = ds_smem
                    (dk_lo, dk_hi, dv_lo, dq_pending, dq_pending_off) = _dkdv_fused_wide_iter(
                        last_m_blk,
                        n0,
                        qk_scale,
                        q_base,
                        do_base,
                        lse_base,
                        de_base,
                        dq_publish_base,
                        stride_qm,
                        stride_qk,
                        stride_dom,
                        stride_dok,
                        stride_lm,
                        stride_dem,
                        stride_am,
                        stride_ak,
                        k_lo_smem,
                        k_hi_smem,
                        v_lo_smem,
                        k_lo_dot,
                        k_hi_dot,
                        v_lo_dot,
                        q_lo_smem.index(l_idx),
                        q_hi_smem.index(l_idx),
                        do_lo_smem.index(l_idx),
                        ds_smem,
                        do_lo_smem.index(l_idx),
                        last_m_blk * BLOCK_M,
                        prefetched_lse,
                        dk_lo,
                        dk_hi,
                        dv_lo,
                        dq_pending,
                        dq_pending_off,
                        last_m_blk != start_m_blk,
                        k_op0_nm,
                        qt_op1_nm,
                        v_op0_nm,
                        dot_op1_nm,
                        pt_op0_nd,
                        do_op1_nd,
                        dst_op0_nd,
                        q_op1_nd,
                        kt_op0_dm,
                        dst_op1_dm,
                        dq16_ds_op0_md,
                        dq16_k_op1_md,
                        dq16_mma_md,
                        dq16_m,
                        dq16_d,
                        mma_nm,
                        mma_nd,
                        mma_dm,
                        nm_row,
                        nm_col,
                        dm_row,
                        dm_col,
                        q32_async_layout,
                        SM_SCALE,
                        DH,
                        ACTUAL_BLOCK_DMODEL,
                        MAX_SEQLENS_Q,
                        MAX_SEQLENS_K,
                        IS_CAUSAL,
                        BLOCK_M,
                        BLOCK_N,
                        Qdt,
                        DOdt,
                        False,
                        False,
                        STAGE_ROW_LSE,
                        DELAY_FINAL_DQ,
                        K128_ACC_CLASS=K128_ACC_CLASS,
                    )
            else:
                tail_m0: gl.constexpr = full_m_blocks * BLOCK_M
                t_idx = (full_m_blocks - start_m_blk) % 2
                if full_m_blocks == start_m_blk:
                    q_lo_load_smem.index(0).store(gl.zeros([BLOCK_M, DH], dtype=Qdt, layout=q32_async_layout))
                    q_hi_load_smem.index(0).store(
                        gl.zeros([BLOCK_M, QK_HI], dtype=Qdt, layout=qhi_async_layout)
                    )
                    do_lo_load_smem.index(0).store(
                        gl.zeros([BLOCK_M, DH], dtype=DOdt, layout=q32_async_layout)
                    )
                    gl.barrier()
                    _issue_d192_q32_xor_async(
                        q_lo_load_smem.index(0),
                        q_base,
                        tail_m0,
                        stride_qm,
                        stride_qk,
                        MAX_SEQLENS_Q,
                        BLOCK_M,
                        DH,
                        q32_async_layout,
                        False,
                    )
                    if STAGE_ROW_LSE:
                        _issue_d192_lse_async(
                            lse_smem.index(0),
                            lse_base,
                            tail_m0,
                            stride_lm,
                            MAX_SEQLENS_Q,
                            BLOCK_M,
                            lse_async_layout,
                        )
                    _issue_d192_q32_xor_async(
                        q_hi_load_smem.index(0),
                        q_base + DH * stride_qk,
                        tail_m0,
                        stride_qm,
                        stride_qk,
                        MAX_SEQLENS_Q,
                        BLOCK_M,
                        QK_HI,
                        qhi_async_layout,
                        True,
                    )
                    _issue_d192_q32_xor_async(
                        do_lo_load_smem.index(0),
                        do_base,
                        tail_m0,
                        stride_dom,
                        stride_dok,
                        MAX_SEQLENS_Q,
                        BLOCK_M,
                        DH,
                        q32_async_layout,
                        True,
                    )
                cdna4_async.wait_group(0)
                if STAGE_ROW_LSE:
                    prefetched_lse = lse_smem.index(t_idx)
                else:
                    prefetched_lse = ds_smem
                (dk_lo, dk_hi, dv_lo, dq_pending, dq_pending_off) = _dkdv_fused_wide_iter(
                    full_m_blocks,
                    n0,
                    qk_scale,
                    q_base,
                    do_base,
                    lse_base,
                    de_base,
                    dq_publish_base,
                    stride_qm,
                    stride_qk,
                    stride_dom,
                    stride_dok,
                    stride_lm,
                    stride_dem,
                    stride_am,
                    stride_ak,
                    k_lo_smem,
                    k_hi_smem,
                    v_lo_smem,
                    k_lo_dot,
                    k_hi_dot,
                    v_lo_dot,
                    q_lo_smem.index(t_idx),
                    q_hi_smem.index(t_idx),
                    do_lo_smem.index(t_idx),
                    ds_smem,
                    do_lo_smem.index(t_idx),
                    tail_m0,
                    prefetched_lse,
                    dk_lo,
                    dk_hi,
                    dv_lo,
                    dq_pending,
                    dq_pending_off,
                    full_m_blocks != start_m_blk,
                    k_op0_nm,
                    qt_op1_nm,
                    v_op0_nm,
                    dot_op1_nm,
                    pt_op0_nd,
                    do_op1_nd,
                    dst_op0_nd,
                    q_op1_nd,
                    kt_op0_dm,
                    dst_op1_dm,
                    dq16_ds_op0_md,
                    dq16_k_op1_md,
                    dq16_mma_md,
                    dq16_m,
                    dq16_d,
                    mma_nm,
                    mma_nd,
                    mma_dm,
                    nm_row,
                    nm_col,
                    dm_row,
                    dm_col,
                    q32_async_layout,
                    SM_SCALE,
                    DH,
                    ACTUAL_BLOCK_DMODEL,
                    MAX_SEQLENS_Q,
                    MAX_SEQLENS_K,
                    IS_CAUSAL,
                    BLOCK_M,
                    BLOCK_N,
                    Qdt,
                    DOdt,
                    False,
                    True,
                    STAGE_ROW_LSE,
                    DELAY_FINAL_DQ,
                    K128_ACC_CLASS=K128_ACC_CLASS,
                )

        dk_lo *= SM_SCALE
        dk_hi *= SM_SCALE
        dk_base = DK + off_z * stride_dkz + off_h_q * stride_dkh
        dv_base = DV + off_z * stride_dvz + off_h_q * stride_dvh
        # The K128 owner has enough LDS headroom for the general conversion,
        # unlike the exact-capacity K192 kernel.
        if (not IS_CAUSAL) or (not PAIR_CAUSAL):
            out_layout: gl.constexpr = gl.BlockedLayout([1, 8], [16, 4], [num_warps, 1], [1, 0])
            out_r: gl.constexpr = gl.SliceLayout(dim=1, parent=out_layout)
            out_c: gl.constexpr = gl.SliceLayout(dim=0, parent=out_layout)
            o_n = n0 + gl.arange(0, BLOCK_N, layout=out_r)
            o_dlo = gl.arange(0, DH, layout=out_c)
            o_dhi = DH + gl.arange(0, QK_HI, layout=out_c)
            n_ok = o_n[:, None] < MAX_SEQLENS_K
            dk_lo_offsets = (o_n[:, None] * stride_dkn + o_dlo[None, :] * stride_dkk).to(gl.int32)
            dk_hi_offsets = (o_n[:, None] * stride_dkn + o_dhi[None, :] * stride_dkk).to(gl.int32)
            dv_offsets = (o_n[:, None] * stride_dvn + o_dlo[None, :] * stride_dvk).to(gl.int32)
            buffer_store(
                gl.convert_layout(dk_lo.to(DK.dtype.element_ty), out_layout),
                dk_base,
                dk_lo_offsets,
                mask=n_ok,
            )
            buffer_store(
                gl.convert_layout(dk_hi.to(DK.dtype.element_ty), out_layout),
                dk_base,
                dk_hi_offsets,
                mask=n_ok,
            )
            buffer_store(
                gl.convert_layout(dv_lo.to(DV.dtype.element_ty), out_layout), dv_base, dv_offsets, mask=n_ok
            )
        else:
            # Preserve each wave's native MFMA rows and exchange only the D4
            # lane bit with the D16 register bit.  The conversion is wave-local
            # and gives every lane eight contiguous output elements without an
            # LDS handoff.
            vec_layout: gl.constexpr = DistributedLinearLayout(
                reg_bases=[[0, 1], [0, 2], [0, 4], [0, 32], [64, 0]],
                lane_bases=[[1, 0], [2, 0], [4, 0], [8, 0], [0, 16], [0, 8]],
                warp_bases=[[16, 0], [32, 0]],
                block_bases=[],
                shape=[BLOCK_N, DH // 2],
            )
            vec_r: gl.constexpr = gl.SliceLayout(dim=1, parent=vec_layout)
            vec_c: gl.constexpr = gl.SliceLayout(dim=0, parent=vec_layout)
            vec_n = n0 + gl.arange(0, BLOCK_N, layout=vec_r)
            vec_d = gl.arange(0, DH // 2, layout=vec_c)
            vec_n_ok = vec_n[:, None] < MAX_SEQLENS_K

            dk_pair = dk_lo.reshape([BLOCK_N, 2, DH // 2]).permute([0, 2, 1])
            dk_low64, dk_high64 = gl.split(dk_pair)
            dk_offsets = (vec_n[:, None] * stride_dkn + vec_d[None, :] * stride_dkk).to(gl.int32)
            if STREAM_PAIRED_OUTPUT:
                buffer_store(
                    gl.convert_layout(dk_low64.to(DK.dtype.element_ty), vec_layout),
                    dk_base,
                    dk_offsets,
                    mask=vec_n_ok,
                    cache=".cs",
                )
                buffer_store(
                    gl.convert_layout(dk_high64.to(DK.dtype.element_ty), vec_layout),
                    dk_base,
                    dk_offsets + (DH // 2) * stride_dkk,
                    mask=vec_n_ok,
                    cache=".cs",
                )
                buffer_store(
                    gl.convert_layout(dk_hi.to(DK.dtype.element_ty), vec_layout),
                    dk_base,
                    dk_offsets + DH * stride_dkk,
                    mask=vec_n_ok,
                    cache=".cs",
                )
            else:
                buffer_store(
                    gl.convert_layout(dk_low64.to(DK.dtype.element_ty), vec_layout),
                    dk_base,
                    dk_offsets,
                    mask=vec_n_ok,
                )
                buffer_store(
                    gl.convert_layout(dk_high64.to(DK.dtype.element_ty), vec_layout),
                    dk_base,
                    dk_offsets + (DH // 2) * stride_dkk,
                    mask=vec_n_ok,
                )
                buffer_store(
                    gl.convert_layout(dk_hi.to(DK.dtype.element_ty), vec_layout),
                    dk_base,
                    dk_offsets + DH * stride_dkk,
                    mask=vec_n_ok,
                )

            dv_pair = dv_lo.reshape([BLOCK_N, 2, DH // 2]).permute([0, 2, 1])
            dv_low64, dv_high64 = gl.split(dv_pair)
            dv_offsets = (vec_n[:, None] * stride_dvn + vec_d[None, :] * stride_dvk).to(gl.int32)
            if STREAM_PAIRED_OUTPUT:
                buffer_store(
                    gl.convert_layout(dv_low64.to(DV.dtype.element_ty), vec_layout),
                    dv_base,
                    dv_offsets,
                    mask=vec_n_ok,
                    cache=".cs",
                )
                buffer_store(
                    gl.convert_layout(dv_high64.to(DV.dtype.element_ty), vec_layout),
                    dv_base,
                    dv_offsets + (DH // 2) * stride_dvk,
                    mask=vec_n_ok,
                    cache=".cs",
                )
            else:
                buffer_store(
                    gl.convert_layout(dv_low64.to(DV.dtype.element_ty), vec_layout),
                    dv_base,
                    dv_offsets,
                    mask=vec_n_ok,
                )
                buffer_store(
                    gl.convert_layout(dv_high64.to(DV.dtype.element_ty), vec_layout),
                    dv_base,
                    dv_offsets + (DH // 2) * stride_dvk,
                    mask=vec_n_ok,
                )


@gluon.jit
def _k192_opaque_i32(x):
    """Identity the compiler cannot hoist, so per-pass index math is
    recomputed at its use instead of living (and spilling) across passes."""
    return gl.inline_asm_elementwise("", "=v,0", [x], dtype=gl.int32, is_pure=False, pack=1)


@gluon.jit
def _k192_issue_d192_q32_xor_async(
    dst,
    base,
    start_m,
    stride_m,
    stride_d,
    MAX_SEQLENS_Q: gl.constexpr,
    BLOCK_M: gl.constexpr,
    DH: gl.constexpr,
    async_layout: gl.constexpr,
    COMMIT: gl.constexpr = True,
):
    """Load Q/dO pre-permuted for a row8/column16 XOR LDS view."""
    row_layout: gl.constexpr = gl.SliceLayout(dim=1, parent=async_layout)
    col_layout: gl.constexpr = gl.SliceLayout(dim=0, parent=async_layout)
    offs_m = gl.arange(0, BLOCK_M, layout=row_layout)
    offs_d = gl.arange(0, DH, layout=col_layout)
    source_d = offs_d[None, :] ^ ((offs_m[:, None] & 8) << 1)
    offsets = (start_m + offs_m[:, None]) * stride_m + source_d * stride_d
    offsets = gl.max_contiguous(offsets, [1, 8])
    offsets = gl.multiple_of(offsets, [1, 8])
    row_mask = (start_m + offs_m[:, None]) < MAX_SEQLENS_Q
    cdna4_async.buffer_load_to_shared(dst, base, offsets, mask=row_mask, other=0.0)
    if COMMIT:
        cdna4_async.commit_group()


@gluon.jit
def _k192_causal_pass_issue(
    n0,
    k_base,
    v_base,
    q_base,
    do_base,
    k_row,
    k_col,
    v_row,
    v_col,
    stride_qm,
    stride_dom,
    k_lo_raw_smem,
    k_hi_raw_smem,
    v_lo_raw_smem,
    q_lo_load_smem,
    q_hi_load_smem,
    do_lo_load_smem,
    k_lo_raw_async_layout: gl.constexpr,
    k_hi_raw_async_layout: gl.constexpr,
    k1_lo_raw_layout: gl.constexpr,
    k1_hi_raw_layout: gl.constexpr,
    q_async_layout: gl.constexpr,
    qhi_async_layout: gl.constexpr,
    BLOCK_N: gl.constexpr,
    TAIL_N: gl.constexpr,
    DH: gl.constexpr,
    QK_HI: gl.constexpr,
    BLOCK_M: gl.constexpr,
    MAX_SEQLENS_Q: gl.constexpr,
    MAX_SEQLENS_K: gl.constexpr,
    EARLY_Q_STAGE: gl.constexpr,
):
    """Issue one paired causal pass's K/V fill and first Q/dO stage.

    The primary K/V fragments and Q/dO go direct to LDS; the N64 fragment
    returns in registers so the caller can store it after unrelated work.
    """
    K_DT: gl.constexpr = k_lo_raw_smem.dtype
    V_DT: gl.constexpr = v_lo_raw_smem.dtype
    # Masked DMA does not define masked-out LDS elements. A partial N tile needs
    # explicit zeros in every K/V buffer before its masked overwrite.
    if (n0 + BLOCK_N) > MAX_SEQLENS_K:
        # Zero through the physical raw views used by the direct-to-LDS
        # copies. All values are identical, so this preserves the logical
        # contents while avoiding replay in the rotated dot-product views.
        k_lo_raw_smem.store(gl.zeros([BLOCK_N, DH // 8, 8], dtype=K_DT, layout=k_lo_raw_async_layout))
        k_hi_raw_smem.store(gl.zeros([BLOCK_N, QK_HI // 8, 8], dtype=K_DT, layout=k_hi_raw_async_layout))
        v_lo_raw_smem.store(gl.zeros([BLOCK_N, DH // 8, 8], dtype=V_DT, layout=k_lo_raw_async_layout))
    n1 = n0 + BLOCK_N
    gl.barrier()
    k_raw_nd_layout: gl.constexpr = gl.SliceLayout(dim=2, parent=k_lo_raw_async_layout)
    k_raw_nv_layout: gl.constexpr = gl.SliceLayout(dim=1, parent=k_lo_raw_async_layout)
    k_raw_n_layout: gl.constexpr = gl.SliceLayout(dim=1, parent=k_raw_nd_layout)
    k_raw_dg_layout: gl.constexpr = gl.SliceLayout(dim=0, parent=k_raw_nd_layout)
    k_raw_v_layout: gl.constexpr = gl.SliceLayout(dim=0, parent=k_raw_nv_layout)
    k_raw_n = _k192_opaque_i32(gl.arange(0, BLOCK_N, layout=k_raw_n_layout))
    k_raw_dg = gl.arange(0, DH // 8, layout=k_raw_dg_layout)
    k_raw_v = gl.arange(0, 8, layout=k_raw_v_layout)
    k_phys = k_raw_n[:, None, None] * DH + k_raw_dg[None, :, None] * 8
    k_d_base = (k_phys & 0x8) | (((k_phys >> 9) & 0x3) << 4) | ((((k_phys >> 4) ^ (k_phys >> 8)) & 0x1) << 6)
    k_n = ((k_phys >> 5) & 0x7) | (((k_phys >> 8) & 0x1) << 3) | (((k_phys >> 11) & 0x7) << 4)
    k_offsets_base = (n0 + k_n) * k_row + k_d_base * k_col
    k_offsets = k_offsets_base + k_raw_v[None, None, :] * k_col
    k_offsets = gl.multiple_of(k_offsets, [1, 1, 8])
    k_offsets = gl.max_contiguous(k_offsets, [1, 1, 8])
    cdna4_async.buffer_load_to_shared(
        k_lo_raw_smem, k_base, k_offsets, mask=(n0 + k_n) < MAX_SEQLENS_K, other=0.0
    )
    cdna4_async.commit_group()

    hi_raw_nd_layout: gl.constexpr = gl.SliceLayout(dim=2, parent=k_hi_raw_async_layout)
    hi_raw_nv_layout: gl.constexpr = gl.SliceLayout(dim=1, parent=k_hi_raw_async_layout)
    hi_raw_n_layout: gl.constexpr = gl.SliceLayout(dim=1, parent=hi_raw_nd_layout)
    hi_raw_dg_layout: gl.constexpr = gl.SliceLayout(dim=0, parent=hi_raw_nd_layout)
    hi_raw_v_layout: gl.constexpr = gl.SliceLayout(dim=0, parent=hi_raw_nv_layout)
    hi_raw_n = _k192_opaque_i32(gl.arange(0, BLOCK_N, layout=hi_raw_n_layout))
    hi_raw_dg = gl.arange(0, QK_HI // 8, layout=hi_raw_dg_layout)
    hi_raw_v = gl.arange(0, 8, layout=hi_raw_v_layout)
    hi_phys = hi_raw_n[:, None, None] * QK_HI + hi_raw_dg[None, :, None] * 8
    hi_d_base = (
        (hi_phys & 0x8) | (((hi_phys >> 9) & 0x1) << 4) | ((((hi_phys >> 4) ^ (hi_phys >> 8)) & 0x1) << 5)
    )
    hi_n = ((hi_phys >> 5) & 0x7) | (((hi_phys >> 8) & 0x1) << 3) | (((hi_phys >> 10) & 0x7) << 4)
    hi_offsets_base = (n0 + hi_n) * k_row + hi_d_base * k_col
    hi_offsets = hi_offsets_base + hi_raw_v[None, None, :] * k_col
    hi_offsets = gl.multiple_of(hi_offsets, [1, 1, 8])
    hi_offsets = gl.max_contiguous(hi_offsets, [1, 1, 8])
    cdna4_async.buffer_load_to_shared(
        k_hi_raw_smem, k_base + DH * k_col, hi_offsets, mask=(n0 + hi_n) < MAX_SEQLENS_K, other=0.0
    )
    cdna4_async.commit_group()
    v_offsets_base = (n0 + k_n) * v_row + k_d_base * v_col
    v_offsets = v_offsets_base + k_raw_v[None, None, :] * v_col
    v_offsets = gl.multiple_of(v_offsets, [1, 1, 8])
    v_offsets = gl.max_contiguous(v_offsets, [1, 1, 8])
    cdna4_async.buffer_load_to_shared(
        v_lo_raw_smem, v_base, v_offsets, mask=(n0 + k_n) < MAX_SEQLENS_K, other=0.0
    )
    cdna4_async.commit_group()
    if EARLY_Q_STAGE:
        early_shift: gl.constexpr = MAX_SEQLENS_K - MAX_SEQLENS_Q
        early_m_blk = gl.maximum((n0 - early_shift) // BLOCK_M, 0)
        if early_m_blk < MAX_SEQLENS_Q // BLOCK_M:
            early_m0 = early_m_blk * BLOCK_M
            _k192_issue_d192_q32_xor_async(
                q_lo_load_smem.index(0),
                q_base,
                early_m0,
                stride_qm,
                1,
                MAX_SEQLENS_Q,
                BLOCK_M,
                DH,
                q_async_layout,
                False,
            )
            _k192_issue_d192_q32_xor_async(
                q_hi_load_smem.index(0),
                q_base + DH,
                early_m0,
                stride_qm,
                1,
                MAX_SEQLENS_Q,
                BLOCK_M,
                QK_HI,
                qhi_async_layout,
                True,
            )
            _k192_issue_d192_q32_xor_async(
                do_lo_load_smem.index(0),
                do_base,
                early_m0,
                stride_dom,
                1,
                MAX_SEQLENS_Q,
                BLOCK_M,
                DH,
                q_async_layout,
            )
    # The CDNA4 direct-to-LDS lowering currently only accepts the primary N128
    # ownership.  This secondary fragment is loaded once per CTA, so a regular
    # masked vector load/store is both legal for the N64 layout and off the hot
    # M loop.
    k1_raw_nd_layout: gl.constexpr = gl.SliceLayout(dim=2, parent=k1_lo_raw_layout)
    k1_raw_nv_layout: gl.constexpr = gl.SliceLayout(dim=1, parent=k1_lo_raw_layout)
    k1_raw_n_layout: gl.constexpr = gl.SliceLayout(dim=1, parent=k1_raw_nd_layout)
    k1_raw_dg_layout: gl.constexpr = gl.SliceLayout(dim=0, parent=k1_raw_nd_layout)
    k1_raw_v_layout: gl.constexpr = gl.SliceLayout(dim=0, parent=k1_raw_nv_layout)
    k1_raw_n = _k192_opaque_i32(gl.arange(0, TAIL_N, layout=k1_raw_n_layout))
    k1_raw_dg = gl.arange(0, DH // 8, layout=k1_raw_dg_layout)
    k1_raw_v = gl.arange(0, 8, layout=k1_raw_v_layout)
    k1_phys = k1_raw_n[:, None, None] * DH + k1_raw_dg[None, :, None] * 8
    k1_d_base = (
        (k1_phys & 0x8) | (((k1_phys >> 9) & 0x3) << 4) | ((((k1_phys >> 4) ^ (k1_phys >> 8)) & 0x1) << 6)
    )
    k1_n = ((k1_phys >> 5) & 0x7) | (((k1_phys >> 8) & 0x1) << 3) | (((k1_phys >> 11) & 0x3) << 4)
    k1_offsets = (n1 + k1_n) * k_row + (k1_d_base + k1_raw_v[None, None, :]) * k_col
    k1_offsets = gl.multiple_of(k1_offsets, [1, 1, 8])
    k1_offsets = gl.max_contiguous(k1_offsets, [1, 1, 8])
    k1_lo_vals = gl.load(k_base + k1_offsets, mask=(n1 + k1_n) < MAX_SEQLENS_K, other=0.0)
    v1_offsets = (n1 + k1_n) * v_row + (k1_d_base + k1_raw_v[None, None, :]) * v_col
    v1_offsets = gl.multiple_of(v1_offsets, [1, 1, 8])
    v1_offsets = gl.max_contiguous(v1_offsets, [1, 1, 8])
    v1_lo_vals = gl.load(v_base + v1_offsets, mask=(n1 + k1_n) < MAX_SEQLENS_K, other=0.0)
    k1h_raw_nd_layout: gl.constexpr = gl.SliceLayout(dim=2, parent=k1_hi_raw_layout)
    k1h_raw_nv_layout: gl.constexpr = gl.SliceLayout(dim=1, parent=k1_hi_raw_layout)
    k1h_raw_n_layout: gl.constexpr = gl.SliceLayout(dim=1, parent=k1h_raw_nd_layout)
    k1h_raw_dg_layout: gl.constexpr = gl.SliceLayout(dim=0, parent=k1h_raw_nd_layout)
    k1h_raw_v_layout: gl.constexpr = gl.SliceLayout(dim=0, parent=k1h_raw_nv_layout)
    k1h_raw_n = _k192_opaque_i32(gl.arange(0, TAIL_N, layout=k1h_raw_n_layout))
    k1h_raw_dg = gl.arange(0, QK_HI // 8, layout=k1h_raw_dg_layout)
    k1h_raw_v = gl.arange(0, 8, layout=k1h_raw_v_layout)
    k1h_phys = k1h_raw_n[:, None, None] * QK_HI + k1h_raw_dg[None, :, None] * 8
    k1h_d_base = (
        (k1h_phys & 0x8) | (((k1h_phys >> 9) & 0x1) << 4) | ((((k1h_phys >> 4) ^ (k1h_phys >> 8)) & 0x1) << 5)
    )
    k1h_n = ((k1h_phys >> 5) & 0x7) | (((k1h_phys >> 8) & 0x1) << 3) | (((k1h_phys >> 10) & 0x3) << 4)
    k1h_offsets = (n1 + k1h_n) * k_row + (k1h_d_base + k1h_raw_v[None, None, :]) * k_col
    k1h_offsets = gl.multiple_of(k1h_offsets, [1, 1, 8])
    k1h_offsets = gl.max_contiguous(k1h_offsets, [1, 1, 8])
    k1h_vals = gl.load(k_base + DH * k_col + k1h_offsets, mask=(n1 + k1h_n) < MAX_SEQLENS_K, other=0.0)
    return k1_lo_vals, v1_lo_vals, k1h_vals


@gluon.jit
def _k192_tied_vgpr(x):
    """Constrain an SSA value to ordinary VGPRs without emitting a move."""
    return gl.inline_asm_elementwise("", "=v,0", [x], dtype=x.dtype, is_pure=True, pack=1)


@gluon.jit
def _k192_mfma_acc_bank(a, b, acc, ACC_BANK: gl.constexpr):
    result = mfma_cdna4(a, b, acc)
    if ACC_BANK == "vgpr" or ACC_BANK == "legacy_vgpr":
        result = _k192_tied_vgpr(result)
    return result


@gluon.jit
def _dkdv_fused_192_finish(
    pt,
    dst_c,
    do_lo_smem,
    q_lo_r,
    q_hi_r,
    dk_lo,
    dk_hi,
    dv_lo,
    pt_op0_nd,
    do_op1_nd,
    dst_op0_nd,
    DOdt: gl.constexpr,
):
    """Update dK/dV while dS is still held in its register layout."""
    pt_d = gl.convert_layout(pt.to(DOdt), pt_op0_nd)
    dst_d = gl.convert_layout(dst_c, dst_op0_nd)
    do_lo_r = cdna4_async.load_shared_relaxed(do_lo_smem, do_op1_nd)
    dv_lo = do_mma("mfma_cdna4", pt_d, do_lo_r, dv_lo)
    dk_lo = do_mma("mfma_cdna4", dst_d, q_lo_r, dk_lo)
    dk_hi = do_mma("mfma_cdna4", dst_d, q_hi_r, dk_hi)
    return dk_lo, dk_hi, dv_lo


@gluon.jit
def _k192_atomic_native_dq64(
    dqacc_base, dq, m_start, PLANE: gl.constexpr, SM_SCALE: gl.constexpr, MAX_SEQLENS_Q: gl.constexpr
):
    """Publish one native MFMA D64 fragment into packed input-dtype scratch."""
    gl.static_assert(dqacc_base.dtype.element_ty == gl.bfloat16 or dqacc_base.dtype.element_ty == gl.float16)
    values = (dq * SM_SCALE).to(dqacc_base.dtype.element_ty)
    # Source axes, high to low:
    #   [m3,m2,m1,m0,d5,d4,d3,d2,d1,d0]
    # Native scratch order:
    #   [d5,d4,d1,d3,d2,m3,m2,m1,m0,d0]
    # This is a pure view of the transposed MFMA ownership.  It keeps d0 as
    # the unit-stride register bit, allowing stock axis analysis to emit
    # packed BF16/FP16 atomics without an out-of-tree contiguity argument.
    values = values.reshape([2, 2, 2, 2, 2, 2, 2, 2, 2, 2])
    values = values.permute([4, 5, 8, 6, 7, 0, 1, 2, 3, 9])
    values = values.reshape([16 * 64])
    swizzled_layout: gl.constexpr = values.type.layout
    offsets = PLANE * MAX_SEQLENS_Q * 64 + m_start * 64 + gl.arange(0, 16 * 64, layout=swizzled_layout)
    buffer_atomic_add(dqacc_base, offsets, values, sem="relaxed", scope="gpu")


@gluon.jit
def _buffer_store_streaming(v, p, o, mask=None):
    # Every buffer store in this file writes a final output (dK/dV) that the
    # backward pass does not read again.  Nontemporal stores keep them from
    # evicting O/dO in MALL: the next preprocess is bound by those reads.
    _buffer_store_default(v, p, o, mask=mask, cache=".cs")


@gluon.jit
def _two_owner_tile(pid_n, tile_pass):
    """Tile of pass `tile_pass` for the two-owner six-tile causal table."""
    tile_a = 2 - 2 * tile_pass
    tile_b = gl.where(tile_pass < 3, 5 - tile_pass, 1)
    return gl.where(pid_n == 0, tile_a, tile_b)


@gluon.jit
def _k192_execution_barrier():
    """Rendezvous all waves without adding a redundant LDS fence."""
    return gl.inline_asm_elementwise("s_barrier", "=s", [], dtype=gl.int32, is_pure=False, pack=1)


@gluon.jit
def _publish_k192_dq16(
    m0,
    dst0_smem,
    dst1_smem,
    k0_lo_smem,
    k0_hi_smem,
    k1_lo_smem,
    k1_hi_smem,
    k1_hi_dq_reg,
    q_prefetch_smem,
    dqacc_base,
    stride_am,
    stride_ak,
    ds_op0_md,
    k_op1_md,
    q_prefetch_op1_nd,
    mma_md,
    md_m,
    md_d,
    SM_SCALE: gl.constexpr,
    DH: gl.constexpr,
    MAX_SEQLENS_Q: gl.constexpr,
    M_START: gl.constexpr,
    TAIL_ACTIVE,
    TAIL_REGS: gl.constexpr,
    PREFETCH_Q_LO: gl.constexpr,
    ATOMIC_OVERLAP: gl.constexpr,
    STAGGER_SECOND_ATOMIC: gl.constexpr,
):
    """Publish one M16 dQ tile after summing the N128 and N64 fragments."""
    NATIVE_A16: gl.constexpr = (
        dqacc_base.dtype.element_ty == gl.bfloat16 or dqacc_base.dtype.element_ty == gl.float16
    )
    ds0_q = cdna4_async.load_shared_relaxed(dst0_smem.permute([1, 0]).slice(M_START, 16, dim=0), ds_op0_md)
    ds1_q = cdna4_async.load_shared_relaxed(dst1_smem.permute([1, 0]).slice(M_START, 16, dim=0), ds_op0_md)
    m_q = m0 + M_START + gl.arange(0, 16, layout=md_m)
    d64 = gl.arange(0, 64, layout=md_d)
    dq_mask = m_q[:, None] < MAX_SEQLENS_Q
    # On the aligned full N1024 owner, score/dP and dQ must use the same
    # allocator-visible handoff. Mixing native bank markers with the legacy
    # dQ handoff (or vice versa) lengthens the schedule by 6--10%; the paired
    # legacy handoff reproduces the faster stock allocation while still
    # leaving causal and all other full owners on native per-MFMA banking.
    DQ_BANK: gl.constexpr = (
        "legacy_vgpr"
        if (TAIL_REGS and MAX_SEQLENS_Q == 1024)
        else ("vgpr" if (MAX_SEQLENS_Q % 64 == 0) else "auto")
    )

    k0_q = cdna4_async.load_shared_relaxed(k0_lo_smem.slice(0, 64, dim=1), k_op1_md)
    dq0 = gl.zeros([16, 64], dtype=gl.float32, layout=mma_md)
    dq0 = _k192_mfma_acc_bank(ds0_q, k0_q, dq0, DQ_BANK)
    if TAIL_ACTIVE:
        k1_q = cdna4_async.load_shared_relaxed(k1_lo_smem.slice(0, 64, dim=1), k_op1_md)
        dq0 = _k192_mfma_acc_bank(ds1_q, k1_q, dq0, DQ_BANK)
    # Keep two independent D64 fragments in flight.  The next dQ MFMA does not
    # consume the current result, so it can cover the MFMA-to-VALU latency
    # before scaling the current fragment for its atomic publication.
    k0_q_next = cdna4_async.load_shared_relaxed(k0_lo_smem.slice(64, 64, dim=1), k_op1_md)
    dq_off = (m_q[:, None] * stride_am + d64[None, :] * stride_ak).to(gl.int32)

    dq1 = gl.zeros([16, 64], dtype=gl.float32, layout=mma_md)
    dq1 = _k192_mfma_acc_bank(ds0_q, k0_q_next, dq1, DQ_BANK)
    if TAIL_ACTIVE:
        k1_q = cdna4_async.load_shared_relaxed(k1_lo_smem.slice(64, 64, dim=1), k_op1_md)
        dq1 = _k192_mfma_acc_bank(ds1_q, k1_q, dq1, DQ_BANK)
    k0_q_next = cdna4_async.load_shared_relaxed(k0_hi_smem, k_op1_md)
    if ATOMIC_OVERLAP:
        # Start retiring the first independent dQ fragment while the final K
        # operand and MFMA are still in flight. This avoids presenting all
        # three atomics to the VMEM pipe as one terminal burst.
        if NATIVE_A16:
            _k192_atomic_native_dq64(dqacc_base, dq0, m0 + M_START, 0, SM_SCALE, MAX_SEQLENS_Q)
        else:
            buffer_atomic_add(dqacc_base, dq_off, dq0 * SM_SCALE, mask=dq_mask, sem="relaxed", scope="gpu")

    dq2 = gl.zeros([16, 64], dtype=gl.float32, layout=mma_md)
    dq2 = _k192_mfma_acc_bank(ds0_q, k0_q_next, dq2, DQ_BANK)
    if ATOMIC_OVERLAP and TAIL_REGS and STAGGER_SECOND_ATOMIC:
        # Saturated aligned grids can cover this publication with the
        # independent N64 update for dq2.  Retiring dq1 here avoids presenting
        # the last two atomics to the VMEM pipe as one terminal burst.
        if NATIVE_A16:
            _k192_atomic_native_dq64(dqacc_base, dq1, m0 + M_START, 1, SM_SCALE, MAX_SEQLENS_Q)
        else:
            buffer_atomic_add(
                dqacc_base, dq_off + 64 * stride_ak, dq1 * SM_SCALE, mask=dq_mask, sem="relaxed", scope="gpu"
            )
    if TAIL_ACTIVE:
        if TAIL_REGS:
            k1_q = k1_hi_dq_reg
        else:
            k1_q = cdna4_async.load_shared_relaxed(k1_hi_smem, k_op1_md)
        dq2 = _k192_mfma_acc_bank(ds1_q, k1_q, dq2, DQ_BANK)
    if not ATOMIC_OVERLAP:
        if NATIVE_A16:
            _k192_atomic_native_dq64(dqacc_base, dq0, m0 + M_START, 0, SM_SCALE, MAX_SEQLENS_Q)
        else:
            buffer_atomic_add(dqacc_base, dq_off, dq0 * SM_SCALE, mask=dq_mask, sem="relaxed", scope="gpu")
    EARLY_Q_PREFETCH: gl.constexpr = (
        PREFETCH_Q_LO and TAIL_REGS and MAX_SEQLENS_Q == 1024 and not STAGGER_SECOND_ATOMIC
    )
    if EARLY_Q_PREFETCH:
        # The underfilled aligned owner has no neighboring CTA to hide the
        # first staged-dK LDS dependency. Start Q-low before the final two dQ
        # publications so their VMEM work covers more of that read's latency.
        q_prefetch_r = cdna4_async.load_shared_relaxed(q_prefetch_smem, q_prefetch_op1_nd)
    if not (ATOMIC_OVERLAP and TAIL_REGS and STAGGER_SECOND_ATOMIC):
        if NATIVE_A16:
            _k192_atomic_native_dq64(dqacc_base, dq1, m0 + M_START, 1, SM_SCALE, MAX_SEQLENS_Q)
        else:
            buffer_atomic_add(
                dqacc_base, dq_off + 64 * stride_ak, dq1 * SM_SCALE, mask=dq_mask, sem="relaxed", scope="gpu"
            )
    if PREFETCH_Q_LO and not EARLY_Q_PREFETCH:
        # Q-low survives the dS handoff in LDS.  Start its sole dK read after
        # the final dQ MFMA, leaving only the atomic publication to cover its
        # latency and avoiding a whole-dQ live-range extension.
        q_prefetch_r = cdna4_async.load_shared_relaxed(q_prefetch_smem, q_prefetch_op1_nd)
    if NATIVE_A16:
        _k192_atomic_native_dq64(dqacc_base, dq2, m0 + M_START, 2, SM_SCALE, MAX_SEQLENS_Q)
    else:
        buffer_atomic_add(
            dqacc_base, dq_off + DH * stride_ak, dq2 * SM_SCALE, mask=dq_mask, sem="relaxed", scope="gpu"
        )
    if PREFETCH_Q_LO:
        return q_prefetch_r


@gluon.jit
def _k192_dv_cols4(pt_d, do_lo_smem, dv, do_op1_nd, C: gl.constexpr):
    """One column quarter of a dV row update."""
    ROWS: gl.constexpr = dv.shape[0]
    COLS: gl.constexpr = dv.shape[1] // 4
    do_c = cdna4_async.load_shared_relaxed(do_lo_smem.slice(C * COLS, COLS, dim=1), do_op1_nd)
    return do_mma("mfma_cdna4", pt_d, do_c, gl.amd.slice(dv, [ROWS, COLS], [0, C * COLS]))


@gluon.jit
def _k192_cat_cols(a, b):
    """Concatenate two register tiles of one layout along the column axis."""
    return gl.join(a, b).permute([0, 2, 1]).reshape([a.shape[0], 2 * a.shape[1]])


@gluon.jit
def _k192_dv_interleaved(
    pt0,
    dpt0,
    st1_scaled,
    dpt1,
    de_m,
    do_lo_smem,
    dv0_lo,
    dv1_lo,
    pt_op0_nd,
    do_op1_nd,
    pt_op0_nd1,
    do_op1_nd1,
    Qdt: gl.constexpr,
    DOdt: gl.constexpr,
    iglp_token,
    DS_SCALE: gl.constexpr = 1.0,
):
    """Both dV row updates with the N64 softmax tail placed between them.

    Each dV update is issued as column quarters so the independent N64
    exponentials, dS formation and operand conversions sit between short
    MFMA groups in source order instead of after one 24-MFMA chain.  The
    FP32 accumulation order of every dV element is unchanged.
    """
    pt0_d = gl.convert_layout(pt0.to(DOdt), pt_op0_nd)
    dv0_a = _k192_dv_cols4(pt0_d, do_lo_smem, dv0_lo, do_op1_nd, 0)
    pt1 = gl.exp2(st1_scaled)
    dv0_b = _k192_dv_cols4(pt0_d, do_lo_smem, dv0_lo, do_op1_nd, 1)
    dst0_c = (pt0 * (dpt0 * DS_SCALE - de_m * DS_SCALE)).to(Qdt)
    dv0_c = _k192_dv_cols4(pt0_d, do_lo_smem, dv0_lo, do_op1_nd, 2)
    pt1_d = gl.convert_layout(pt1.to(DOdt), pt_op0_nd1)
    dv0_d = _k192_dv_cols4(pt0_d, do_lo_smem, dv0_lo, do_op1_nd, 3)
    dst1_c = (pt1 * (dpt1 * DS_SCALE - de_m * DS_SCALE)).to(Qdt)
    dv1_a = _k192_dv_cols4(pt1_d, do_lo_smem, dv1_lo, do_op1_nd1, 0)
    dv1_b = _k192_dv_cols4(pt1_d, do_lo_smem, dv1_lo, do_op1_nd1, 1)
    dv1_c = _k192_dv_cols4(pt1_d, do_lo_smem, dv1_lo, do_op1_nd1, 2)
    dv1_d = _k192_dv_cols4(pt1_d, do_lo_smem, dv1_lo, do_op1_nd1, 3)
    dv0_lo = gl.convert_layout(
        _k192_cat_cols(_k192_cat_cols(dv0_a, dv0_b), _k192_cat_cols(dv0_c, dv0_d)), dv0_lo.type.layout
    )
    dv1_lo = gl.convert_layout(
        _k192_cat_cols(_k192_cat_cols(dv1_a, dv1_b), _k192_cat_cols(dv1_c, dv1_d)), dv1_lo.type.layout
    )
    return dv0_lo, dv1_lo, dst0_c, dst1_c


@gluon.jit
def _k192_acc_mma(a, b, acc, ACC_AGPR: gl.constexpr):
    """Persistent dK/dV update, optionally pinned to AGPR accumulators."""
    if ACC_AGPR:
        return mfma_cdna4(a, b, acc, cd_regclass="a")
    return do_mma("mfma_cdna4", a, b, acc)


@gluon.jit
def _dv_fused_192_finish(pt, do_lo_smem, dv_lo, pt_op0_nd, do_op1_nd, DOdt: gl.constexpr):
    """Update dV for one N fragment after the shared score/dP phases."""
    pt_d = gl.convert_layout(pt.to(DOdt), pt_op0_nd)
    do_lo_r = cdna4_async.load_shared_relaxed(do_lo_smem, do_op1_nd)
    dv_lo = do_mma("mfma_cdna4", pt_d, do_lo_r, dv_lo)
    return dv_lo


@gluon.jit
def _dkdv_fused_192_iter(
    m_blk,
    off_h_q,
    n0,
    qk_scale,
    q_base,
    do_base,
    lse_base,
    de_base,
    dqacc_base,
    stride_qm,
    stride_qk,
    stride_dom,
    stride_dok,
    stride_lm,
    stride_dem,
    stride_am,
    stride_ak,
    k0_lo_smem,
    k0_hi_smem,
    v0_lo_smem,
    k1_lo_smem,
    k1_hi_smem,
    v1_lo_smem,
    v1_lo_reg,
    k1_lo_score_reg,
    k1_hi_score_reg,
    k1_hi_dq_reg,
    ds0_out_smem,
    ds1_out_smem,
    q_lo_smem,
    q_hi_smem,
    do_lo_smem,
    stats_in_smem,
    next_q_lo_smem,
    next_q_hi_smem,
    next_do_smem,
    next_m0,
    lse_m_in,
    de_m_in,
    dk0_lo,
    dk0_hi,
    dv0_lo,
    dk1_lo,
    dk1_hi,
    dv1_lo,
    k_op0_nm,
    qt_op1_nm,
    v_op0_nm,
    dot_op1_nm,
    pt_op0_nd,
    do_op1_nd,
    dst_op0_nd,
    q_op1_nd,
    pt_op0_nd1,
    do_op1_nd1,
    dst_op0_nd1,
    q_op1_nd1,
    dq16_ds_op0_md,
    dq16_k_op1_md,
    dq16_mma_md,
    dq16_m,
    dq16_d,
    mma_nm,
    nm_row,
    nm_col,
    q_async_layout,
    qhi_async_layout,
    ds0_smem_layout,
    ds1_smem_layout,
    stats_async_layout,
    stats_smem_layout,
    REUSE_PREFETCH_SLOT,
    SM_SCALE: gl.constexpr,
    DH: gl.constexpr,
    MAX_SEQLENS_Q: gl.constexpr,
    MAX_SEQLENS_K: gl.constexpr,
    IS_CAUSAL: gl.constexpr,
    BLOCK_M: gl.constexpr,
    Qdt: gl.constexpr,
    DOdt: gl.constexpr,
    PREFETCH_NEXT: gl.constexpr,
    PIPE_NEXT_INPUTS: gl.constexpr,
    TAIL: gl.constexpr,
    STAGE_DK: gl.constexpr,
    MFMA32_DK: gl.constexpr,
    TAIL_REGS: gl.constexpr,
    RETAIN_K1_LO_SCORE: gl.constexpr,
    SPLIT_INPUT_WAIT: gl.constexpr,
    OVERLAP_DQ_ATOMIC: gl.constexpr,
    STAGGER_SECOND_ATOMIC: gl.constexpr,
    SLICE_DP_PAIR_D32: gl.constexpr,
    K192_ACC_AGPR: gl.constexpr = False,
    K192_SCORE_FIRST: gl.constexpr = False,
    CAUSAL_STEADY: gl.constexpr = False,
):
    # Full attention folds the softmax scale into dS: dS = P * (dP * s - Delta * s)
    # is one FMA per element like the unscaled form, and it removes the per-element
    # dQ scaling before the atomics and the final dK scaling.
    PRESCALE_DS: gl.constexpr = not IS_CAUSAL
    DS_SCALE: gl.constexpr = SM_SCALE if PRESCALE_DS else 1.0
    DQ_SCALE: gl.constexpr = 1.0 if PRESCALE_DS else SM_SCALE
    """Phase-sliced KV192 body represented as legal N128 + N64 tiles.

    CAUSAL_STEADY marks a causal step past the diagonal (m0 + shift >= n0 +
    191): both fragments are active and unmasked, so the body compiles without
    the runtime tail and mask branches."""
    N0: gl.constexpr = 128
    N1: gl.constexpr = 64
    # The aligned full-attention owner pins its persistent dK accumulators to
    # AGPRs.  The freed VGPRs let IGLP3 alternate the softmax exponentials
    # with update MFMAs; issuing dV as column quarters around the N64
    # softmax tail gives it short MFMA groups to alternate with.
    ACC_AGPR: gl.constexpr = K192_ACC_AGPR
    SRC_DV_INTERLEAVE: gl.constexpr = K192_ACC_AGPR and STAGE_DK and TAIL_REGS and (not IS_CAUSAL)
    if TAIL_REGS:
        # Full attention retains the secondary V and high-K operands in
        # registers.  Their former 24-KiB LDS footprint holds a true two-stage
        # dS ring, decoupling dS lifetime from Q/dO ping-pong reuse.
        dst0_smem = ds0_out_smem
        dst1_smem = ds1_out_smem
    elif STAGE_DK:
        # dO is dead after dV and Q-high is dead after the score. Publish dS
        # into those slots so one shared MFMA32 Q operand can feed both dK rows.
        dst0_smem = do_lo_smem.reinterpret(dtype=Qdt, shape=[N0, BLOCK_M], layout=ds0_smem_layout)
        dst1_smem = q_hi_smem.reinterpret(dtype=Qdt, shape=[N1, BLOCK_M], layout=ds1_smem_layout)
    else:
        dst0_smem = q_lo_smem.reinterpret(dtype=Qdt, shape=[N0, BLOCK_M], layout=ds0_smem_layout)
        dst1_smem = do_lo_smem.reinterpret(dtype=Qdt, shape=[2, N1, BLOCK_M], layout=ds1_smem_layout).index(0)
    m0 = m_blk * BLOCK_M
    n1 = n0 + N0
    # Score/dP feed scalar softmax arithmetic and dQ feeds atomics, all of
    # which consume VGPRs.  Keep only those transient MFMA results in VGPR;
    # persistent dK/dV accumulation remains allocator-controlled.
    # The empty-asm stock-compiler fallback is useful for complete N64
    # fragments.  Keep allocator control for partial fragments, where forcing
    # the same register class lengthens the masked tail schedule.
    TRANSIENT_BANK: gl.constexpr = (
        "legacy_vgpr"
        if (not IS_CAUSAL and MAX_SEQLENS_K == 1024)
        else ("vgpr" if (MAX_SEQLENS_K % 64 == 0) else "auto")
    )
    # The low-D score is only an intermediate accumulator; the following
    # high-D score MFMA is the producer that must leave the completed score in
    # VGPR for softmax.  Let the allocator place that low-D intermediate on
    # aligned causal owners where doing so improves issue overlap without a
    # consumer-side bank conversion.  Odd unpaired K192 grids get the largest
    # benefit; the measured underfilled six-tile paired grid also benefits.
    # Masked tails and other paired/full grids retain explicit VGPR placement.
    LOW_SCORE_AUTO: gl.constexpr = (
        IS_CAUSAL and MAX_SEQLENS_K % 64 == 0 and (not STAGE_DK and (MAX_SEQLENS_K + 191) // 192 % 2 == 1)
    )
    # Paired causal and full-attention owners have enough independent row work
    # to benefit from staggering score and dP.  The occupancy-unpaired causal
    # owner favors the original compact score-then-dP order.
    # K192_SCORE_FIRST finishes the score before dP and issues dP after the
    # KV-bound masks, where P = exp2(S) can overlap the dP MFMAs.
    STAGGER_SCORE_DP: gl.constexpr = (STAGE_DK or not IS_CAUSAL) and not K192_SCORE_FIRST
    # The aligned non-head-first owner has both independent dP recurrences
    # available between its N128 and N64 low-D score fragments.  Put them
    # there to separate score-operand bursts without adding LDS or MFMA work.
    DP_PAIR_BETWEEN_SCORE: gl.constexpr = (
        STAGE_DK and TAIL_REGS and not IS_CAUSAL and not TAIL and not K192_SCORE_FIRST
    )
    QHI_D32_COPY_OVERLAP: gl.constexpr = DP_PAIR_BETWEEN_SCORE and SPLIT_INPUT_WAIT
    offs_m_col = m0 + gl.arange(0, BLOCK_M, layout=nm_col)
    m_keep = offs_m_col < MAX_SEQLENS_Q
    if PIPE_NEXT_INPUTS and not IS_CAUSAL:
        lse_m = lse_m_in[None, :]
        de_m = de_m_in[None, :]
    else:
        lse_m = gl.load(lse_base + offs_m_col * stride_lm, mask=m_keep, other=0.0)[None, :]
        de_m = gl.load(de_base + offs_m_col * stride_dem, mask=m_keep, other=0.0)[None, :]
    if IS_CAUSAL and not CAUSAL_STEADY:
        causal_shift: gl.constexpr = MAX_SEQLENS_K - MAX_SEQLENS_Q
        tail_active = ((m_blk + 1) * BLOCK_M - 1 + causal_shift) >= n1
    else:
        tail_active = True

    # Score both N fragments while the shared Q operands are live. K operands
    # are loaded and consumed one at a time, keeping their lifetimes short.
    qt_lo = cdna4_async.load_shared_relaxed(q_lo_smem.permute([1, 0]), qt_op1_nm)
    k0_lo_dot = cdna4_async.load_shared_relaxed(k0_lo_smem, k_op0_nm)
    st0 = gl.zeros([N0, BLOCK_M], dtype=gl.float32, layout=mma_nm)
    if LOW_SCORE_AUTO:
        st0 = do_mma("mfma_cdna4", k0_lo_dot, qt_lo, st0)
    else:
        st0 = _k192_mfma_acc_bank(k0_lo_dot, qt_lo, st0, TRANSIENT_BANK)
    dpt0 = gl.zeros([N0, BLOCK_M], dtype=gl.float32, layout=mma_nm)
    dpt1 = gl.zeros([N1, BLOCK_M], dtype=gl.float32, layout=mma_nm)
    if DP_PAIR_BETWEEN_SCORE:
        if SLICE_DP_PAIR_D32:
            # Keep only one D32 V/dO fragment live at a time while alternating
            # the independent N128 and N64 recurrences.  Each accumulator
            # retains the original D0 -> D32 -> D64 -> D96 FP32 order.
            for d_start in gl.static_range(0, 128, 32):
                dot_d32 = cdna4_async.load_shared_relaxed(
                    do_lo_smem.permute([1, 0]).slice(d_start, 32, dim=0), dot_op1_nm
                )
                v0_d32 = cdna4_async.load_shared_relaxed(v0_lo_smem.slice(d_start, 32, dim=1), v_op0_nm)
                dpt0 = _k192_mfma_acc_bank(v0_d32, dot_d32, dpt0, TRANSIENT_BANK)
                v1_d32 = gl.amd.slice(v1_lo_reg, [N1, 32], [0, d_start])
                dpt1 = _k192_mfma_acc_bank(v1_d32, dot_d32, dpt1, TRANSIENT_BANK)
        else:
            dot_lo = cdna4_async.load_shared_relaxed(do_lo_smem.permute([1, 0]), dot_op1_nm)
            v0_lo_dot = cdna4_async.load_shared_relaxed(v0_lo_smem, v_op0_nm)
            dpt0 = _k192_mfma_acc_bank(v0_lo_dot, dot_lo, dpt0, TRANSIENT_BANK)
            dpt1 = _k192_mfma_acc_bank(v1_lo_reg, dot_lo, dpt1, TRANSIENT_BANK)
    # Gluon does not carry values first defined in one conditional into a
    # later conditional, even when both predicates are identical.  Seed the
    # inactive N64 fragment with zero accumulators; its loads/MFMAs and output
    # updates remain guarded by tail_active.
    st1 = gl.zeros([N1, BLOCK_M], dtype=gl.float32, layout=mma_nm)
    next_lse_m = lse_m_in
    next_de_m = de_m_in
    EARLY_LSE: gl.constexpr = STAGE_DK and TAIL_REGS and (not IS_CAUSAL)
    SPLIT_NEXT_WAIT: gl.constexpr = SPLIT_INPUT_WAIT and PREFETCH_NEXT and PIPE_NEXT_INPUTS and EARLY_LSE
    if PREFETCH_NEXT and PIPE_NEXT_INPUTS and EARLY_LSE:
        # LSE is the first row statistic consumed by the next tile.  Put its
        # request ahead of the bulk Q/dO copies so it cannot remain queued
        # behind those transfers and the following dQ atomics.  Delta is used
        # later in softmax backward and keeps the shorter live range below.
        next_offs_m = next_m0 + gl.arange(0, BLOCK_M, layout=nm_col)
        next_lse_m = gl.load(lse_base + next_offs_m * stride_lm)
    if tail_active:
        if RETAIN_K1_LO_SCORE:
            k1_lo_dot = k1_lo_score_reg
        else:
            k1_lo_dot = cdna4_async.load_shared_relaxed(k1_lo_smem, k_op0_nm)
        if LOW_SCORE_AUTO:
            st1 = do_mma("mfma_cdna4", k1_lo_dot, qt_lo, st1)
        else:
            st1 = _k192_mfma_acc_bank(k1_lo_dot, qt_lo, st1, TRANSIENT_BANK)
    # The full aligned owner has two spare unified registers.  Read only the
    # first D32 half of Q-high before launching the next-tile copies, so their
    # independent VMEM work can cover this LDS dependency without extending
    # the whole D64 operand across the copy group.
    qt_hi_first = gl.zeros([32, BLOCK_M], dtype=Qdt, layout=qt_op1_nm)
    if QHI_D32_COPY_OVERLAP:
        qt_hi_first = cdna4_async.load_shared_relaxed(
            q_hi_smem.permute([1, 0]).slice(0, 32, dim=0), qt_op1_nm
        )
    if PREFETCH_NEXT:
        # The destination ping-pong slot may still contain the preceding
        # iteration's dS image.  Rendezvous immediately before its first
        # overwrite, after both low-D score fragments have absorbed most
        # cross-wave skew.
        if REUSE_PREFETCH_SLOT:
            if not TAIL_REGS:
                _k192_execution_barrier()
        if PIPE_NEXT_INPUTS:
            if IS_CAUSAL:
                # Start only the smaller Q-high fragment before softmax.  A
                # complete Q192 copy competes with the current tile's LSE;
                # the two Q-low D64 fragments are staggered below.
                _k192_issue_d192_q32_xor_async(
                    next_q_hi_smem,
                    q_base + DH,
                    next_m0,
                    stride_qm,
                    1,
                    MAX_SEQLENS_Q,
                    BLOCK_M,
                    64,
                    qhi_async_layout,
                    True,
                )
            else:
                _k192_issue_d192_q32_xor_async(
                    next_q_lo_smem,
                    q_base,
                    next_m0,
                    stride_qm,
                    1,
                    MAX_SEQLENS_Q,
                    BLOCK_M,
                    DH,
                    q_async_layout,
                    False,
                )
                _k192_issue_d192_q32_xor_async(
                    next_q_hi_smem,
                    q_base + DH,
                    next_m0,
                    stride_qm,
                    1,
                    MAX_SEQLENS_Q,
                    BLOCK_M,
                    64,
                    qhi_async_layout,
                    True,
                )
        _k192_issue_d192_q32_xor_async(
            next_do_smem, do_base, next_m0, stride_dom, 1, MAX_SEQLENS_Q, BLOCK_M, DH, q_async_layout
        )

    if STAGGER_SCORE_DP and not DP_PAIR_BETWEEN_SCORE:
        # Start the independent primary dP chain between the low- and high-D
        # score pieces.  The tail dP fragment is staggered below so each score
        # recurrence has unrelated MFMA work between its dependent updates.
        dot_lo = cdna4_async.load_shared_relaxed(do_lo_smem.permute([1, 0]), dot_op1_nm)
        v0_lo_dot = cdna4_async.load_shared_relaxed(v0_lo_smem, v_op0_nm)
        dpt0 = _k192_mfma_acc_bank(v0_lo_dot, dot_lo, dpt0, TRANSIENT_BANK)

    if QHI_D32_COPY_OVERLAP:
        # Preserve each score accumulator's D32 reduction order while
        # rotating the independent N128 and N64 chains around the second
        # Q-high LDS read.
        k0_hi_first = cdna4_async.load_shared_relaxed(k0_hi_smem.slice(0, 32, dim=1), k_op0_nm)
        st0 = _k192_mfma_acc_bank(k0_hi_first, qt_hi_first, st0, TRANSIENT_BANK)
        qt_hi_second = cdna4_async.load_shared_relaxed(
            q_hi_smem.permute([1, 0]).slice(32, 32, dim=0), qt_op1_nm
        )
        k1_hi_first = gl.amd.slice(k1_hi_score_reg, [N1, 32], [0, 0])
        st1 = _k192_mfma_acc_bank(k1_hi_first, qt_hi_first, st1, TRANSIENT_BANK)
        k0_hi_second = cdna4_async.load_shared_relaxed(k0_hi_smem.slice(32, 32, dim=1), k_op0_nm)
        st0 = _k192_mfma_acc_bank(k0_hi_second, qt_hi_second, st0, TRANSIENT_BANK)
        k1_hi_second = gl.amd.slice(k1_hi_score_reg, [N1, 32], [0, 32])
        st1 = _k192_mfma_acc_bank(k1_hi_second, qt_hi_second, st1, TRANSIENT_BANK)
    else:
        qt_hi = cdna4_async.load_shared_relaxed(q_hi_smem.permute([1, 0]), qt_op1_nm)
        k0_hi_dot = cdna4_async.load_shared_relaxed(k0_hi_smem, k_op0_nm)
        st0 = _k192_mfma_acc_bank(k0_hi_dot, qt_hi, st0, TRANSIENT_BANK)
        if tail_active:
            if STAGGER_SCORE_DP and not DP_PAIR_BETWEEN_SCORE:
                if TAIL_REGS:
                    v1_lo_dot = v1_lo_reg
                else:
                    v1_lo_dot = cdna4_async.load_shared_relaxed(v1_lo_smem, v_op0_nm)
                dpt1 = _k192_mfma_acc_bank(v1_lo_dot, dot_lo, dpt1, TRANSIENT_BANK)
            if TAIL_REGS:
                k1_hi_dot = k1_hi_score_reg
            else:
                k1_hi_dot = cdna4_async.load_shared_relaxed(k1_hi_smem, k_op0_nm)
            st1 = _k192_mfma_acc_bank(k1_hi_dot, qt_hi, st1, TRANSIENT_BANK)

    st0_scaled = st0 * qk_scale - lse_m * _LOG2E
    if TAIL:
        st0_scaled = gl.where(
            m_keep[None, :],
            st0_scaled,
            gl.full([N0, BLOCK_M], float("-inf"), dtype=gl.float32, layout=mma_nm),
        )
    if (n0 + N0) > MAX_SEQLENS_K:
        offs_n0 = n0 + gl.arange(0, N0, layout=nm_row)
        st0_scaled = gl.where(
            offs_n0[:, None] < MAX_SEQLENS_K,
            st0_scaled,
            gl.full([N0, BLOCK_M], float("-inf"), dtype=gl.float32, layout=mma_nm),
        )
    if IS_CAUSAL and not CAUSAL_STEADY:
        if (n0 + N0 - 1) > (m0 + causal_shift):
            offs_n0 = n0 + gl.arange(0, N0, layout=nm_row)
            boundary = offs_m_col[None, :] + causal_shift
            st0_scaled = gl.where(
                offs_n0[:, None] <= boundary,
                st0_scaled,
                gl.full([N0, BLOCK_M], float("-inf"), dtype=gl.float32, layout=mma_nm),
            )
    pt0 = gl.exp2(st0_scaled)

    st1_scaled = st1 * qk_scale - lse_m * _LOG2E
    if tail_active:
        if TAIL:
            st1_scaled = gl.where(
                m_keep[None, :],
                st1_scaled,
                gl.full([N1, BLOCK_M], float("-inf"), dtype=gl.float32, layout=mma_nm),
            )
        if (n1 + N1) > MAX_SEQLENS_K:
            offs_n1 = n1 + gl.arange(0, N1, layout=nm_row)
            st1_scaled = gl.where(
                offs_n1[:, None] < MAX_SEQLENS_K,
                st1_scaled,
                gl.full([N1, BLOCK_M], float("-inf"), dtype=gl.float32, layout=mma_nm),
            )
        if IS_CAUSAL and not CAUSAL_STEADY:
            if (n1 + N1 - 1) > (m0 + causal_shift):
                offs_n1 = n1 + gl.arange(0, N1, layout=nm_row)
                boundary = offs_m_col[None, :] + causal_shift
                st1_scaled = gl.where(
                    offs_n1[:, None] <= boundary,
                    st1_scaled,
                    gl.full([N1, BLOCK_M], float("-inf"), dtype=gl.float32, layout=mma_nm),
                )

    if not STAGGER_SCORE_DP:
        # Preserve the compact source order for underfilled causal owners.
        dot_lo = cdna4_async.load_shared_relaxed(do_lo_smem.permute([1, 0]), dot_op1_nm)
        v0_lo_dot = cdna4_async.load_shared_relaxed(v0_lo_smem, v_op0_nm)
        dpt0 = _k192_mfma_acc_bank(v0_lo_dot, dot_lo, dpt0, TRANSIENT_BANK)
        if tail_active:
            if TAIL_REGS:
                v1_lo_dot = v1_lo_reg
            else:
                v1_lo_dot = cdna4_async.load_shared_relaxed(v1_lo_smem, v_op0_nm)
            dpt1 = _k192_mfma_acc_bank(v1_lo_dot, dot_lo, dpt1, TRANSIENT_BANK)

    if SRC_DV_INTERLEAVE:
        dv0_lo, dv1_lo, dst0_c, dst1_c = _k192_dv_interleaved(
            pt0,
            dpt0,
            st1_scaled,
            dpt1,
            de_m,
            do_lo_smem,
            dv0_lo,
            dv1_lo,
            pt_op0_nd,
            do_op1_nd,
            pt_op0_nd1,
            do_op1_nd1,
            Qdt,
            DOdt,
            off_h_q,
            DS_SCALE=DS_SCALE,
        )
    else:
        dst0_c = (pt0 * (dpt0 * DS_SCALE - de_m * DS_SCALE)).to(Qdt)
    if SRC_DV_INTERLEAVE:
        pass
    elif STAGE_DK:
        dv0_lo = _dv_fused_192_finish(pt0, do_lo_smem, dv0_lo, pt_op0_nd, do_op1_nd, DOdt)
    else:
        # Both fragments have the same Q32 dK reduction operand. Retain Q,
        # but reload dO for N64 to keep the general path at 224 VGPRs.
        q_lo_r = cdna4_async.load_shared_relaxed(q_lo_smem, q_op1_nd)
        q_hi_r = cdna4_async.load_shared_relaxed(q_hi_smem, q_op1_nd)
        dk0_lo, dk0_hi, dv0_lo = _dkdv_fused_192_finish(
            pt0,
            dst0_c,
            do_lo_smem,
            q_lo_r,
            q_hi_r,
            dk0_lo,
            dk0_hi,
            dv0_lo,
            pt_op0_nd,
            do_op1_nd,
            dst_op0_nd,
            DOdt,
        )
    SIX_K192_TILES: gl.constexpr = (MAX_SEQLENS_K + 191) // 192 == 6
    if PREFETCH_NEXT and PIPE_NEXT_INPUTS and IS_CAUSAL:
        # Cover the first Q-low D64 copy with the independent N64 row update.
        _k192_issue_d192_q32_xor_async(
            next_q_lo_smem.slice(0, 64, dim=1),
            q_base,
            next_m0,
            stride_qm,
            1,
            MAX_SEQLENS_Q,
            BLOCK_M,
            64,
            qhi_async_layout,
            True,
        )
        if SIX_K192_TILES:
            # With three symmetric owners per head, both D64 copies benefit
            # from the same softmax/dV latency cover before the input handoff.
            _k192_issue_d192_q32_xor_async(
                next_q_lo_smem.slice(64, 64, dim=1),
                q_base + 64,
                next_m0,
                stride_qm,
                1,
                MAX_SEQLENS_Q,
                BLOCK_M,
                64,
                qhi_async_layout,
                True,
            )
        if CAUSAL_STEADY:
            # Without the tail guard's block boundary, LLVM sinks these
            # copies onto the dS handoff wait, which then drains them.
            gl.amd.hint.sched_barrier()
    if not SRC_DV_INTERLEAVE:
        dst1_c = gl.zeros([N1, BLOCK_M], dtype=Qdt, layout=mma_nm)
    if SRC_DV_INTERLEAVE:
        pass
    elif tail_active:
        pt1 = gl.exp2(st1_scaled)
        dst1_c = (pt1 * (dpt1 * DS_SCALE - de_m * DS_SCALE)).to(Qdt)
        if STAGE_DK:
            dv1_lo = _dv_fused_192_finish(pt1, do_lo_smem, dv1_lo, pt_op0_nd1, do_op1_nd1, DOdt)
        else:
            if MFMA32_DK:
                q1_lo_r = cdna4_async.load_shared_relaxed(q_lo_smem, q_op1_nd1)
                q1_hi_r = cdna4_async.load_shared_relaxed(q_hi_smem, q_op1_nd1)
                dk1_lo, dk1_hi, dv1_lo = _dkdv_fused_192_finish(
                    pt1,
                    dst1_c,
                    do_lo_smem,
                    q1_lo_r,
                    q1_hi_r,
                    dk1_lo,
                    dk1_hi,
                    dv1_lo,
                    pt_op0_nd1,
                    do_op1_nd1,
                    dst_op0_nd1,
                    DOdt,
                )
            else:
                dk1_lo, dk1_hi, dv1_lo = _dkdv_fused_192_finish(
                    pt1,
                    dst1_c,
                    do_lo_smem,
                    q_lo_r,
                    q_hi_r,
                    dk1_lo,
                    dk1_hi,
                    dv1_lo,
                    pt_op0_nd1,
                    do_op1_nd1,
                    dst_op0_nd1,
                    DOdt,
                )
    if PREFETCH_NEXT and PIPE_NEXT_INPUTS and IS_CAUSAL and not SIX_K192_TILES:
        # Other owner counts have different device-wide phase schedules. Keep
        # their established second-half placement after both row updates.
        _k192_issue_d192_q32_xor_async(
            next_q_lo_smem.slice(64, 64, dim=1),
            q_base + 64,
            next_m0,
            stride_qm,
            1,
            MAX_SEQLENS_Q,
            BLOCK_M,
            64,
            qhi_async_layout,
            True,
        )
    # dO and Q-high are dead after both row updates. Alias those current
    # ping-pong slots as the N128 and N64 dS images. Q-low remains intact, so
    # only the smaller Q-high dK operands must cross the dS handoff.
    if STAGE_DK:
        q_hi_r = cdna4_async.load_shared_relaxed(q_hi_smem, q_op1_nd)
        if TAIL_REGS:
            # Full attention already owns a dedicated dS ring for dQ.  Keep
            # the corresponding dK operands in their input layout as well, so
            # independent dK MFMAs can cover dQ atomics without re-reading dS.
            dst0_d = gl.convert_layout(dst0_c, dst_op0_nd)
            dst1_d = gl.convert_layout(dst1_c, dst_op0_nd1)
    # When the caller has already issued Q(next), dO(next) was committed above.
    # Complete both copies here, before publishing this tile's dQ atomics.  The
    # next iteration can then start computing immediately while these atomics
    # drain, instead of forcing them through the loop-header VMEM wait.
    if PREFETCH_NEXT and PIPE_NEXT_INPUTS:
        if SPLIT_NEXT_WAIT:
            # Q-next is the first input consumed by the following score.  Its
            # group precedes dO-next, so publish Q at the first mandatory
            # handoff while leaving dO and the early LSE request in flight.
            # The dS publication below supplies the second existing handoff.
            cdna4_async.wait_group(1)
        else:
            cdna4_async.wait_group(0)
        # Preserve the original short-sequence pipeline: dQ atomics hide
        # these cache-hot VGPR loads without paying an extra LDS handoff.
        next_offs_m = next_m0 + gl.arange(0, BLOCK_M, layout=nm_col)
        if not EARLY_LSE:
            next_lse_m = gl.load(lse_base + next_offs_m * stride_lm)
        if not SPLIT_NEXT_WAIT:
            next_de_m = gl.load(de_base + next_offs_m * stride_dem)
    else:
        gl.barrier()
    dst0_smem.store(dst0_c)
    dst1_smem.store(dst1_c)
    if SPLIT_NEXT_WAIT:
        # The dedicated dS ring does not alias dO-next.  Let dO and LSE
        # progress across the first barrier and the dS stores, then use the
        # already-required dS handoff to publish all three.  Delta remains
        # deferred until after the first dQ/dK phase below.
        cdna4_async.wait_group(0)
    else:
        gl.barrier()
    GROUP_PRIMARY_DK: gl.constexpr = STAGE_DK and TAIL_REGS and QHI_D32_COPY_OVERLAP
    q_lo_r = _publish_k192_dq16(
        m0,
        dst0_smem,
        dst1_smem,
        k0_lo_smem,
        k0_hi_smem,
        k1_lo_smem,
        k1_hi_smem,
        k1_hi_dq_reg,
        q_lo_smem,
        dqacc_base,
        stride_am,
        stride_ak,
        dq16_ds_op0_md,
        dq16_k_op1_md,
        q_op1_nd,
        dq16_mma_md,
        dq16_m,
        dq16_d,
        DQ_SCALE,
        DH,
        MAX_SEQLENS_Q,
        0,
        tail_active,
        TAIL_REGS,
        STAGE_DK,
        OVERLAP_DQ_ATOMIC,
        STAGGER_SECOND_ATOMIC,
    )
    if STAGE_DK:
        if not TAIL_REGS:
            dst0_d = cdna4_async.load_shared_relaxed(dst0_smem, dst_op0_nd)
            # The tail image is always published, so only its MFMA needs the
            # runtime activity guard.
            dst1_d = cdna4_async.load_shared_relaxed(dst1_smem, dst_op0_nd1)
        dk0_lo = _k192_acc_mma(dst0_d, q_lo_r, dk0_lo, ACC_AGPR)
        if GROUP_PRIMARY_DK:
            dk0_hi = _k192_acc_mma(dst0_d, q_hi_r, dk0_hi, ACC_AGPR)
        if tail_active:
            dk1_lo = _k192_acc_mma(dst1_d, q_lo_r, dk1_lo, ACC_AGPR)
            if GROUP_PRIMARY_DK:
                dk1_hi = _k192_acc_mma(dst1_d, q_hi_r, dk1_hi, ACC_AGPR)
    if SPLIT_NEXT_WAIT:
        # Delta is not consumed until dS formation in the next iteration.
        # Issue it after the first dQ/dK phase to avoid carrying its result
        # through that register-heavy tail; the second dQ tile and next score
        # phase still cover the global-load latency.
        next_offs_m = next_m0 + gl.arange(0, BLOCK_M, layout=nm_col)
        next_de_m = gl.load(de_base + next_offs_m * stride_dem)
    _publish_k192_dq16(
        m0,
        dst0_smem,
        dst1_smem,
        k0_lo_smem,
        k0_hi_smem,
        k1_lo_smem,
        k1_hi_smem,
        k1_hi_dq_reg,
        q_lo_smem,
        dqacc_base,
        stride_am,
        stride_ak,
        dq16_ds_op0_md,
        dq16_k_op1_md,
        q_op1_nd,
        dq16_mma_md,
        dq16_m,
        dq16_d,
        DQ_SCALE,
        DH,
        MAX_SEQLENS_Q,
        16,
        tail_active,
        TAIL_REGS,
        False,
        OVERLAP_DQ_ATOMIC,
        STAGGER_SECOND_ATOMIC,
    )
    if STAGE_DK:
        if not TAIL_REGS:
            dst0_d = cdna4_async.load_shared_relaxed(dst0_smem, dst_op0_nd)
            dst1_d = cdna4_async.load_shared_relaxed(dst1_smem, dst_op0_nd1)
        if not GROUP_PRIMARY_DK:
            dk0_hi = _k192_acc_mma(dst0_d, q_hi_r, dk0_hi, ACC_AGPR)
        if tail_active and not GROUP_PRIMARY_DK:
            dk1_hi = _k192_acc_mma(dst1_d, q_hi_r, dk1_hi, ACC_AGPR)
    return (dk0_lo, dk0_hi, dv0_lo, dk1_lo, dk1_hi, dv1_lo, next_lse_m, next_de_m)


@gluon.constexpr_function
def _k192_stage_layout(ROWS, COLS):
    """Row-major staging map with row bits XOR-ed into column bits 3+ (bank spread
    for the column-major MFMA32 writes; 8-column groups stay contiguous)."""
    cols = [[0, 1 << b] for b in range(COLS.bit_length() - 1)]
    rows = [[1 << b, (8 << b) if (8 << b) < COLS else 0] for b in range(ROWS.bit_length() - 1)]
    return SharedLinearLayout(offset_bases=cols + rows, block_bases=[], alignment=16)


@gluon.jit
def _k192_stage_store_write(x, raw_smem, ROWS: gl.constexpr, COLS: gl.constexpr):
    stage = raw_smem.reinterpret(dtype=x.dtype, shape=[ROWS, COLS], layout=_k192_stage_layout(ROWS, COLS))
    stage.store(x)


@gluon.jit
def _k192_stage_store_read(
    raw_smem,
    dtype: gl.constexpr,
    base,
    n_start,
    row_stride,
    col_start: gl.constexpr,
    MAX_N: gl.constexpr,
    ROWS: gl.constexpr,
    COLS: gl.constexpr,
):
    stage = raw_smem.reinterpret(dtype=dtype, shape=[ROWS, COLS], layout=_k192_stage_layout(ROWS, COLS))
    rd: gl.constexpr = gl.BlockedLayout([1, 8], [64 // (COLS // 8), COLS // 8], [gl.num_warps(), 1], [1, 0])
    rows = n_start + gl.arange(0, ROWS, layout=gl.SliceLayout(dim=1, parent=rd))
    cols = col_start + gl.arange(0, COLS, layout=gl.SliceLayout(dim=0, parent=rd))
    _buffer_store_streaming(
        stage.load(rd),
        base,
        (rows[:, None] * row_stride + cols[None, :]).to(gl.int32),
        mask=rows[:, None] < MAX_N,
    )


@gluon.jit
def _bwd_kernel_k192(
    Q,
    K,
    V,
    DO,
    LSE,
    Delta,
    DK,
    DV,
    DQ_ACC,
    SM_SCALE: gl.constexpr,
    stride_qz,
    stride_qh,
    stride_qm,
    stride_qk,
    stride_kz,
    stride_kh,
    stride_kn,
    stride_kk,
    stride_vz,
    stride_vh,
    stride_vn,
    stride_vk,
    stride_doz,
    stride_doh,
    stride_dom,
    stride_dok,
    stride_lz,
    stride_lh,
    stride_lm,
    stride_dez,
    stride_deh,
    stride_dem,
    stride_dkz,
    stride_dkh,
    stride_dkn,
    stride_dkk,
    stride_dvz,
    stride_dvh,
    stride_dvn,
    stride_dvk,
    stride_az,
    stride_ah,
    stride_am,
    stride_ak,
    HQ: gl.constexpr,
    HK: gl.constexpr,
    ACTUAL_BLOCK_DMODEL: gl.constexpr,
    VALUE_HEAD_DIM: gl.constexpr,
    MAX_SEQLENS_Q: gl.constexpr,
    MAX_SEQLENS_K: gl.constexpr,
    IS_CAUSAL: gl.constexpr,
    BLOCK_M: gl.constexpr,
    BLOCK_N: gl.constexpr,
    PAIR_CAUSAL: gl.constexpr = False,
    HEAD_FIRST: gl.constexpr = False,
    SPLIT_INPUT_WAIT: gl.constexpr = False,
    STAGGER_SECOND_DQ_ATOMIC: gl.constexpr = False,
    XCD_REMAP: gl.constexpr = False,
    PASS_TABLE_6: gl.constexpr = False,
    K192_ACC_AGPR: gl.constexpr = False,
    K192_SCORE_FIRST: gl.constexpr = False,
):
    num_warps: gl.constexpr = gl.num_warps()
    gl.static_assert(ACTUAL_BLOCK_DMODEL == 192)
    gl.static_assert(VALUE_HEAD_DIM == 128)
    gl.static_assert(BLOCK_M == 32 and BLOCK_N == 128 and num_warps == 4)
    # AGPR dK accumulators are verified on these aligned grids only.
    gl.static_assert(
        (
            not K192_ACC_AGPR
            or (
                IS_CAUSAL
                and PAIR_CAUSAL
                and (HQ == 128)
                and (HK == 128)
                and (MAX_SEQLENS_Q == 1024)
                and (MAX_SEQLENS_K == 1024)
            )
            or (
                not IS_CAUSAL
                and (not PAIR_CAUSAL)
                and (
                    HQ == 128
                    and HK == 128
                    and (MAX_SEQLENS_Q == 1024)
                    and (MAX_SEQLENS_K == 1024)
                    or (HQ == 40 and HK == 40 and (MAX_SEQLENS_Q == 512) and (MAX_SEQLENS_K == 512))
                    or (HQ == 16 and HK == 16 and (MAX_SEQLENS_Q == 1024) and (MAX_SEQLENS_K == 1024))
                )
            )
        )
    )
    gl.static_assert(not K192_SCORE_FIRST or K192_ACC_AGPR)
    if HEAD_FIRST:
        off_h_q = gl.program_id(0)
        pid_ns = gl.program_id(1)
    else:
        pid_ns = gl.program_id(0)
        off_h_q = gl.program_id(1)
    off_z = gl.program_id(2)
    if XCD_REMAP:
        # Workgroups are dealt to gfx950's eight XCDs by linear id mod 8.
        # Re-deal the (tile, batch*head) owners so every tile of one
        # (batch, head) lands on the same XCD, sharing its L2 copy of that
        # head's Q/dO stream.  Requires (B * H) % 8 == 0.
        gl.static_assert(not HEAD_FIRST)
        n_tiles = gl.num_programs(0)
        n_heads = gl.num_programs(1)
        lin = pid_ns + n_tiles * (off_h_q + n_heads * off_z)
        xcd = lin % 8
        slot = lin // 8
        bh = (slot // n_tiles) * 8 + xcd
        pid_ns = slot % n_tiles
        off_h_q = bh % n_heads
        off_z = bh // n_heads
    pid_n = pid_ns
    off_h_k = off_h_q * HK // HQ
    # Gluon layout extents are powers of two, but D192's accumulator budget can
    # hold exactly 192 KV rows when represented as independent N128 and N64
    # fragments (160 + 80 fp32 accumulator elements per lane).
    KV_TILE: gl.constexpr = 192
    TAIL_N: gl.constexpr = 64
    DH: gl.constexpr = 128
    QK_HI: gl.constexpr = ACTUAL_BLOCK_DMODEL - DH
    qk_scale: gl.constexpr = SM_SCALE * _LOG2E
    # Paired causal owners always contain a full N128 fragment.  Use gfx950's
    # wider MFMA for that fragment's dK only; dV and the N64 tail retain the
    # established 16x16 layout.  Staging dS through LDS already converts it to
    # the wider operand layout, avoiding a register-layout conversion scratch.
    # With AGPR dK/dV accumulators the 16x16 dK layout
    # frees the VGPRs the MFMA32 image needs; the staged dK stores no longer
    # depend on the MFMA32 ownership.
    USE_MFMA32_DK: gl.constexpr = PAIR_CAUSAL and not K192_ACC_AGPR
    # Aligned full attention can trade the secondary V/high-K LDS images for
    # persistent dot operands, making room for a dedicated two-stage dS ring.
    # Masked N tails reach the register ceiling and retain the lower-register
    # LDS path and its execution rendezvous, as do all causal owners.
    TAIL_REGS: gl.constexpr = not IS_CAUSAL and MAX_SEQLENS_K % 64 == 0
    # Starting dQ publication before the final independent MFMA consistently
    # helps causal owners. It also helps aligned full-attention owners except
    # for the short head-first topology, where the compact established burst
    # wins. Masked full tails retain that established resource schedule.
    OVERLAP_DQ_ATOMIC: gl.constexpr = IS_CAUSAL or (TAIL_REGS and (MAX_SEQLENS_Q >= 768 or not HEAD_FIRST))
    # Retain the secondary low-K score operand once per CTA when either the
    # aligned exact-half launch needs the split input handoff or the saturated
    # H128/N1024 or saturated H40/N512 16-bit head-first loops can
    # amortize the register cost.  This replaces one cross-wave LDS read in
    # every Q32 iteration without creating a loop-carried value or changing
    # the K image used by dQ.  Other grids retain the established LDS path.
    RETAIN_K1_LO_SCORE: gl.constexpr = TAIL_REGS and (
        SPLIT_INPUT_WAIT
        or (
            HEAD_FIRST
            and HQ == 128
            and (MAX_SEQLENS_Q == 1024)
            and (MAX_SEQLENS_K == 1024)
            and (Q.dtype.element_ty == gl.bfloat16 or Q.dtype.element_ty == gl.float16)
        )
        or (
            HEAD_FIRST
            and HQ == 40
            and (MAX_SEQLENS_Q == 512)
            and (MAX_SEQLENS_K == 512)
            and (Q.dtype.element_ty == gl.bfloat16 or Q.dtype.element_ty == gl.float16)
        )
    )
    # Aligned full owners have one resident CTA per CU because K192 consumes
    # the full LDS budget.  Move dK behind the two dQ publications to cover
    # atomic latency.  The saturated H128/N1024 and H40/N512 head-first
    # families also profit from this ordering: it removes a large number of
    # accumulator-bank moves under stock allocation while remaining
    # spill-free.  Other head-first shapes keep the compact established live
    # range until they have the same measured evidence.
    STAGE_DK_HEAD_FIRST: gl.constexpr = HEAD_FIRST and (
        (HQ == 128 and MAX_SEQLENS_Q == 1024) or (HQ == 40 and MAX_SEQLENS_Q == 512)
    )
    STAGE_DK_UPDATES: gl.constexpr = PAIR_CAUSAL or (
        TAIL_REGS and MAX_SEQLENS_Q % BLOCK_M == 0 and (not HEAD_FIRST or STAGE_DK_HEAD_FIRST)
    )
    # D32 dP slicing shortens operand lifetimes for the H128/N1024 head-first
    # full owner in both input dtypes, and lowers the BF16 allocation for the
    # saturated H40/N512 full grids.  The FP16 rule is kept to the grid it
    # was measured on.
    SLICE_DP_PAIR_D32: gl.constexpr = (
        Q.dtype.element_ty == gl.float16
        and (not IS_CAUSAL)
        and HEAD_FIRST
        and (not PAIR_CAUSAL)
        and (HQ == 128)
        and (HK == 128)
        and (MAX_SEQLENS_Q == 1024)
        and (MAX_SEQLENS_K == 1024)
        or (
            Q.dtype.element_ty == gl.bfloat16
            and (
                STAGE_DK_HEAD_FIRST
                and HQ == 128
                and (MAX_SEQLENS_Q == 1024)
                and (MAX_SEQLENS_K == 1024)
                or (
                    STAGE_DK_UPDATES
                    and STAGGER_SECOND_DQ_ATOMIC
                    and (HQ == 40)
                    and (MAX_SEQLENS_Q == 512)
                    and (MAX_SEQLENS_K == 512)
                )
            )
        )
    )
    # A non-head-first K192 grid benefits from keeping the smaller N64 dV
    # recurrence in VGPRs.  The native bank assignment lowers combined
    # allocation without spilling; stock and head-first launches retain the
    # allocator's established choice.

    mma_nm: gl.constexpr = AMDMFMALayout(
        version=4, instr_shape=[16, 16, 32], transposed=True, warps_per_cta=[num_warps, 1]
    )
    if USE_MFMA32_DK:
        mma_dk_nd: gl.constexpr = AMDMFMALayout(
            version=4, instr_shape=[32, 32, 16], transposed=False, warps_per_cta=[2, 2]
        )
    else:
        mma_dk_nd: gl.constexpr = AMDMFMALayout(
            version=4, instr_shape=[16, 16, 32], transposed=True, warps_per_cta=[num_warps, 1]
        )
    mma_dv_nd: gl.constexpr = AMDMFMALayout(
        version=4, instr_shape=[16, 16, 32], transposed=True, warps_per_cta=[num_warps, 1]
    )
    if USE_MFMA32_DK:
        mma_dk_nd1: gl.constexpr = AMDMFMALayout(
            version=4, instr_shape=[32, 32, 16], transposed=False, warps_per_cta=[2, 2]
        )
    else:
        mma_dk_nd1: gl.constexpr = AMDMFMALayout(
            version=4, instr_shape=[16, 16, 32], transposed=True, warps_per_cta=[num_warps, 1]
        )
    mma_dv_nd1: gl.constexpr = AMDMFMALayout(
        version=4, instr_shape=[16, 16, 32], transposed=True, warps_per_cta=[num_warps, 1]
    )
    dq16_mma_md: gl.constexpr = AMDMFMALayout(
        version=4,
        instr_shape=[16, 16, 32],
        transposed=(DQ_ACC.dtype.element_ty == gl.bfloat16 or DQ_ACC.dtype.element_ty == gl.float16),
        warps_per_cta=[1, num_warps],
    )
    KW: gl.constexpr = 8
    k_op0_nm: gl.constexpr = DotOperandLayout(0, mma_nm, k_width=KW)
    qt_op1_nm: gl.constexpr = DotOperandLayout(1, mma_nm, k_width=KW)
    v_op0_nm: gl.constexpr = DotOperandLayout(0, mma_nm, k_width=KW)
    dot_op1_nm: gl.constexpr = DotOperandLayout(1, mma_nm, k_width=KW)
    pt_op0_nd: gl.constexpr = DotOperandLayout(0, mma_dv_nd, k_width=KW)
    do_op1_nd: gl.constexpr = DotOperandLayout(1, mma_dv_nd, k_width=KW)
    dst_op0_nd: gl.constexpr = DotOperandLayout(0, mma_dk_nd, k_width=KW)
    q_op1_nd: gl.constexpr = DotOperandLayout(1, mma_dk_nd, k_width=KW)
    KW1: gl.constexpr = 8
    pt_op0_nd1: gl.constexpr = DotOperandLayout(0, mma_dv_nd1, k_width=KW1)
    do_op1_nd1: gl.constexpr = DotOperandLayout(1, mma_dv_nd1, k_width=KW1)
    dst_op0_nd1: gl.constexpr = DotOperandLayout(0, mma_dk_nd1, k_width=KW1)
    q_op1_nd1: gl.constexpr = DotOperandLayout(1, mma_dk_nd1, k_width=KW1)
    dq16_ds_op0_md: gl.constexpr = DotOperandLayout(0, dq16_mma_md, k_width=KW)
    dq16_k_op1_md: gl.constexpr = DotOperandLayout(1, dq16_mma_md, k_width=KW)
    nm_row: gl.constexpr = gl.SliceLayout(dim=1, parent=mma_nm)
    nm_col: gl.constexpr = gl.SliceLayout(dim=0, parent=mma_nm)
    dq16_m: gl.constexpr = gl.SliceLayout(dim=1, parent=dq16_mma_md)
    dq16_d: gl.constexpr = gl.SliceLayout(dim=0, parent=dq16_mma_md)

    # 128x128 K/V DMA: same proven 64-row mapping plus a per-thread row-64 bit.

    # Store the primary K low fragment through an ordinary contiguous alias,
    # then reinterpret the same bytes with D64 rotating an LDS bank-select bit
    # and N8 folded with D64.  This targets the transposed K reads used by dQ
    # without changing the logical matrix seen by either score or dQ MFMAs.
    k_lo_offset_bases: gl.constexpr = [
        [0, 1],
        [0, 2],
        [0, 4],
        [0, 8],
        [0, 64],
        [1, 0],
        [2, 0],
        [4, 0],
        [8, 64],
        [0, 16],
        [0, 32],
        [16, 0],
        [32, 0],
        [64, 0],
    ]
    k_lo_smem_layout: gl.constexpr = SharedLinearLayout(
        offset_bases=k_lo_offset_bases, block_bases=[], alignment=16
    )
    k_lo_raw_smem_layout: gl.constexpr = SharedLinearLayout(
        offset_bases=[
            [0, 0, 1],
            [0, 0, 2],
            [0, 0, 4],
            [0, 1, 0],
            [0, 2, 0],
            [0, 4, 0],
            [0, 8, 0],
            [1, 0, 0],
            [2, 0, 0],
            [4, 0, 0],
            [8, 0, 0],
            [16, 0, 0],
            [32, 0, 0],
            [64, 0, 0],
        ],
        block_bases=[],
        alignment=16,
    )
    k_lo_raw_async_layout: gl.constexpr = DistributedLinearLayout(
        reg_bases=[[0, 0, 1], [0, 0, 2], [0, 0, 4], [16, 0, 0], [32, 0, 0], [64, 0, 0]],
        lane_bases=[[0, 1, 0], [0, 2, 0], [0, 4, 0], [0, 8, 0], [1, 0, 0], [2, 0, 0]],
        warp_bases=[[4, 0, 0], [8, 0, 0]],
        block_bases=[],
        shape=[BLOCK_N, DH // 8, 8],
    )

    # Exact [N128,D64] high-K layout. Keeping D64 physical (not merely masked)
    # lets both the score and dQ high MFMAs emit half as many instructions.
    k_hi_offset_bases: gl.constexpr = [
        [0, 1],
        [0, 2],
        [0, 4],
        [0, 8],
        [0, 32],
        [1, 0],
        [2, 0],
        [4, 0],
        [8, 32],
        [0, 16],
        [16, 0],
        [32, 0],
        [64, 0],
    ]
    k_hi_smem_layout: gl.constexpr = SharedLinearLayout(
        offset_bases=k_hi_offset_bases, block_bases=[], alignment=16
    )
    k_hi_raw_smem_layout: gl.constexpr = SharedLinearLayout(
        offset_bases=[
            [0, 0, 1],
            [0, 0, 2],
            [0, 0, 4],
            [0, 1, 0],
            [0, 2, 0],
            [0, 4, 0],
            [1, 0, 0],
            [2, 0, 0],
            [4, 0, 0],
            [8, 0, 0],
            [16, 0, 0],
            [32, 0, 0],
            [64, 0, 0],
        ],
        block_bases=[],
        alignment=16,
    )
    k_hi_raw_async_layout: gl.constexpr = DistributedLinearLayout(
        reg_bases=[[0, 0, 1], [0, 0, 2], [0, 0, 4], [32, 0, 0], [64, 0, 0]],
        lane_bases=[[0, 1, 0], [0, 2, 0], [0, 4, 0], [1, 0, 0], [2, 0, 0], [4, 0, 0]],
        warp_bases=[[8, 0, 0], [16, 0, 0]],
        block_bases=[],
        shape=[BLOCK_N, QK_HI // 8, 8],
    )

    # Exact, unpadded secondary N64 fragment.  Avoiding padding here keeps the
    # complete KV192 + double-buffered Q/dO payload below gfx950's 160-KiB LDS
    # limit.  The row-major bases retain legal transposed dot-operand reads.
    k1_lo_offset_bases: gl.constexpr = [
        [0, 1],
        [0, 2],
        [0, 4],
        [0, 8],
        [0, 64],
        [1, 0],
        [2, 0],
        [4, 0],
        [8, 64],
        [0, 16],
        [0, 32],
        [16, 0],
        [32, 0],
    ]
    k1_lo_smem_layout: gl.constexpr = SharedLinearLayout(
        offset_bases=k1_lo_offset_bases, block_bases=[], alignment=16
    )
    k1_lo_raw_smem_layout: gl.constexpr = SharedLinearLayout(
        offset_bases=[
            [0, 0, 1],
            [0, 0, 2],
            [0, 0, 4],
            [0, 1, 0],
            [0, 2, 0],
            [0, 4, 0],
            [0, 8, 0],
            [1, 0, 0],
            [2, 0, 0],
            [4, 0, 0],
            [8, 0, 0],
            [16, 0, 0],
            [32, 0, 0],
        ],
        block_bases=[],
        alignment=16,
    )
    k1_lo_raw_layout: gl.constexpr = DistributedLinearLayout(
        reg_bases=[[0, 0, 1], [0, 0, 2], [0, 0, 4], [16, 0, 0], [32, 0, 0]],
        lane_bases=[[0, 1, 0], [0, 2, 0], [0, 4, 0], [0, 8, 0], [1, 0, 0], [2, 0, 0]],
        warp_bases=[[4, 0, 0], [8, 0, 0]],
        block_bases=[],
        shape=[TAIL_N, DH // 8, 8],
    )
    k1_hi_offset_bases: gl.constexpr = [
        [0, 1],
        [0, 2],
        [0, 4],
        [0, 8],
        [0, 32],
        [1, 0],
        [2, 0],
        [4, 0],
        [8, 32],
        [0, 16],
        [16, 0],
        [32, 0],
    ]
    k1_hi_smem_layout: gl.constexpr = SharedLinearLayout(
        offset_bases=k1_hi_offset_bases, block_bases=[], alignment=16
    )
    k1_hi_raw_smem_layout: gl.constexpr = SharedLinearLayout(
        offset_bases=[
            [0, 0, 1],
            [0, 0, 2],
            [0, 0, 4],
            [0, 1, 0],
            [0, 2, 0],
            [0, 4, 0],
            [1, 0, 0],
            [2, 0, 0],
            [4, 0, 0],
            [8, 0, 0],
            [16, 0, 0],
            [32, 0, 0],
        ],
        block_bases=[],
        alignment=16,
    )
    k1_hi_raw_layout: gl.constexpr = DistributedLinearLayout(
        reg_bases=[[0, 0, 1], [0, 0, 2], [0, 0, 4], [32, 0, 0]],
        lane_bases=[[0, 1, 0], [0, 2, 0], [0, 4, 0], [1, 0, 0], [2, 0, 0], [4, 0, 0]],
        warp_bases=[[8, 0, 0], [16, 0, 0]],
        block_bases=[],
        shape=[TAIL_N, QK_HI // 8, 8],
    )

    # Q32 is the full reduction width of gfx950's 16x16x32 BF16 MFMA.  Reload
    # the six K/V dot operands per iteration instead of retaining them across
    # the loop: the former K192/Q32 prototype spilled at the 512-register
    # ceiling, while this preserves the wider ownership without that pressure.
    # Q/dO are consumed both normally and transposed. Write through a coalesced
    # 16x16-tiled alias and read through the row8/column16 XOR alias; the source
    # permutation in _k192_issue_d192_q32_xor_async preserves logical values.
    q_load_bases: gl.constexpr = [
        [0, 1],
        [0, 2],
        [0, 4],
        [0, 8],
        [0, 16],
        [1, 0],
        [2, 0],
        [4, 0],
        [8, 0],
        [0, 32],
        [0, 64],
        [16, 0],
    ]
    q_xor_bases: gl.constexpr = [
        [0, 1],
        [0, 2],
        [0, 4],
        [0, 8],
        [0, 16],
        [1, 0],
        [2, 0],
        [4, 0],
        [8, 16],
        [0, 32],
        [0, 64],
        [16, 0],
    ]
    q_load_smem_layout: gl.constexpr = SharedLinearLayout(
        offset_bases=q_load_bases, block_bases=[], alignment=16
    )
    q_xor_smem_layout: gl.constexpr = SharedLinearLayout(
        offset_bases=q_xor_bases, block_bases=[], alignment=16
    )
    q_async_layout: gl.constexpr = DistributedLinearLayout(
        reg_bases=[[0, 1], [0, 2], [0, 4], [16, 0]],
        lane_bases=[[0, 8], [0, 16], [1, 0], [2, 0], [4, 0], [8, 0]],
        warp_bases=[[0, 32], [0, 64]],
        block_bases=[],
        shape=[BLOCK_M, DH],
    )
    qhi_load_bases: gl.constexpr = [
        [0, 1],
        [0, 2],
        [0, 4],
        [0, 8],
        [0, 16],
        [1, 0],
        [2, 0],
        [4, 0],
        [8, 0],
        [0, 32],
        [16, 0],
    ]
    qhi_xor_bases: gl.constexpr = [
        [0, 1],
        [0, 2],
        [0, 4],
        [0, 8],
        [0, 16],
        [1, 0],
        [2, 0],
        [4, 0],
        [8, 16],
        [0, 32],
        [16, 0],
    ]
    qhi_load_smem_layout: gl.constexpr = SharedLinearLayout(
        offset_bases=qhi_load_bases, block_bases=[], alignment=16
    )
    qhi_xor_smem_layout: gl.constexpr = SharedLinearLayout(
        offset_bases=qhi_xor_bases, block_bases=[], alignment=16
    )
    qhi_async_layout: gl.constexpr = DistributedLinearLayout(
        reg_bases=[[0, 1], [0, 2], [0, 4]],
        lane_bases=[[0, 8], [0, 16], [1, 0], [2, 0], [4, 0], [8, 0]],
        warp_bases=[[0, 32], [16, 0]],
        block_bases=[],
        shape=[BLOCK_M, QK_HI],
    )
    # The first eight rows of a dead [M32,D64] BF16 Q-high slot stage LSE.
    stats_smem_layout: gl.constexpr = SharedLinearLayout(
        offset_bases=[[0, 1], [0, 2], [0, 4], [0, 8], [0, 16], [1, 0], [2, 0], [4, 0], [8, 0], [16, 0]],
        block_bases=[],
        alignment=4,
    )
    stats_async_layout: gl.constexpr = DistributedLinearLayout(
        reg_bases=[],
        lane_bases=[[0, 1], [0, 2], [0, 4], [0, 8], [0, 16], [1, 0]],
        warp_bases=[[2, 0], [4, 0]],
        block_bases=[],
        shape=[8, 32],
    )
    # Fold the M8 stripe with N4 in the physical basis.  This is a bijective,
    # capacity-neutral bank rotation for the aliased dS handoff; it removes the
    # transpose-read replay without the storage growth of padded LDS.
    ds0_offset_bases: gl.constexpr = [
        [0, 1],
        [0, 2],
        [1, 0],
        [2, 0],
        [4, 0],
        [8, 0],
        [0, 4],
        [4, 8],
        [0, 16],
        [16, 0],
        [32, 0],
        [64, 0],
    ]
    ds0_smem_layout: gl.constexpr = SharedLinearLayout(
        offset_bases=ds0_offset_bases, block_bases=[], alignment=16
    )
    ds1_offset_bases: gl.constexpr = [
        [0, 1],
        [0, 2],
        [1, 0],
        [2, 0],
        [4, 0],
        [8, 0],
        [0, 4],
        [4, 8],
        [0, 16],
        [16, 0],
        [32, 0],
    ]
    ds1_smem_layout: gl.constexpr = SharedLinearLayout(
        offset_bases=ds1_offset_bases, block_bases=[], alignment=16
    )

    q_base = Q + off_z * stride_qz + off_h_q * stride_qh
    k_base = K + off_z * stride_kz + off_h_k * stride_kh
    v_base = V + off_z * stride_vz + off_h_k * stride_vh
    do_base = DO + off_z * stride_doz + off_h_q * stride_doh
    lse_base = LSE + off_z * stride_lz + off_h_q * stride_lh
    de_base = Delta + off_z * stride_dez + off_h_q * stride_deh
    dqacc_base = DQ_ACC + off_z * stride_az + off_h_q * stride_ah
    k_row = stride_kn
    k_col = stride_kk
    v_row = stride_vn
    v_col = stride_vk
    dk_row = stride_dkn
    dk_col = stride_dkk
    dv_row = stride_dvn
    dv_col = stride_dvk

    k_lo_raw_smem = gl.allocate_shared_memory(K.dtype.element_ty, [BLOCK_N, DH // 8, 8], k_lo_raw_smem_layout)
    k_lo_smem = k_lo_raw_smem.reinterpret(
        dtype=K.dtype.element_ty, shape=[BLOCK_N, DH], layout=k_lo_smem_layout
    )
    k_hi_raw_smem = gl.allocate_shared_memory(
        K.dtype.element_ty, [BLOCK_N, QK_HI // 8, 8], k_hi_raw_smem_layout
    )
    k_hi_smem = k_hi_raw_smem.reinterpret(
        dtype=K.dtype.element_ty, shape=[BLOCK_N, QK_HI], layout=k_hi_smem_layout
    )
    v_lo_raw_smem = gl.allocate_shared_memory(V.dtype.element_ty, [BLOCK_N, DH // 8, 8], k_lo_raw_smem_layout)
    v_lo_smem = v_lo_raw_smem.reinterpret(
        dtype=V.dtype.element_ty, shape=[BLOCK_N, DH], layout=k_lo_smem_layout
    )
    k1_lo_raw_smem = gl.allocate_shared_memory(
        K.dtype.element_ty, [TAIL_N, DH // 8, 8], k1_lo_raw_smem_layout
    )
    k1_lo_smem = k1_lo_raw_smem.reinterpret(
        dtype=K.dtype.element_ty, shape=[TAIL_N, DH], layout=k1_lo_smem_layout
    )
    if TAIL_REGS:
        # Dead placeholders keep the helper signature common; the full
        # specialization never reads them.
        k1_hi_smem = k1_lo_smem.slice(0, QK_HI, dim=1)
        v1_lo_smem = k1_lo_smem
    else:
        k1_hi_raw_smem = gl.allocate_shared_memory(
            K.dtype.element_ty, [TAIL_N, QK_HI // 8, 8], k1_hi_raw_smem_layout
        )
        k1_hi_smem = k1_hi_raw_smem.reinterpret(
            dtype=K.dtype.element_ty, shape=[TAIL_N, QK_HI], layout=k1_hi_smem_layout
        )
        v1_lo_raw_smem = gl.allocate_shared_memory(
            V.dtype.element_ty, [TAIL_N, DH // 8, 8], k1_lo_raw_smem_layout
        )
        v1_lo_smem = v1_lo_raw_smem.reinterpret(
            dtype=V.dtype.element_ty, shape=[TAIL_N, DH], layout=k1_lo_smem_layout
        )
    q_lo_load_smem = gl.allocate_shared_memory(Q.dtype.element_ty, [2, BLOCK_M, DH], q_load_smem_layout)
    q_lo_smem = q_lo_load_smem.reinterpret(shape=[2, BLOCK_M, DH], layout=q_xor_smem_layout)
    q_hi_load_smem = gl.allocate_shared_memory(Q.dtype.element_ty, [2, BLOCK_M, QK_HI], qhi_load_smem_layout)
    q_hi_smem = q_hi_load_smem.reinterpret(shape=[2, BLOCK_M, QK_HI], layout=qhi_xor_smem_layout)
    do_lo_load_smem = gl.allocate_shared_memory(DO.dtype.element_ty, [2, BLOCK_M, DH], q_load_smem_layout)
    do_lo_smem = do_lo_load_smem.reinterpret(shape=[2, BLOCK_M, DH], layout=q_xor_smem_layout)
    if TAIL_REGS:
        ds0_pipe_smem = gl.allocate_shared_memory(Q.dtype.element_ty, [2, BLOCK_N, BLOCK_M], ds0_smem_layout)
        ds1_pipe_smem = gl.allocate_shared_memory(Q.dtype.element_ty, [2, TAIL_N, BLOCK_M], ds1_smem_layout)
    else:
        # These arguments are compiled out in the causal specialization.
        ds0_pipe_smem = q_lo_smem
        ds1_pipe_smem = do_lo_smem

    # The causal schedule gives one CTA a symmetric pair of K192
    # tiles. The low tile has a long causal M loop and the high tile a short
    # one, so their sum is balanced across CTAs. On Q32-aligned inputs, run the
    # short tile first: it staggers when CTAs enter the long, heavily
    # overlapping dQ-atomic phase. Partial Q32 tails retain low-first order and
    # its established handoff. Accumulators are created, consumed, and stored
    # within each pass; the two output tiles never alias.
    NUM_KV_TILES: gl.constexpr = (MAX_SEQLENS_K + KV_TILE - 1) // KV_TILE
    TILE_PASSES: gl.constexpr = 2 if PAIR_CAUSAL else 1
    HIGH_TILE_FIRST: gl.constexpr = PAIR_CAUSAL and MAX_SEQLENS_Q % BLOCK_M == 0
    HAS_CENTER_OWNER: gl.constexpr = PAIR_CAUSAL and NUM_KV_TILES % 2 == 1
    # Paired causal owners issue the first Q/dO stage together with the K/V
    # copies, so the pass prologue pays one memory round trip instead of two.
    EARLY_Q_STAGE: gl.constexpr = PAIR_CAUSAL and MAX_SEQLENS_Q % BLOCK_M == 0
    # Paired causal owners start the next pass's K/V fill and first Q/dO stage
    # before the current pass's dK/dV stores, so the fill latency overlaps the
    # epilogue.  Pass zero is issued before the loop.
    PREFETCH_PASS: gl.constexpr = EARLY_Q_STAGE and not TAIL_REGS
    if PASS_TABLE_6:
        # Six causal K192 tiles as two owners per head: tiles {2, 0} (32+20
        # Q32 steps) and {5, 4, 3, 1} (2+8+14+26 steps).  Two owners per
        # (b, h) turn a 4.5-round grid into exactly three device rounds.
        gl.static_assert(PAIR_CAUSAL and NUM_KV_TILES == 6 and PREFETCH_PASS)
        n_passes = gl.where(pid_n == 0, 2, 4)
    else:
        n_passes = TILE_PASSES
    if PREFETCH_PASS:
        if PASS_TABLE_6:
            pre_tile_id = _two_owner_tile(pid_n, 0)
        elif HIGH_TILE_FIRST:
            pre_tile_id = NUM_KV_TILES - 1 - pid_n
        else:
            pre_tile_id = pid_n
        pre_k1_lo, pre_v1_lo, pre_k1_hi = _k192_causal_pass_issue(
            pre_tile_id * KV_TILE,
            k_base,
            v_base,
            q_base,
            do_base,
            k_row,
            k_col,
            v_row,
            v_col,
            stride_qm,
            stride_dom,
            k_lo_raw_smem,
            k_hi_raw_smem,
            v_lo_raw_smem,
            q_lo_load_smem,
            q_hi_load_smem,
            do_lo_load_smem,
            k_lo_raw_async_layout,
            k_hi_raw_async_layout,
            k1_lo_raw_layout,
            k1_hi_raw_layout,
            q_async_layout,
            qhi_async_layout,
            BLOCK_N,
            TAIL_N,
            DH,
            QK_HI,
            BLOCK_M,
            MAX_SEQLENS_Q,
            MAX_SEQLENS_K,
            EARLY_Q_STAGE,
        )
    for tile_pass in range(n_passes):
        if PASS_TABLE_6:
            tile_id = _two_owner_tile(pid_n, tile_pass)
        elif tile_pass == 0:
            if HIGH_TILE_FIRST:
                tile_id = NUM_KV_TILES - 1 - pid_n
            else:
                tile_id = pid_n
        else:
            if HIGH_TILE_FIRST:
                tile_id = pid_n
            else:
                tile_id = NUM_KV_TILES - 1 - pid_n
            if HAS_CENTER_OWNER:
                # The final owner already processed the unpaired center tile
                # in pass zero.  Redirect its second pass to a fully masked
                # tile so every real K row is accumulated and stored once.
                tile_id = gl.where(2 * pid_n + 1 == NUM_KV_TILES, NUM_KV_TILES, tile_id)
        n0 = tile_id * KV_TILE
        n1 = n0 + BLOCK_N
        if PREFETCH_PASS:
            # The previous pass (or the pre-loop issue) already started this
            # tile's copies; publish its N64 fragment now.
            k1_lo_raw_smem.store(pre_k1_lo)
            v1_lo_raw_smem.store(pre_v1_lo)
            k1_hi_raw_smem.store(pre_k1_hi)
            v1_lo_reg = gl.zeros([TAIL_N, DH], dtype=V.dtype.element_ty, layout=v_op0_nm)
            k1_hi_score_reg = gl.zeros([TAIL_N, QK_HI], dtype=K.dtype.element_ty, layout=k_op0_nm)
            k1_hi_dq_reg = gl.zeros([TAIL_N, QK_HI], dtype=K.dtype.element_ty, layout=dq16_k_op1_md)
        else:
            if tile_pass != 0:
                # No wave may overwrite the shared K/V or Q/dO aliases until all
                # waves have finished consuming the first tile.
                gl.barrier()

            # Masked DMA does not define masked-out LDS elements. A partial N tile needs
            # explicit zeros in every K/V buffer before its masked overwrite.
            if (n0 + BLOCK_N) > MAX_SEQLENS_K:
                # Zero through the physical raw views used by the direct-to-LDS
                # copies. All values are identical, so this preserves the logical
                # contents while avoiding replay in the rotated dot-product views.
                k_lo_raw_smem.store(
                    gl.zeros([BLOCK_N, DH // 8, 8], dtype=K.dtype.element_ty, layout=k_lo_raw_async_layout)
                )
                k_hi_raw_smem.store(
                    gl.zeros([BLOCK_N, QK_HI // 8, 8], dtype=K.dtype.element_ty, layout=k_hi_raw_async_layout)
                )
                v_lo_raw_smem.store(
                    gl.zeros([BLOCK_N, DH // 8, 8], dtype=V.dtype.element_ty, layout=k_lo_raw_async_layout)
                )
            n1 = n0 + BLOCK_N
            gl.barrier()
            k_raw_nd_layout: gl.constexpr = gl.SliceLayout(dim=2, parent=k_lo_raw_async_layout)
            k_raw_nv_layout: gl.constexpr = gl.SliceLayout(dim=1, parent=k_lo_raw_async_layout)
            k_raw_n_layout: gl.constexpr = gl.SliceLayout(dim=1, parent=k_raw_nd_layout)
            k_raw_dg_layout: gl.constexpr = gl.SliceLayout(dim=0, parent=k_raw_nd_layout)
            k_raw_v_layout: gl.constexpr = gl.SliceLayout(dim=0, parent=k_raw_nv_layout)
            k_raw_n = gl.arange(0, BLOCK_N, layout=k_raw_n_layout)
            k_raw_dg = gl.arange(0, DH // 8, layout=k_raw_dg_layout)
            k_raw_v = gl.arange(0, 8, layout=k_raw_v_layout)
            k_phys = k_raw_n[:, None, None] * DH + k_raw_dg[None, :, None] * 8
            k_d_base = (
                (k_phys & 0x8) | (((k_phys >> 9) & 0x3) << 4) | ((((k_phys >> 4) ^ (k_phys >> 8)) & 0x1) << 6)
            )
            k_n = ((k_phys >> 5) & 0x7) | (((k_phys >> 8) & 0x1) << 3) | (((k_phys >> 11) & 0x7) << 4)
            k_offsets_base = (n0 + k_n) * k_row + k_d_base * k_col
            k_offsets = k_offsets_base + k_raw_v[None, None, :] * k_col
            k_offsets = gl.multiple_of(k_offsets, [1, 1, 8])
            k_offsets = gl.max_contiguous(k_offsets, [1, 1, 8])
            cdna4_async.buffer_load_to_shared(
                k_lo_raw_smem, k_base, k_offsets, mask=(n0 + k_n) < MAX_SEQLENS_K, other=0.0
            )
            cdna4_async.commit_group()

            hi_raw_nd_layout: gl.constexpr = gl.SliceLayout(dim=2, parent=k_hi_raw_async_layout)
            hi_raw_nv_layout: gl.constexpr = gl.SliceLayout(dim=1, parent=k_hi_raw_async_layout)
            hi_raw_n_layout: gl.constexpr = gl.SliceLayout(dim=1, parent=hi_raw_nd_layout)
            hi_raw_dg_layout: gl.constexpr = gl.SliceLayout(dim=0, parent=hi_raw_nd_layout)
            hi_raw_v_layout: gl.constexpr = gl.SliceLayout(dim=0, parent=hi_raw_nv_layout)
            hi_raw_n = gl.arange(0, BLOCK_N, layout=hi_raw_n_layout)
            hi_raw_dg = gl.arange(0, QK_HI // 8, layout=hi_raw_dg_layout)
            hi_raw_v = gl.arange(0, 8, layout=hi_raw_v_layout)
            hi_phys = hi_raw_n[:, None, None] * QK_HI + hi_raw_dg[None, :, None] * 8
            hi_d_base = (
                (hi_phys & 0x8)
                | (((hi_phys >> 9) & 0x1) << 4)
                | ((((hi_phys >> 4) ^ (hi_phys >> 8)) & 0x1) << 5)
            )
            hi_n = ((hi_phys >> 5) & 0x7) | (((hi_phys >> 8) & 0x1) << 3) | (((hi_phys >> 10) & 0x7) << 4)
            hi_offsets_base = (n0 + hi_n) * k_row + hi_d_base * k_col
            hi_offsets = hi_offsets_base + hi_raw_v[None, None, :] * k_col
            hi_offsets = gl.multiple_of(hi_offsets, [1, 1, 8])
            hi_offsets = gl.max_contiguous(hi_offsets, [1, 1, 8])
            cdna4_async.buffer_load_to_shared(
                k_hi_raw_smem, k_base + DH * k_col, hi_offsets, mask=(n0 + hi_n) < MAX_SEQLENS_K, other=0.0
            )
            cdna4_async.commit_group()
            v_offsets_base = (n0 + k_n) * v_row + k_d_base * v_col
            v_offsets = v_offsets_base + k_raw_v[None, None, :] * v_col
            v_offsets = gl.multiple_of(v_offsets, [1, 1, 8])
            v_offsets = gl.max_contiguous(v_offsets, [1, 1, 8])
            cdna4_async.buffer_load_to_shared(
                v_lo_raw_smem, v_base, v_offsets, mask=(n0 + k_n) < MAX_SEQLENS_K, other=0.0
            )
            cdna4_async.commit_group()
            if EARLY_Q_STAGE:
                early_shift: gl.constexpr = MAX_SEQLENS_K - MAX_SEQLENS_Q
                early_m_blk = gl.maximum((n0 - early_shift) // BLOCK_M, 0)
                if early_m_blk < MAX_SEQLENS_Q // BLOCK_M:
                    early_m0 = early_m_blk * BLOCK_M
                    _k192_issue_d192_q32_xor_async(
                        q_lo_load_smem.index(0),
                        q_base,
                        early_m0,
                        stride_qm,
                        1,
                        MAX_SEQLENS_Q,
                        BLOCK_M,
                        DH,
                        q_async_layout,
                        False,
                    )
                    _k192_issue_d192_q32_xor_async(
                        q_hi_load_smem.index(0),
                        q_base + DH,
                        early_m0,
                        stride_qm,
                        1,
                        MAX_SEQLENS_Q,
                        BLOCK_M,
                        QK_HI,
                        qhi_async_layout,
                        True,
                    )
                    _k192_issue_d192_q32_xor_async(
                        do_lo_load_smem.index(0),
                        do_base,
                        early_m0,
                        stride_dom,
                        1,
                        MAX_SEQLENS_Q,
                        BLOCK_M,
                        DH,
                        q_async_layout,
                    )
            # The CDNA4 direct-to-LDS lowering currently only accepts the primary N128
            # ownership.  This secondary fragment is loaded once per CTA, so a regular
            # masked vector load/store is both legal for the N64 layout and off the hot
            # M loop.
            k1_raw_nd_layout: gl.constexpr = gl.SliceLayout(dim=2, parent=k1_lo_raw_layout)
            k1_raw_nv_layout: gl.constexpr = gl.SliceLayout(dim=1, parent=k1_lo_raw_layout)
            k1_raw_n_layout: gl.constexpr = gl.SliceLayout(dim=1, parent=k1_raw_nd_layout)
            k1_raw_dg_layout: gl.constexpr = gl.SliceLayout(dim=0, parent=k1_raw_nd_layout)
            k1_raw_v_layout: gl.constexpr = gl.SliceLayout(dim=0, parent=k1_raw_nv_layout)
            k1_raw_n = gl.arange(0, TAIL_N, layout=k1_raw_n_layout)
            k1_raw_dg = gl.arange(0, DH // 8, layout=k1_raw_dg_layout)
            k1_raw_v = gl.arange(0, 8, layout=k1_raw_v_layout)
            k1_phys = k1_raw_n[:, None, None] * DH + k1_raw_dg[None, :, None] * 8
            k1_d_base = (
                (k1_phys & 0x8)
                | (((k1_phys >> 9) & 0x3) << 4)
                | ((((k1_phys >> 4) ^ (k1_phys >> 8)) & 0x1) << 6)
            )
            k1_n = ((k1_phys >> 5) & 0x7) | (((k1_phys >> 8) & 0x1) << 3) | (((k1_phys >> 11) & 0x3) << 4)
            k1_offsets = (n1 + k1_n) * k_row + (k1_d_base + k1_raw_v[None, None, :]) * k_col
            k1_offsets = gl.multiple_of(k1_offsets, [1, 1, 8])
            k1_offsets = gl.max_contiguous(k1_offsets, [1, 1, 8])
            k1_lo_vals = gl.load(k_base + k1_offsets, mask=(n1 + k1_n) < MAX_SEQLENS_K, other=0.0)
            if TAIL_REGS:
                k1_lo_raw_smem.store(k1_lo_vals)

            if TAIL_REGS:
                v1_n_layout: gl.constexpr = gl.SliceLayout(dim=1, parent=v_op0_nm)
                v1_d_layout: gl.constexpr = gl.SliceLayout(dim=0, parent=v_op0_nm)
                v1_n = n1 + gl.arange(0, TAIL_N, layout=v1_n_layout)
                v1_d = gl.arange(0, DH, layout=v1_d_layout)
                v1_lo_reg = gl.load(
                    v_base + v1_n[:, None] * v_row + v1_d[None, :] * v_col,
                    mask=v1_n[:, None] < MAX_SEQLENS_K,
                    other=0.0,
                )

                k1h_n_layout: gl.constexpr = gl.SliceLayout(dim=1, parent=k_op0_nm)
                k1h_d_layout: gl.constexpr = gl.SliceLayout(dim=0, parent=k_op0_nm)
                k1h_n = n1 + gl.arange(0, TAIL_N, layout=k1h_n_layout)
                k1h_d = gl.arange(0, QK_HI, layout=k1h_d_layout)
                k1_hi_score_reg = gl.load(
                    k_base + k1h_n[:, None] * k_row + (DH + k1h_d[None, :]) * k_col,
                    mask=k1h_n[:, None] < MAX_SEQLENS_K,
                    other=0.0,
                )

                k1dq_n_layout: gl.constexpr = gl.SliceLayout(dim=1, parent=dq16_k_op1_md)
                k1dq_d_layout: gl.constexpr = gl.SliceLayout(dim=0, parent=dq16_k_op1_md)
                k1dq_n = n1 + gl.arange(0, TAIL_N, layout=k1dq_n_layout)
                k1dq_d = gl.arange(0, QK_HI, layout=k1dq_d_layout)
                k1_hi_dq_reg = gl.load(
                    k_base + k1dq_n[:, None] * k_row + (DH + k1dq_d[None, :]) * k_col,
                    mask=k1dq_n[:, None] < MAX_SEQLENS_K,
                    other=0.0,
                )
            else:
                v1_offsets = (n1 + k1_n) * v_row + (k1_d_base + k1_raw_v[None, None, :]) * v_col
                v1_offsets = gl.multiple_of(v1_offsets, [1, 1, 8])
                v1_offsets = gl.max_contiguous(v1_offsets, [1, 1, 8])
                v1_lo_vals = gl.load(v_base + v1_offsets, mask=(n1 + k1_n) < MAX_SEQLENS_K, other=0.0)
                k1h_raw_nd_layout: gl.constexpr = gl.SliceLayout(dim=2, parent=k1_hi_raw_layout)
                k1h_raw_nv_layout: gl.constexpr = gl.SliceLayout(dim=1, parent=k1_hi_raw_layout)
                k1h_raw_n_layout: gl.constexpr = gl.SliceLayout(dim=1, parent=k1h_raw_nd_layout)
                k1h_raw_dg_layout: gl.constexpr = gl.SliceLayout(dim=0, parent=k1h_raw_nd_layout)
                k1h_raw_v_layout: gl.constexpr = gl.SliceLayout(dim=0, parent=k1h_raw_nv_layout)
                k1h_raw_n = gl.arange(0, TAIL_N, layout=k1h_raw_n_layout)
                k1h_raw_dg = gl.arange(0, QK_HI // 8, layout=k1h_raw_dg_layout)
                k1h_raw_v = gl.arange(0, 8, layout=k1h_raw_v_layout)
                k1h_phys = k1h_raw_n[:, None, None] * QK_HI + k1h_raw_dg[None, :, None] * 8
                k1h_d_base = (
                    (k1h_phys & 0x8)
                    | (((k1h_phys >> 9) & 0x1) << 4)
                    | ((((k1h_phys >> 4) ^ (k1h_phys >> 8)) & 0x1) << 5)
                )
                k1h_n = (
                    ((k1h_phys >> 5) & 0x7) | (((k1h_phys >> 8) & 0x1) << 3) | (((k1h_phys >> 10) & 0x3) << 4)
                )
                k1h_offsets = (n1 + k1h_n) * k_row + (k1h_d_base + k1h_raw_v[None, None, :]) * k_col
                k1h_offsets = gl.multiple_of(k1h_offsets, [1, 1, 8])
                k1h_offsets = gl.max_contiguous(k1h_offsets, [1, 1, 8])
                k1h_vals = gl.load(
                    k_base + DH * k_col + k1h_offsets, mask=(n1 + k1h_n) < MAX_SEQLENS_K, other=0.0
                )
                # Issue all three N64 loads before the first store waits, so
                # their latencies (and the K/V copies ahead of them) overlap.
                k1_lo_raw_smem.store(k1_lo_vals)
                v1_lo_raw_smem.store(v1_lo_vals)
                k1_hi_raw_smem.store(k1h_vals)
                v1_lo_reg = gl.zeros([TAIL_N, DH], dtype=V.dtype.element_ty, layout=v_op0_nm)
                k1_hi_score_reg = gl.zeros([TAIL_N, QK_HI], dtype=K.dtype.element_ty, layout=k_op0_nm)
                k1_hi_dq_reg = gl.zeros([TAIL_N, QK_HI], dtype=K.dtype.element_ty, layout=dq16_k_op1_md)
        cdna4_async.wait_group(0)
        if RETAIN_K1_LO_SCORE:
            k1_lo_score_reg = cdna4_async.load_shared_relaxed(k1_lo_smem, k_op0_nm)
        else:
            k1_lo_score_reg = gl.zeros([TAIL_N, DH], dtype=K.dtype.element_ty, layout=k_op0_nm)
        dk_lo = gl.zeros([BLOCK_N, DH], dtype=gl.float32, layout=mma_dk_nd)
        dk_hi = gl.zeros([BLOCK_N, QK_HI], dtype=gl.float32, layout=mma_dk_nd)
        dv_lo = gl.zeros([BLOCK_N, DH], dtype=gl.float32, layout=mma_dv_nd)
        dk1_lo = gl.zeros([TAIL_N, DH], dtype=gl.float32, layout=mma_dk_nd1)
        dk1_hi = gl.zeros([TAIL_N, QK_HI], dtype=gl.float32, layout=mma_dk_nd1)
        dv1_lo = gl.zeros([TAIL_N, DH], dtype=gl.float32, layout=mma_dv_nd1)
        total_m_blocks: gl.constexpr = MAX_SEQLENS_Q // BLOCK_M
        HAS_TAIL: gl.constexpr = MAX_SEQLENS_Q % BLOCK_M != 0
        # Alternate Q64 chunks between two split owners, then rotate each
        # adjacent K192-owner pair by one chunk.  Two owners retain Q/dO cache
        # locality while the six owners no longer publish dQ atomics to the
        # same rows at once.  The runtime enables this only for the single-plane
        # exact-half FP16 topology; all other routes compile this branch out.
        split_start_m_blk = 0
        full_m_blocks: gl.constexpr = total_m_blocks
        PIPE_INPUTS: gl.constexpr = not HAS_TAIL
        Qdt: gl.constexpr = Q.dtype.element_ty
        DOdt: gl.constexpr = DO.dtype.element_ty
        if IS_CAUSAL:
            causal_shift: gl.constexpr = MAX_SEQLENS_K - MAX_SEQLENS_Q
            start_m_blk = gl.maximum((n0 - causal_shift) // BLOCK_M, 0)
        else:
            start_m_blk = split_start_m_blk

        # Two-stage Q/dO ping-pong.  The N32-tail full path also aliases the
        # otherwise-dead Q-high slot as an FP32 LSE/Delta stage.  The two stats
        # occupy disjoint unmasked row groups in that alias once the M loop is
        # long enough to amortize its extra handoff.
        first_physical_m_blk = start_m_blk
        first_m0 = first_physical_m_blk * BLOCK_M
        pipe_lse_m = gl.zeros([BLOCK_M], dtype=gl.float32, layout=nm_col)
        pipe_de_m = gl.zeros([BLOCK_M], dtype=gl.float32, layout=nm_col)
        if start_m_blk < full_m_blocks:
            if not EARLY_Q_STAGE:
                _k192_issue_d192_q32_xor_async(
                    q_lo_load_smem.index(0),
                    q_base,
                    first_m0,
                    stride_qm,
                    1,
                    MAX_SEQLENS_Q,
                    BLOCK_M,
                    DH,
                    q_async_layout,
                    False,
                )
                _k192_issue_d192_q32_xor_async(
                    q_hi_load_smem.index(0),
                    q_base + DH,
                    first_m0,
                    stride_qm,
                    1,
                    MAX_SEQLENS_Q,
                    BLOCK_M,
                    QK_HI,
                    qhi_async_layout,
                    True,
                )
                _k192_issue_d192_q32_xor_async(
                    do_lo_load_smem.index(0),
                    do_base,
                    first_m0,
                    stride_dom,
                    1,
                    MAX_SEQLENS_Q,
                    BLOCK_M,
                    DH,
                    q_async_layout,
                )
            if PIPE_INPUTS:
                if not IS_CAUSAL:
                    first_offs_m = first_m0 + gl.arange(0, BLOCK_M, layout=nm_col)
                    first_keep = first_offs_m < MAX_SEQLENS_Q
                    pipe_lse_m = gl.load(lse_base + first_offs_m * stride_lm, mask=first_keep, other=0.0)
                    pipe_de_m = gl.load(de_base + first_offs_m * stride_dem, mask=first_keep, other=0.0)
                cdna4_async.wait_group(0)

        hot_end = full_m_blocks if HAS_TAIL else full_m_blocks - 1
        # Causal owners run the diagonal steps (runtime tail/mask guards)
        # and the steady steps past the diagonal as separate loops, so the
        # steady body is branch-free like the full owner's.
        CAUSAL_PHASES: gl.constexpr = IS_CAUSAL and (not HAS_TAIL)
        if CAUSAL_PHASES:
            steady_m_blk = gl.minimum(
                gl.maximum((n0 + 191 - causal_shift + BLOCK_M - 1) // BLOCK_M, start_m_blk), hot_end
            )
        else:
            steady_m_blk = hot_end
        for loop_phase in gl.static_range(2 if CAUSAL_PHASES else 1):
            if loop_phase == 0:
                phase_lo = start_m_blk
                phase_hi = steady_m_blk
            else:
                phase_lo = steady_m_blk
                phase_hi = hot_end
            for loop_m_blk in range(phase_lo, phase_hi):
                m_blk = loop_m_blk
                next_m_blk = loop_m_blk + 1
                l_idx = (loop_m_blk - start_m_blk) % 2
                g_idx = 1 - l_idx
                next_m0 = next_m_blk * BLOCK_M
                if HAS_TAIL:
                    if m_blk == full_m_blocks - 1:
                        q_lo_load_smem.index(g_idx).store(
                            gl.zeros([BLOCK_M, DH], dtype=Qdt, layout=q_async_layout)
                        )
                        q_hi_load_smem.index(g_idx).store(
                            gl.zeros([BLOCK_M, QK_HI], dtype=Qdt, layout=qhi_async_layout)
                        )
                        do_lo_load_smem.index(g_idx).store(
                            gl.zeros([BLOCK_M, DH], dtype=DOdt, layout=q_async_layout)
                        )
                        gl.barrier()
                if not PIPE_INPUTS:
                    _k192_issue_d192_q32_xor_async(
                        q_lo_load_smem.index(g_idx),
                        q_base,
                        next_m0,
                        stride_qm,
                        1,
                        MAX_SEQLENS_Q,
                        BLOCK_M,
                        DH,
                        q_async_layout,
                        False,
                    )
                    _k192_issue_d192_q32_xor_async(
                        q_hi_load_smem.index(g_idx),
                        q_base + DH,
                        next_m0,
                        stride_qm,
                        1,
                        MAX_SEQLENS_Q,
                        BLOCK_M,
                        QK_HI,
                        qhi_async_layout,
                        True,
                    )
                    cdna4_async.wait_group(1)
                (dk_lo, dk_hi, dv_lo, dk1_lo, dk1_hi, dv1_lo, pipe_lse_m, pipe_de_m) = _dkdv_fused_192_iter(
                    m_blk,
                    off_h_q,
                    n0,
                    qk_scale,
                    q_base,
                    do_base,
                    lse_base,
                    de_base,
                    dqacc_base,
                    stride_qm,
                    1,
                    stride_dom,
                    1,
                    stride_lm,
                    stride_dem,
                    stride_am,
                    1,
                    k_lo_smem,
                    k_hi_smem,
                    v_lo_smem,
                    k1_lo_smem,
                    k1_hi_smem,
                    v1_lo_smem,
                    v1_lo_reg,
                    k1_lo_score_reg,
                    k1_hi_score_reg,
                    k1_hi_dq_reg,
                    ds0_pipe_smem.index(l_idx),
                    ds1_pipe_smem.index(l_idx),
                    q_lo_smem.index(l_idx),
                    q_hi_smem.index(l_idx),
                    do_lo_smem.index(l_idx),
                    q_hi_load_smem.index(g_idx),
                    q_lo_load_smem.index(g_idx),
                    q_hi_load_smem.index(g_idx),
                    do_lo_load_smem.index(g_idx),
                    next_m0,
                    pipe_lse_m,
                    pipe_de_m,
                    dk_lo,
                    dk_hi,
                    dv_lo,
                    dk1_lo,
                    dk1_hi,
                    dv1_lo,
                    k_op0_nm,
                    qt_op1_nm,
                    v_op0_nm,
                    dot_op1_nm,
                    pt_op0_nd,
                    do_op1_nd,
                    dst_op0_nd,
                    q_op1_nd,
                    pt_op0_nd1,
                    do_op1_nd1,
                    dst_op0_nd1,
                    q_op1_nd1,
                    dq16_ds_op0_md,
                    dq16_k_op1_md,
                    dq16_mma_md,
                    dq16_m,
                    dq16_d,
                    mma_nm,
                    nm_row,
                    nm_col,
                    q_async_layout,
                    qhi_async_layout,
                    ds0_smem_layout,
                    ds1_smem_layout,
                    stats_async_layout,
                    stats_smem_layout,
                    m_blk != start_m_blk,
                    SM_SCALE,
                    DH,
                    MAX_SEQLENS_Q,
                    MAX_SEQLENS_K,
                    IS_CAUSAL,
                    BLOCK_M,
                    Qdt,
                    DOdt,
                    True,
                    PIPE_INPUTS,
                    False,
                    STAGE_DK_UPDATES,
                    USE_MFMA32_DK,
                    TAIL_REGS,
                    RETAIN_K1_LO_SCORE,
                    SPLIT_INPUT_WAIT,
                    OVERLAP_DQ_ATOMIC,
                    STAGGER_SECOND_DQ_ATOMIC,
                    SLICE_DP_PAIR_D32,
                    K192_ACC_AGPR,
                    K192_SCORE_FIRST,
                    CAUSAL_STEADY=loop_phase == 1,
                )

        if not HAS_TAIL:
            if start_m_blk < full_m_blocks:
                last_loop_m_blk = full_m_blocks - 1
                last_m_blk = last_loop_m_blk
                l_idx = (last_loop_m_blk - start_m_blk) % 2
                stats_idx = 1 - l_idx
                if not PIPE_INPUTS:
                    cdna4_async.wait_group(0)
                (dk_lo, dk_hi, dv_lo, dk1_lo, dk1_hi, dv1_lo, pipe_lse_m, pipe_de_m) = _dkdv_fused_192_iter(
                    last_m_blk,
                    off_h_q,
                    n0,
                    qk_scale,
                    q_base,
                    do_base,
                    lse_base,
                    de_base,
                    dqacc_base,
                    stride_qm,
                    1,
                    stride_dom,
                    1,
                    stride_lm,
                    stride_dem,
                    stride_am,
                    1,
                    k_lo_smem,
                    k_hi_smem,
                    v_lo_smem,
                    k1_lo_smem,
                    k1_hi_smem,
                    v1_lo_smem,
                    v1_lo_reg,
                    k1_lo_score_reg,
                    k1_hi_score_reg,
                    k1_hi_dq_reg,
                    ds0_pipe_smem.index(l_idx),
                    ds1_pipe_smem.index(l_idx),
                    q_lo_smem.index(l_idx),
                    q_hi_smem.index(l_idx),
                    do_lo_smem.index(l_idx),
                    q_hi_load_smem.index(stats_idx),
                    q_lo_smem.index(l_idx),
                    q_hi_smem.index(l_idx),
                    do_lo_smem.index(l_idx),
                    last_m_blk * BLOCK_M,
                    pipe_lse_m,
                    pipe_de_m,
                    dk_lo,
                    dk_hi,
                    dv_lo,
                    dk1_lo,
                    dk1_hi,
                    dv1_lo,
                    k_op0_nm,
                    qt_op1_nm,
                    v_op0_nm,
                    dot_op1_nm,
                    pt_op0_nd,
                    do_op1_nd,
                    dst_op0_nd,
                    q_op1_nd,
                    pt_op0_nd1,
                    do_op1_nd1,
                    dst_op0_nd1,
                    q_op1_nd1,
                    dq16_ds_op0_md,
                    dq16_k_op1_md,
                    dq16_mma_md,
                    dq16_m,
                    dq16_d,
                    mma_nm,
                    nm_row,
                    nm_col,
                    q_async_layout,
                    qhi_async_layout,
                    ds0_smem_layout,
                    ds1_smem_layout,
                    stats_async_layout,
                    stats_smem_layout,
                    False,
                    SM_SCALE,
                    DH,
                    MAX_SEQLENS_Q,
                    MAX_SEQLENS_K,
                    IS_CAUSAL,
                    BLOCK_M,
                    Qdt,
                    DOdt,
                    False,
                    PIPE_INPUTS,
                    False,
                    STAGE_DK_UPDATES,
                    USE_MFMA32_DK,
                    TAIL_REGS,
                    RETAIN_K1_LO_SCORE,
                    SPLIT_INPUT_WAIT,
                    OVERLAP_DQ_ATOMIC,
                    STAGGER_SECOND_DQ_ATOMIC,
                    SLICE_DP_PAIR_D32,
                    K192_ACC_AGPR,
                    K192_SCORE_FIRST,
                )
        else:
            tail_m0: gl.constexpr = full_m_blocks * BLOCK_M
            t_idx = (full_m_blocks - start_m_blk) % 2
            if full_m_blocks == start_m_blk:
                q_lo_load_smem.index(0).store(gl.zeros([BLOCK_M, DH], dtype=Qdt, layout=q_async_layout))
                q_hi_load_smem.index(0).store(gl.zeros([BLOCK_M, QK_HI], dtype=Qdt, layout=qhi_async_layout))
                do_lo_load_smem.index(0).store(gl.zeros([BLOCK_M, DH], dtype=DOdt, layout=q_async_layout))
                gl.barrier()
                _k192_issue_d192_q32_xor_async(
                    q_lo_load_smem.index(0),
                    q_base,
                    tail_m0,
                    stride_qm,
                    1,
                    MAX_SEQLENS_Q,
                    BLOCK_M,
                    DH,
                    q_async_layout,
                    False,
                )
                _k192_issue_d192_q32_xor_async(
                    q_hi_load_smem.index(0),
                    q_base + DH,
                    tail_m0,
                    stride_qm,
                    1,
                    MAX_SEQLENS_Q,
                    BLOCK_M,
                    QK_HI,
                    qhi_async_layout,
                    True,
                )
                _k192_issue_d192_q32_xor_async(
                    do_lo_load_smem.index(0),
                    do_base,
                    tail_m0,
                    stride_dom,
                    1,
                    MAX_SEQLENS_Q,
                    BLOCK_M,
                    DH,
                    q_async_layout,
                )
            cdna4_async.wait_group(0)
            (dk_lo, dk_hi, dv_lo, dk1_lo, dk1_hi, dv1_lo, pipe_lse_m, pipe_de_m) = _dkdv_fused_192_iter(
                full_m_blocks,
                off_h_q,
                n0,
                qk_scale,
                q_base,
                do_base,
                lse_base,
                de_base,
                dqacc_base,
                stride_qm,
                1,
                stride_dom,
                1,
                stride_lm,
                stride_dem,
                stride_am,
                1,
                k_lo_smem,
                k_hi_smem,
                v_lo_smem,
                k1_lo_smem,
                k1_hi_smem,
                v1_lo_smem,
                v1_lo_reg,
                k1_lo_score_reg,
                k1_hi_score_reg,
                k1_hi_dq_reg,
                ds0_pipe_smem.index(t_idx),
                ds1_pipe_smem.index(t_idx),
                q_lo_smem.index(t_idx),
                q_hi_smem.index(t_idx),
                do_lo_smem.index(t_idx),
                q_hi_load_smem.index(t_idx),
                q_lo_smem.index(t_idx),
                q_hi_smem.index(t_idx),
                do_lo_smem.index(t_idx),
                tail_m0,
                pipe_lse_m,
                pipe_de_m,
                dk_lo,
                dk_hi,
                dv_lo,
                dk1_lo,
                dk1_hi,
                dv1_lo,
                k_op0_nm,
                qt_op1_nm,
                v_op0_nm,
                dot_op1_nm,
                pt_op0_nd,
                do_op1_nd,
                dst_op0_nd,
                q_op1_nd,
                pt_op0_nd1,
                do_op1_nd1,
                dst_op0_nd1,
                q_op1_nd1,
                dq16_ds_op0_md,
                dq16_k_op1_md,
                dq16_mma_md,
                dq16_m,
                dq16_d,
                mma_nm,
                nm_row,
                nm_col,
                q_async_layout,
                qhi_async_layout,
                ds0_smem_layout,
                ds1_smem_layout,
                stats_async_layout,
                stats_smem_layout,
                False,
                SM_SCALE,
                DH,
                MAX_SEQLENS_Q,
                MAX_SEQLENS_K,
                IS_CAUSAL,
                BLOCK_M,
                Qdt,
                DOdt,
                False,
                False,
                True,
                STAGE_DK_UPDATES,
                USE_MFMA32_DK,
                TAIL_REGS,
                RETAIN_K1_LO_SCORE,
                SPLIT_INPUT_WAIT,
                OVERLAP_DQ_ATOMIC,
                STAGGER_SECOND_DQ_ATOMIC,
                SLICE_DP_PAIR_D32,
                K192_ACC_AGPR,
                K192_SCORE_FIRST,
            )

        # Full-attention dS is pre-scaled in _dkdv_fused_192_iter.
        DK_SCALE: gl.constexpr = 1.0 if (not IS_CAUSAL) else SM_SCALE
        dk_lo *= DK_SCALE
        dk_hi *= DK_SCALE
        dk1_lo *= DK_SCALE
        dk1_hi *= DK_SCALE
        dk_base = DK + off_z * stride_dkz + off_h_q * stride_dkh
        dv_base = DV + off_z * stride_dvz + off_h_q * stride_dvh
        # The causal pipeline already consumes the full 160-KiB LDS budget;
        # forcing its accumulator conversion through LDS would exceed the
        # hardware limit. Its original MFMA-owned stores remain in the fallback.
        # BF16 query-split partials are already in the native MFMA ownership.
        # Avoid doubling the layout-conversion LDS traffic merely to coalesce
        # their temporary stores; the fixed-order reducer consumes them once.
        # FP16's different producer schedule still repays the coalesced vector
        # stores, so retain its established output handoff.
        VECTOR_OUTPUT: gl.constexpr = not IS_CAUSAL
        if VECTOR_OUTPUT:
            # Reassign completed accumulators to eight contiguous D elements
            # per thread so each public-output fragment uses 128-bit stores.
            out_layout: gl.constexpr = gl.BlockedLayout([1, 8], [16, 4], [num_warps, 1], [1, 0])
            out_r: gl.constexpr = gl.SliceLayout(dim=1, parent=out_layout)
            out_c: gl.constexpr = gl.SliceLayout(dim=0, parent=out_layout)

            SERIAL_VECTOR_OUTPUT: gl.constexpr = Qdt == gl.float16
            if SERIAL_VECTOR_OUTPUT:
                dk_n = n0 + gl.arange(0, BLOCK_N, layout=out_r)
                dk_dlo = gl.arange(0, DH, layout=out_c)
                dk_dhi = DH + gl.arange(0, QK_HI, layout=out_c)
                dk_n_ok = dk_n[:, None] < MAX_SEQLENS_K
                dk_lo_offsets = (dk_n[:, None] * dk_row + dk_dlo[None, :] * dk_col).to(gl.int32)
                dk_hi_offsets = (dk_n[:, None] * dk_row + dk_dhi[None, :] * dk_col).to(gl.int32)
                # Convert and publish one completed fragment at a time.  FP16
                # otherwise keeps multiple converted outputs live together;
                # the split owner spills and the direct owner loses store
                # overlap.  BF16 retains its independently faster grouping.
                dk_lo_out = gl.convert_layout(dk_lo.to(DK.dtype.element_ty), out_layout)
                _buffer_store_streaming(dk_lo_out, dk_base, dk_lo_offsets, mask=dk_n_ok)
                dk_hi_out = gl.convert_layout(dk_hi.to(DK.dtype.element_ty), out_layout)
                _buffer_store_streaming(dk_hi_out, dk_base, dk_hi_offsets, mask=dk_n_ok)

                dv_lo_out = gl.convert_layout(dv_lo.to(DV.dtype.element_ty), out_layout)
                dv_offsets = (dk_n[:, None] * dv_row + dk_dlo[None, :] * dv_col).to(gl.int32)
                _buffer_store_streaming(dv_lo_out, dv_base, dv_offsets, mask=dk_n_ok)

                o_n1 = n1 + gl.arange(0, TAIL_N, layout=out_r)
                n1_ok = o_n1[:, None] < MAX_SEQLENS_K
                dk1_lo_offsets = (o_n1[:, None] * dk_row + dk_dlo[None, :] * dk_col).to(gl.int32)
                dk1_hi_offsets = (o_n1[:, None] * dk_row + dk_dhi[None, :] * dk_col).to(gl.int32)
                dv1_offsets = (o_n1[:, None] * dv_row + dk_dlo[None, :] * dv_col).to(gl.int32)
                dk1_lo_out = gl.convert_layout(dk1_lo.to(DK.dtype.element_ty), out_layout)
                _buffer_store_streaming(dk1_lo_out, dk_base, dk1_lo_offsets, mask=n1_ok)
                dk1_hi_out = gl.convert_layout(dk1_hi.to(DK.dtype.element_ty), out_layout)
                _buffer_store_streaming(dk1_hi_out, dk_base, dk1_hi_offsets, mask=n1_ok)
                dv1_lo_out = gl.convert_layout(dv1_lo.to(DV.dtype.element_ty), out_layout)
                _buffer_store_streaming(dv1_lo_out, dv_base, dv1_offsets, mask=n1_ok)
            else:
                dk_lo_out = gl.convert_layout(dk_lo.to(DK.dtype.element_ty), out_layout)
                dk_hi_out = gl.convert_layout(dk_hi.to(DK.dtype.element_ty), out_layout)
                dk_n = n0 + gl.arange(0, BLOCK_N, layout=out_r)
                dk_dlo = gl.arange(0, DH, layout=out_c)
                dk_dhi = DH + gl.arange(0, QK_HI, layout=out_c)
                dk_n_ok = dk_n[:, None] < MAX_SEQLENS_K
                dk_lo_offsets = (dk_n[:, None] * dk_row + dk_dlo[None, :] * dk_col).to(gl.int32)
                dk_hi_offsets = (dk_n[:, None] * dk_row + dk_dhi[None, :] * dk_col).to(gl.int32)
                _buffer_store_streaming(dk_lo_out, dk_base, dk_lo_offsets, mask=dk_n_ok)
                _buffer_store_streaming(dk_hi_out, dk_base, dk_hi_offsets, mask=dk_n_ok)

                dv_lo_out = gl.convert_layout(dv_lo.to(DV.dtype.element_ty), out_layout)
                dv_offsets = (dk_n[:, None] * dv_row + dk_dlo[None, :] * dv_col).to(gl.int32)
                _buffer_store_streaming(dv_lo_out, dv_base, dv_offsets, mask=dk_n_ok)

                dk1_lo_out = gl.convert_layout(dk1_lo.to(DK.dtype.element_ty), out_layout)
                dk1_hi_out = gl.convert_layout(dk1_hi.to(DK.dtype.element_ty), out_layout)
                dv1_lo_out = gl.convert_layout(dv1_lo.to(DV.dtype.element_ty), out_layout)
                o_n1 = n1 + gl.arange(0, TAIL_N, layout=out_r)
                n1_ok = o_n1[:, None] < MAX_SEQLENS_K
                dk1_lo_offsets = (o_n1[:, None] * dk_row + dk_dlo[None, :] * dk_col).to(gl.int32)
                dk1_hi_offsets = (o_n1[:, None] * dk_row + dk_dhi[None, :] * dk_col).to(gl.int32)
                dv1_offsets = (o_n1[:, None] * dv_row + dk_dlo[None, :] * dv_col).to(gl.int32)
                _buffer_store_streaming(dk1_lo_out, dk_base, dk1_lo_offsets, mask=n1_ok)
                _buffer_store_streaming(dk1_hi_out, dk_base, dk1_hi_offsets, mask=n1_ok)
                _buffer_store_streaming(dv1_lo_out, dv_base, dv1_offsets, mask=n1_ok)
        else:
            dk_out_r: gl.constexpr = gl.SliceLayout(dim=1, parent=mma_dk_nd)
            dk_out_c: gl.constexpr = gl.SliceLayout(dim=0, parent=mma_dk_nd)
            dk_n = n0 + gl.arange(0, BLOCK_N, layout=dk_out_r)
            dk_dlo = gl.arange(0, DH, layout=dk_out_c)
            dk_dhi = DH + gl.arange(0, QK_HI, layout=dk_out_c)
            dk_n_ok = dk_n[:, None] < MAX_SEQLENS_K
            # Paired causal owners restage the column-major MFMA32 dK through
            # the pass's dead K buffers.
            STAGED_DK: gl.constexpr = PAIR_CAUSAL and not TAIL_REGS
            if STAGED_DK:
                # The column-major MFMA32 dK writes 2-byte elements; restage it
                # for 16-byte row stores.
                gl.barrier()
                _k192_stage_store_write(dk_lo.to(DK.dtype.element_ty), k_lo_raw_smem, BLOCK_N, DH)
                _k192_stage_store_write(dk_hi.to(DK.dtype.element_ty), k_hi_raw_smem, BLOCK_N, QK_HI)
                _k192_stage_store_write(dk1_lo.to(DK.dtype.element_ty), k1_lo_raw_smem, TAIL_N, DH)
                _k192_stage_store_write(dk1_hi.to(DK.dtype.element_ty), k1_hi_raw_smem, TAIL_N, QK_HI)
                gl.barrier()
                _k192_stage_store_read(
                    k_lo_raw_smem, DK.dtype.element_ty, dk_base, n0, dk_row, 0, MAX_SEQLENS_K, BLOCK_N, DH
                )
                _k192_stage_store_read(
                    k_hi_raw_smem, DK.dtype.element_ty, dk_base, n0, dk_row, DH, MAX_SEQLENS_K, BLOCK_N, QK_HI
                )
                _k192_stage_store_read(
                    k1_lo_raw_smem, DK.dtype.element_ty, dk_base, n1, dk_row, 0, MAX_SEQLENS_K, TAIL_N, DH
                )
                _k192_stage_store_read(
                    k1_hi_raw_smem, DK.dtype.element_ty, dk_base, n1, dk_row, DH, MAX_SEQLENS_K, TAIL_N, QK_HI
                )
            else:
                gl.store(
                    dk_base + dk_n[:, None] * dk_row + dk_dlo[None, :] * dk_col,
                    dk_lo.to(DK.dtype.element_ty),
                    mask=dk_n_ok,
                )
                gl.store(
                    dk_base + dk_n[:, None] * dk_row + dk_dhi[None, :] * dk_col,
                    dk_hi.to(DK.dtype.element_ty),
                    mask=dk_n_ok,
                )
            # Issue the next pass's fill only after the staged dK has left the
            # K buffers.
            if PREFETCH_PASS:
                if tile_pass + 1 < n_passes:
                    if PASS_TABLE_6:
                        next_tile_id = _two_owner_tile(pid_n, tile_pass + 1)
                    elif HIGH_TILE_FIRST:
                        next_tile_id = pid_n
                    else:
                        next_tile_id = NUM_KV_TILES - 1 - pid_n
                    if HAS_CENTER_OWNER and not PASS_TABLE_6:
                        next_tile_id = gl.where(2 * pid_n + 1 == NUM_KV_TILES, NUM_KV_TILES, next_tile_id)
                    # Every wave has finished reading this pass's K/V and Q/dO.
                    gl.barrier()
                    pre_k1_lo, pre_v1_lo, pre_k1_hi = _k192_causal_pass_issue(
                        next_tile_id * KV_TILE,
                        k_base,
                        v_base,
                        q_base,
                        do_base,
                        k_row,
                        k_col,
                        v_row,
                        v_col,
                        stride_qm,
                        stride_dom,
                        k_lo_raw_smem,
                        k_hi_raw_smem,
                        v_lo_raw_smem,
                        q_lo_load_smem,
                        q_hi_load_smem,
                        do_lo_load_smem,
                        k_lo_raw_async_layout,
                        k_hi_raw_async_layout,
                        k1_lo_raw_layout,
                        k1_hi_raw_layout,
                        q_async_layout,
                        qhi_async_layout,
                        BLOCK_N,
                        TAIL_N,
                        DH,
                        QK_HI,
                        BLOCK_M,
                        MAX_SEQLENS_Q,
                        MAX_SEQLENS_K,
                        EARLY_Q_STAGE,
                    )
                else:
                    # Constants, so the consumed registers are not kept live
                    # across the M loops for the final pass.
                    pre_k1_lo = gl.zeros(
                        [TAIL_N, DH // 8, 8], dtype=K.dtype.element_ty, layout=k1_lo_raw_layout
                    )
                    pre_v1_lo = gl.zeros(
                        [TAIL_N, DH // 8, 8], dtype=V.dtype.element_ty, layout=k1_lo_raw_layout
                    )
                    pre_k1_hi = gl.zeros(
                        [TAIL_N, QK_HI // 8, 8], dtype=K.dtype.element_ty, layout=k1_hi_raw_layout
                    )
            VECTOR_CAUSAL_DV: gl.constexpr = PAIR_CAUSAL and MAX_SEQLENS_K % 64 == 0
            if VECTOR_CAUSAL_DV:
                # The primary dV accumulator uses the same transposed MFMA16
                # ownership as the long-D128 producer. Preserve every wave's
                # native N rows and swap only the D4 lane bit with the D16
                # register bit. This wave-local permutation needs no LDS at
                # the causal kernel's 160-KiB limit and gives each lane eight
                # contiguous values for one 128-bit transaction. Masked tails
                # stay on the native path because their register pressure is
                # already at the architectural ceiling.
                dv_vec_layout: gl.constexpr = DistributedLinearLayout(
                    reg_bases=[[0, 1], [0, 2], [0, 4], [0, 32], [64, 0]],
                    lane_bases=[[1, 0], [2, 0], [4, 0], [8, 0], [0, 16], [0, 8]],
                    warp_bases=[[16, 0], [32, 0]],
                    block_bases=[],
                    shape=[BLOCK_N, DH // 2],
                )
                dv_vec_r: gl.constexpr = gl.SliceLayout(dim=1, parent=dv_vec_layout)
                dv_vec_c: gl.constexpr = gl.SliceLayout(dim=0, parent=dv_vec_layout)
                dv_vec_n = n0 + gl.arange(0, BLOCK_N, layout=dv_vec_r)
                dv_vec_d = gl.arange(0, DH // 2, layout=dv_vec_c)
                dv_vec_n_ok = dv_vec_n[:, None] < MAX_SEQLENS_K
                dv_pair = dv_lo.reshape([BLOCK_N, 2, DH // 2]).permute([0, 2, 1])
                dv_lo64, dv_hi64 = gl.split(dv_pair)
                dv_out = gl.convert_layout(dv_lo64.to(DV.dtype.element_ty), dv_vec_layout)
                dv_offsets = (dv_vec_n[:, None] * dv_row + dv_vec_d[None, :] * dv_col).to(gl.int32)
                _buffer_store_streaming(dv_out, dv_base, dv_offsets, mask=dv_vec_n_ok)
                dv_out = gl.convert_layout(dv_hi64.to(DV.dtype.element_ty), dv_vec_layout)
                dv_offsets = (dv_vec_n[:, None] * dv_row + (dv_vec_d[None, :] + DH // 2) * dv_col).to(
                    gl.int32
                )
                _buffer_store_streaming(dv_out, dv_base, dv_offsets, mask=dv_vec_n_ok)
            else:
                dv_out_r: gl.constexpr = gl.SliceLayout(dim=1, parent=mma_dv_nd)
                dv_out_c: gl.constexpr = gl.SliceLayout(dim=0, parent=mma_dv_nd)
                dv_n = n0 + gl.arange(0, BLOCK_N, layout=dv_out_r)
                dv_d = gl.arange(0, DH, layout=dv_out_c)
                dv_n_ok = dv_n[:, None] < MAX_SEQLENS_K
                gl.store(
                    dv_base + dv_n[:, None] * dv_row + dv_d[None, :] * dv_col,
                    dv_lo.to(DV.dtype.element_ty),
                    mask=dv_n_ok,
                )
            dk_out_r1: gl.constexpr = gl.SliceLayout(dim=1, parent=mma_dk_nd1)
            dk_out_c1: gl.constexpr = gl.SliceLayout(dim=0, parent=mma_dk_nd1)
            o_n1 = n1 + gl.arange(0, TAIL_N, layout=dk_out_r1)
            o_dlo1 = gl.arange(0, DH, layout=dk_out_c1)
            o_dhi1 = DH + gl.arange(0, QK_HI, layout=dk_out_c1)
            n1_ok = o_n1[:, None] < MAX_SEQLENS_K
            if not STAGED_DK:
                gl.store(
                    dk_base + o_n1[:, None] * dk_row + o_dlo1[None, :] * dk_col,
                    dk1_lo.to(DK.dtype.element_ty),
                    mask=n1_ok,
                )
                gl.store(
                    dk_base + o_n1[:, None] * dk_row + o_dhi1[None, :] * dk_col,
                    dk1_hi.to(DK.dtype.element_ty),
                    mask=n1_ok,
                )
            if VECTOR_CAUSAL_DV:
                dv1_vec_layout: gl.constexpr = DistributedLinearLayout(
                    reg_bases=[[0, 1], [0, 2], [0, 4], [0, 32]],
                    lane_bases=[[1, 0], [2, 0], [4, 0], [8, 0], [0, 16], [0, 8]],
                    warp_bases=[[16, 0], [32, 0]],
                    block_bases=[],
                    shape=[TAIL_N, DH // 2],
                )
                dv1_vec_r: gl.constexpr = gl.SliceLayout(dim=1, parent=dv1_vec_layout)
                dv1_vec_c: gl.constexpr = gl.SliceLayout(dim=0, parent=dv1_vec_layout)
                dv1_vec_n = n1 + gl.arange(0, TAIL_N, layout=dv1_vec_r)
                dv1_vec_d = gl.arange(0, DH // 2, layout=dv1_vec_c)
                dv1_vec_n_ok = dv1_vec_n[:, None] < MAX_SEQLENS_K
                dv1_pair = dv1_lo.reshape([TAIL_N, 2, DH // 2]).permute([0, 2, 1])
                dv1_lo64, dv1_hi64 = gl.split(dv1_pair)
                dv1_out = gl.convert_layout(dv1_lo64.to(DV.dtype.element_ty), dv1_vec_layout)
                dv1_offsets = (dv1_vec_n[:, None] * dv_row + dv1_vec_d[None, :] * dv_col).to(gl.int32)
                _buffer_store_streaming(dv1_out, dv_base, dv1_offsets, mask=dv1_vec_n_ok)
                dv1_out = gl.convert_layout(dv1_hi64.to(DV.dtype.element_ty), dv1_vec_layout)
                dv1_offsets = (dv1_vec_n[:, None] * dv_row + (dv1_vec_d[None, :] + DH // 2) * dv_col).to(
                    gl.int32
                )
                _buffer_store_streaming(dv1_out, dv_base, dv1_offsets, mask=dv1_vec_n_ok)
            else:
                dv_out_r1: gl.constexpr = gl.SliceLayout(dim=1, parent=mma_dv_nd1)
                dv_out_c1: gl.constexpr = gl.SliceLayout(dim=0, parent=mma_dv_nd1)
                dv_n1 = n1 + gl.arange(0, TAIL_N, layout=dv_out_r1)
                dv_d1 = gl.arange(0, DH, layout=dv_out_c1)
                dv_n1_ok = dv_n1[:, None] < MAX_SEQLENS_K
                gl.store(
                    dv_base + dv_n1[:, None] * dv_row + dv_d1[None, :] * dv_col,
                    dv1_lo.to(DV.dtype.element_ty),
                    mask=dv_n1_ok,
                )


@gluon.jit
def _k192_unshuffle_dq64_plane(
    acc_base,
    dq_base,
    pid_m,
    fragment,
    stride_qm,
    stride_qd,
    MAX_SEQLENS_Q: gl.constexpr,
    BLOCK_M: gl.constexpr,
    ELEMENTS_PER_THREAD: gl.constexpr,
):
    # One CTA reads a contiguous physical BLOCK_M x 64 fragment. Reshape/permute
    # only changes its distributed view; no producer-side or converter LDS
    # transpose is required.
    physical_layout: gl.constexpr = gl.BlockedLayout([ELEMENTS_PER_THREAD], [64], [gl.num_warps()], [0])
    physical = gl.arange(0, BLOCK_M * 64, layout=physical_layout)
    physical_offsets = fragment * MAX_SEQLENS_Q * 64 + pid_m * BLOCK_M * 64 + physical
    # The scratch is dead after this read and dQ is a final output: both
    # nontemporal (see _buffer_store_streaming above).
    values = buffer_load(acc_base, physical_offsets, cache=".cs")

    if BLOCK_M == 64:
        # Physical axes:
        #   [m5,m4,d5,d4,d1,d3,d2,m3,m2,m1,m0,d0]
        # Logical row-major axes:
        #   [m5,m4,m3,m2,m1,m0,d5,d4,d3,d2,d1,d0]
        values = values.reshape([2] * 12)
        values = values.permute([0, 1, 7, 8, 9, 10, 2, 3, 5, 6, 4, 11])
    elif BLOCK_M == 128:
        # Physical axes:
        #   [m6,m5,m4,d5,d4,d1,d3,d2,m3,m2,m1,m0,d0]
        # Logical row-major axes:
        #   [m6,m5,m4,m3,m2,m1,m0,d5,d4,d3,d2,d1,d0]
        values = values.reshape([2] * 13)
        values = values.permute([0, 1, 2, 8, 9, 10, 11, 3, 4, 6, 7, 5, 12])
    else:
        gl.static_assert(BLOCK_M == 256)
        # Add the leading m7 tile bit to the same permutation.
        values = values.reshape([2] * 14)
        values = values.permute([0, 1, 2, 3, 9, 10, 11, 12, 4, 5, 7, 8, 6, 13])
    values = values.reshape([BLOCK_M, 64])
    if BLOCK_M == 128:
        # The native view stores 2-4 bytes per lane; regroup to 16-byte row
        # stores (BM64 converters measured neutral-to-worse).
        values = gl.convert_layout(values, gl.BlockedLayout([1, 8], [8, 8], [gl.num_warps(), 1], [1, 0]))
    m_layout: gl.constexpr = gl.SliceLayout(dim=1, parent=values.type.layout)
    d_layout: gl.constexpr = gl.SliceLayout(dim=0, parent=values.type.layout)
    offs_m = pid_m * BLOCK_M + gl.arange(0, BLOCK_M, layout=m_layout)
    offs_d = fragment * 64 + gl.arange(0, 64, layout=d_layout)
    gl.store(
        dq_base + offs_m[:, None] * stride_qm + offs_d[None, :] * stride_qd, values, cache_modifier=".cs"
    )


@gluon.jit
def _bwd_dq_unshuffle(
    DQ_ACC,
    DQ,
    stride_az,
    stride_ah,
    stride_qz,
    stride_qh,
    stride_qm,
    stride_qd,
    MAX_SEQLENS_Q: gl.constexpr,
    BLOCK_M: gl.constexpr,
    ALL_PLANES: gl.constexpr,
    ELEMENTS_PER_THREAD: gl.constexpr = 4,
):
    """Restore three native D64 scratch planes to contiguous BHSD D192."""
    pid_x = gl.program_id(0)
    off_h = gl.program_id(1)
    off_z = gl.program_id(2)
    acc_base = DQ_ACC + off_z * stride_az + off_h * stride_ah
    dq_base = DQ + off_z * stride_qz + off_h * stride_qh
    if ALL_PLANES:
        pid_m = pid_x
        for fragment in gl.static_range(0, 3):
            _k192_unshuffle_dq64_plane(
                acc_base,
                dq_base,
                pid_m,
                fragment,
                stride_qm,
                stride_qd,
                MAX_SEQLENS_Q,
                BLOCK_M,
                ELEMENTS_PER_THREAD,
            )
    else:
        fragment = pid_x % 3
        pid_m = pid_x // 3
        _k192_unshuffle_dq64_plane(
            acc_base,
            dq_base,
            pid_m,
            fragment,
            stride_qm,
            stride_qd,
            MAX_SEQLENS_Q,
            BLOCK_M,
            ELEMENTS_PER_THREAD,
        )


# ---------------------------------------------------------------------------
# Pipeline
# ---------------------------------------------------------------------------

QK_HEAD_DIM = 192
V_HEAD_DIM = 128
# Grids (heads, sequence length) on which the 192-row-tile kernel keeps dK/dV in AGPRs.
_K192_AGPR_GRIDS = ((128, 1024), (40, 512), (16, 1024))
# A 192-row tile is 1.5x the work of a 128-row tile at about 15% less cost per row.
_K192_ROUND_COST = 1.275


def _check_inputs(q, k, v, o, do, lse):
    b, h, n, d = q.shape
    for name, t, dim in (
        ("q", q, QK_HEAD_DIM),
        ("k", k, QK_HEAD_DIM),
        ("v", v, V_HEAD_DIM),
        ("o", o, V_HEAD_DIM),
        ("do", do, V_HEAD_DIM),
    ):
        if t.dim() != 4 or tuple(t.shape) != (b, h, n, dim):
            raise ValueError(f"{name} must have shape {(b, h, n, dim)}, got {tuple(t.shape)}")
        if t.dtype not in (torch.bfloat16, torch.float16) or t.dtype != q.dtype:
            raise TypeError(f"{name} must be bfloat16 or float16 like q, got {t.dtype}")
        if t.stride(-1) != 1:
            raise ValueError(f"{name} must have unit stride in the head dimension")
        if t.device != q.device:
            raise ValueError("all inputs must be on the same device")
    if n < 256 or n % 256:
        raise ValueError(f"sequence length must be a positive multiple of 256, got {n}")
    if lse.shape != (b, h, n) or lse.dtype != torch.float32 or lse.device != q.device:
        raise ValueError("lse must be float32 with shape [B, H, S] on the inputs' device")


_MAX_OFFSET_BYTES = 2**31


def _batch_chunk(tensors):
    """Largest batch count whose span fits in signed 32-bit byte offsets for every tensor.

    The kernels address each tensor with 32-bit offsets from its base, batch stride included,
    so a batch whose tensors span more than 2 GiB runs in chunks.
    """
    chunk = None
    for t in tensors:
        span = (
            1 + sum((size - 1) * stride for size, stride in zip(t.shape[1:], t.stride()[1:]))
        ) * t.element_size()
        if span > _MAX_OFFSET_BYTES:
            raise ValueError(f"one batch entry spans {span} bytes; at most 2 GiB per tensor is supported")
        step = abs(t.stride(0)) * t.element_size()
        fit = t.shape[0] if step == 0 else (_MAX_OFFSET_BYTES - span) // step + 1
        chunk = fit if chunk is None else min(chunk, fit)
    return max(1, chunk)


def attention_backward(q, k, v, o, do, lse, causal=False):
    """Return (dq, dk, dv) for softmax(Q K^T / sqrt(192)) V given O, dO and the natural-log
    row LSE of the forward pass.  The gradients have the strides of q, k and v."""
    _check_inputs(q, k, v, o, do, lse)
    b, h, n, _ = q.shape
    delta = torch.empty((b, h, n), device=q.device, dtype=torch.float32)
    # dQ is summed across key tiles in this scratch.  Two FP16 tile contributions can each
    # exceed the FP16 range while their sum does not, so the scratch is BF16 for both input
    # dtypes: the FP32 exponent range in the same 16 bits.
    dq_acc = torch.empty((b, h, n, QK_HEAD_DIM), device=q.device, dtype=torch.bfloat16)
    dq, dk, dv = torch.empty_like(q), torch.empty_like(k), torch.empty_like(v)
    tensors = (q, k, v, o, do, lse, delta, dq_acc, dq, dk, dv)
    chunk = _batch_chunk(tensors)
    for b0 in range(0, b, chunk):
        _launch(*(t[b0 : b0 + chunk] for t in tensors), causal)
    return dq, dk, dv


def _launch(q, k, v, o, do, lse, delta, dq_acc, dq, dk, dv, causal):
    """The three launches for one batch chunk, writing into its dq/dk/dv slices."""
    b, h, n, _ = q.shape
    cus = torch.cuda.get_device_properties(q.device).multi_processor_count
    # Up to 80K query rows the whole-line preprocess image is faster.
    full_rows = b * h * n <= 80 * 1024
    _bwd_preprocess[(n // 64, h, b)](
        o,
        do,
        delta,
        dq_acc,
        *o.stride(),
        *do.stride(),
        *delta.stride(),
        *dq_acc.stride(),
        **(dict(FULL_ROWS=True) if full_rows else {}),
        num_warps=8 if full_rows else 4,
        enable_fp_fusion=True,
    )

    strides = (
        *q.stride(),
        *k.stride(),
        *v.stride(),
        *do.stride(),
        *lse.stride(),
        *delta.stride(),
        *dk.stride(),
        *dv.stride(),
        *dq_acc.stride(),
    )
    common = dict(
        HQ=h,
        HK=h,
        ACTUAL_BLOCK_DMODEL=QK_HEAD_DIM,
        VALUE_HEAD_DIM=V_HEAD_DIM,
        MAX_SEQLENS_Q=n,
        MAX_SEQLENS_K=n,
        BLOCK_M=32,
        BLOCK_N=128,
        num_warps=4,
    )
    scale = QK_HEAD_DIM**-0.5
    tiles128, tiles192 = n // 128, triton.cdiv(n, 192)

    def rounds(programs):
        return -(-programs // cus)

    if causal:
        # Paired 192-row tiles once they fill the device twice over.
        use_k192 = tiles192 % 2 == 0 and (tiles192 // 2) * h * b >= 2 * cus
        # Six tiles as two owners per head (tiles {2, 0} and {5, 4, 3, 1}, 52 and 50 query
        # steps) when that makes whole device rounds and three pairs per head do not.
        two_owners = use_k192 and tiles192 == 6 and (3 * h * b) % cus != 0 and (2 * h * b) % cus == 0
    else:
        use_k192 = _K192_ROUND_COST * rounds(tiles192 * h * b) < rounds(tiles128 * h * b)
    if use_k192:
        grid_x = (2 if two_owners else tiles192 // 2) if causal else tiles192
        programs = grid_x * h * b
        head_first = not causal and (2 * programs > 3 * cus or (2 * programs == 3 * cus and grid_x >= 8))
        agpr = not causal and (h, n) in _K192_AGPR_GRIDS
        _bwd_kernel_k192[(h, grid_x, b) if head_first else (grid_x, h, b)](
            q,
            k,
            v,
            do,
            lse,
            delta,
            dk,
            dv,
            dq_acc,
            scale,
            *strides,
            **common,
            IS_CAUSAL=causal,
            PAIR_CAUSAL=causal,
            HEAD_FIRST=head_first,
            SPLIT_INPUT_WAIT=not causal and n >= 1024 and 2 * tiles128 * h * b <= 3 * cus,
            STAGGER_SECOND_DQ_ATOMIC=not causal and programs >= cus,
            K192_ACC_AGPR=agpr,
            K192_SCORE_FIRST=agpr,
            PASS_TABLE_6=causal and two_owners,
            # Causal: deal every tile of one (batch, head) to one XCD so its Q/dO stream is
            # shared in that XCD's L2, and schedule the loop for instruction-level parallelism.
            XCD_REMAP=causal and (b * h) % 8 == 0,
            **(dict(llvm_fn_attrs="amdgpu-sched-strategy=max-ilp") if causal else {}),
            enable_fp_fusion=True,
        )
    else:
        paired = (tiles128 // 2) * h * b
        if causal:
            # Causal tiles pair up (low with mirrored high) once the paired grid keeps half
            # the device busy; below that the unpaired grid has more independent programs.
            pair = 2 * paired >= cus
        else:
            # Full attention pairs tiles when that turns a grid of more than one device round
            # into a single round of twice the work.
            pair = rounds(tiles128 * h * b) > 1 and paired <= cus
        grid_x = tiles128 // 2 if pair else tiles128
        programs = grid_x * h * b
        overlap = causal and pair and 5 * programs < 3 * cus
        steady = causal and pair and not overlap
        _bwd_kernel_k128[(grid_x, h, b)](
            q,
            k,
            v,
            do,
            lse,
            delta,
            dk,
            dv,
            dq_acc,
            scale,
            *strides,
            **common,
            IS_CAUSAL=causal,
            PAIR_CAUSAL=pair,
            ALTERNATE_PAIR_ORDER=pair and (programs < cus or (programs > cus and 4 * programs >= 5 * cus)),
            OVERLAP_FIRST_PROLOGUE=overlap,
            ROTATE_SCORE=steady,
            K128_ACC_CLASS=1 if steady else 0,  # dK/dV in AGPRs on the rotated loop
            llvm_fn_attrs="amdgpu-agpr-alloc=256",
            enable_fp_fusion=False,
        )

    _bwd_dq_unshuffle[(n // 128 * 3, h, b)](
        dq_acc,
        dq,
        dq_acc.stride(0),
        dq_acc.stride(1),
        *dq.stride(),
        MAX_SEQLENS_Q=n,
        BLOCK_M=128,
        ALL_PLANES=False,
        ELEMENTS_PER_THREAD=4,
        num_warps=4,
        enable_fp_fusion=True,
    )
