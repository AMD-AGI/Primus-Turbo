###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""MXFP8 MegaMoE (PRIMUS_OSS_MOE_MX) memory-bound kernels ported from the MXFP4 path, gfx1250 Gluon.

  * mx8_w_refresh (PRIMUS_OSS_MOE_MX8_WREF): the padded expert-weight quant (16x32 E8M0 blocks of W for Q, 16x32
    blocks of W^T for QT) as one persistent TDM kernel over row-segmented plain tile loads (the mx4_refresh / seg
    structure: zero padding of rows past each half and of columns past K by the descriptor bounds); row and / or
    column copy from one LDS tile. Same bytes as quantization_mx_moe_kernel.mx_w / mx_w_fast.
"""

import os

import torch
import triton.experimental.gluon.language as gl
from triton.experimental import gluon
from triton.experimental.gluon.language.amd.cdna5 import scaled_downcast, tdm

from primus_turbo.gluon.quantization.swiglu_mx_moe_gluon import _e_fly, _ncu, _p2neg

__all__ = ["mx8_w_refresh"]


@gluon.jit
def _w_rows(src, tm, tn, Q, S, KP, FP8_MAX: gl.constexpr, MAX_EXP: gl.constexpr, DIRECT: gl.constexpr,
            PK: gl.constexpr = False):
    """bf16 [128, 128] LDS tile of the padded W (rows tm, cols tn of [E NP, KP]) -> Q (16x32 blocks) + S bytes."""
    LR: gl.constexpr = gl.DistributedLinearLayout(  # lane = half a row; 16 rows = lane bits 1..4
        reg_bases=[[0, 1], [0, 2], [0, 4], [0, 8], [0, 16], [0, 32]],
        lane_bases=[[0, 64], [1, 0], [2, 0], [4, 0], [8, 0]],
        warp_bases=[[16, 0], [32, 0], [64, 0]],
        block_bases=[],
        shape=[128, 128],
    )
    LSR: gl.constexpr = gl.DistributedLinearLayout(
        reg_bases=[[0, 1], [0, 2], [0, 4], [0, 8], [4, 0], [8, 0]],
        lane_bases=[[0, 16], [0, 32], [0, 64], [1, 0], [2, 0]],
        warp_bases=[[16, 0], [32, 0], [64, 0]],
        block_bases=[],
        shape=[128, 128],
    )
    if DIRECT == 2:  # scaled hardware convert (see _tq_rows)
        xb = src.load(LR)
        am = gl.max(gl.abs(gl.reshape(xb, (128, 4, 32))), axis=2).to(gl.float32)  # [128, 4]
        a3 = gl.reshape(am, (8, 16, 4))
        a3 = gl.zeros_like(a3) + gl.expand_dims(gl.max(a3, axis=1), 1)
        e = _e_fly(gl.convert_layout(gl.reshape(a3, (128, 4)), am.type.layout), MAX_EXP)
        q = gl.convert_layout(scaled_downcast(xb, (e + 127).to(gl.uint8), "e4m3", axis=1), LSR)
        m_s = tm * 128 + gl.arange(0, 128, layout=gl.SliceLayout(1, LSR))
        n_s = tn * 128 + gl.arange(0, 128, layout=gl.SliceLayout(0, LSR))
        gl.store(Q + m_s[:, None].to(gl.int64) * KP + n_s[None, :], q)
        sh = gl.arange(0, 4, layout=gl.SliceLayout(0, e.type.layout)) * 8
        w = gl.sum(((e + 127) & 0xFF) << sh[None, :], axis=1)
        rr = gl.arange(0, 128, layout=w.type.layout)
        if PK:  # dsv4up-packed [rows/128, KP*4] (see _tq_rows)
            gl.store(S.to(gl.pointer_type(gl.int32)) + (tm * (KP // 128) + tn).to(gl.int64) * 128 + (rr % 32) * 4
                     + rr // 32, w)
        else:
            gl.store(S.to(gl.pointer_type(gl.int32)) + (tm * 128 + rr).to(gl.int64) * (KP // 128) + tn, w)
    else:
        x = gl.reshape(src.load(LR).to(gl.float32), (8, 16, 4, 32))
        m3 = gl.max(gl.abs(x), axis=3)  # [8, 16, 4]
        e = _e_fly(gl.max(m3, axis=1), MAX_EXP)  # [8, 4]
        q = gl.clamp(x * gl.expand_dims(gl.expand_dims(_p2neg(e), 1), 3), -FP8_MAX, FP8_MAX)
        if DIRECT:
            q = gl.convert_layout(gl.reshape(q, (128, 128)).to(Q.dtype.element_ty), LR)
            m_s = tm * 128 + gl.arange(0, 128, layout=gl.SliceLayout(1, LR))
            n_s = tn * 128 + gl.arange(0, 128, layout=gl.SliceLayout(0, LR))
        else:
            q = gl.convert_layout(gl.reshape(q, (128, 128)).to(Q.dtype.element_ty), LSR)
            m_s = tm * 128 + gl.arange(0, 128, layout=gl.SliceLayout(1, LSR))
            n_s = tn * 128 + gl.arange(0, 128, layout=gl.SliceLayout(0, LSR))
        gl.store(Q + m_s[:, None].to(gl.int64) * KP + n_s[None, :], q)
        # S: one int32 word (4 bytes = the 4 column blocks) per row, the same for the 16 rows of a block
        L3: gl.constexpr = m3.type.layout
        e3 = gl.expand_dims((e + 127) & 0xFF, 1) + gl.zeros((8, 16, 4), gl.int32, L3)
        sh = gl.arange(0, 4, layout=gl.SliceLayout(0, gl.SliceLayout(0, L3))) * 8
        w = gl.sum(e3 << gl.expand_dims(gl.expand_dims(sh, 0), 0), axis=2)  # [8, 16]
        LW: gl.constexpr = w.type.layout
        a = gl.arange(0, 8, layout=gl.SliceLayout(1, LW))
        i = gl.arange(0, 16, layout=gl.SliceLayout(0, LW))
        rr = a[:, None] * 16 + i[None, :]
        if PK:
            gl.store(S.to(gl.pointer_type(gl.int32)) + (tm * (KP // 128) + tn).to(gl.int64) * 128 + (rr % 32) * 4
                     + rr // 32, w)
        else:
            gl.store(S.to(gl.pointer_type(gl.int32)) + (tm * 128 + rr).to(gl.int64) * (KP // 128) + tn, w)


@gluon.jit
def _w_cols(src, tm, tn, QT, ST, NP, KP, NH, G, FP8_MAX: gl.constexpr, MAX_EXP: gl.constexpr,
            DIRECT: gl.constexpr, PK: gl.constexpr = False, CAT: gl.constexpr = False):
    """the same tile -> QT [SPLIT, G, KP, NH] (16 k x 32 n blocks of W^T) + ST [.., KP, NH / 32] bytes.
    CAT: QT [G, KP, SPLIT * NH] (the halves side by side along the row; ST [G, KP, NP / 32]) instead."""
    LC: gl.constexpr = gl.DistributedLinearLayout(  # lane = half a column; 16 columns = lane bits 0..3
        reg_bases=[[1, 0], [2, 0], [4, 0], [8, 0], [16, 0], [32, 0]],
        lane_bases=[[0, 1], [0, 2], [0, 4], [0, 8], [64, 0]],
        warp_bases=[[0, 16], [0, 32], [0, 64]],
        block_bases=[],
        shape=[128, 128],
    )
    LSC: gl.constexpr = gl.DistributedLinearLayout(
        reg_bases=[[1, 0], [2, 0], [4, 0], [8, 0], [0, 4], [0, 8]],
        lane_bases=[[16, 0], [32, 0], [64, 0], [0, 1], [0, 2]],
        warp_bases=[[0, 16], [0, 32], [0, 64]],
        block_bases=[],
        shape=[128, 128],
    )
    rp0 = tm * 128  # first padded row of W in this tile
    g = rp0 // NP
    nl = rp0 - g * NP
    hb = nl // NH
    cn0 = nl - hb * NH
    base = (hb * G + g).to(gl.int64) * KP
    LD = NH
    c0 = cn0
    if CAT:
        base = g.to(gl.int64) * KP
        LD = NP
        c0 = hb * NH + cn0
    if DIRECT == 2:
        xb = src.load(LC)
        am = gl.max(gl.abs(gl.reshape(xb, (4, 32, 128))), axis=1).to(gl.float32)  # [4, 128]
        a3 = gl.reshape(am, (4, 8, 16))
        a3 = gl.zeros_like(a3) + gl.expand_dims(gl.max(a3, axis=2), 2)
        e = _e_fly(gl.convert_layout(gl.reshape(a3, (4, 128)), am.type.layout), MAX_EXP)
        q = gl.convert_layout(scaled_downcast(xb, (e + 127).to(gl.uint8), "e4m3", axis=0), LSC)
        n_s = gl.arange(0, 128, layout=gl.SliceLayout(1, LSC))
        k_s = tn * 128 + gl.arange(0, 128, layout=gl.SliceLayout(0, LSC))
        gl.store(QT + (base + k_s[None, :]) * LD + c0 + n_s[:, None], q)
        sh = gl.arange(0, 4, layout=gl.SliceLayout(1, e.type.layout)) * 8
        w = gl.sum(((e + 127) & 0xFF) << sh[:, None], axis=0)
        kk = gl.arange(0, 128, layout=w.type.layout)
        if PK:  # packed: row group (base + tn*128) / 128 of the [.., KP] rows (base is a multiple of KP)
            gl.store(ST.to(gl.pointer_type(gl.int32)) + ((base // 128 + tn) * (LD // 128) + c0 // 128) * 128
                     + (kk % 32) * 4 + kk // 32, w)
        else:
            gl.store(ST.to(gl.pointer_type(gl.int32)) + (base + tn * 128 + kk) * (LD // 128) + c0 // 128, w)
    else:
        x = gl.reshape(src.load(LC).to(gl.float32), (4, 32, 8, 16))  # [n groups, n, k groups, k]
        m3 = gl.max(gl.abs(x), axis=1)  # [4, 8, 16]
        e = _e_fly(gl.max(m3, axis=2), MAX_EXP)  # [4, 8]
        q = gl.clamp(x * gl.expand_dims(gl.expand_dims(_p2neg(e), 2), 1), -FP8_MAX, FP8_MAX)
        if DIRECT:
            q = gl.convert_layout(gl.reshape(q, (128, 128)).to(QT.dtype.element_ty), LC)
            n_s = gl.arange(0, 128, layout=gl.SliceLayout(1, LC))
            k_s = tn * 128 + gl.arange(0, 128, layout=gl.SliceLayout(0, LC))
        else:
            q = gl.convert_layout(gl.reshape(q, (128, 128)).to(QT.dtype.element_ty), LSC)
            n_s = gl.arange(0, 128, layout=gl.SliceLayout(1, LSC))
            k_s = tn * 128 + gl.arange(0, 128, layout=gl.SliceLayout(0, LSC))
        rp0 = tm * 128  # first padded row of W in this tile
        g = rp0 // NP
        nl = rp0 - g * NP
        hb = nl // NH
        cn0 = nl - hb * NH
        base = (hb * G + g).to(gl.int64) * KP
        LD = NH
        c0 = cn0
        if CAT:
            base = g.to(gl.int64) * KP
            LD = NP
            c0 = hb * NH + cn0
        gl.store(QT + (base + k_s[None, :]) * LD + c0 + n_s[:, None], q)
        L3: gl.constexpr = m3.type.layout
        e3 = gl.expand_dims((e + 127) & 0xFF, 2) + gl.zeros((4, 8, 16), gl.int32, L3)
        sh = gl.arange(0, 4, layout=gl.SliceLayout(1, gl.SliceLayout(2, L3))) * 8
        w = gl.sum(e3 << gl.expand_dims(gl.expand_dims(sh, 1), 2), axis=0)  # [8, 16] (k group, k)
        LW: gl.constexpr = w.type.layout
        a = gl.arange(0, 8, layout=gl.SliceLayout(1, LW))
        i = gl.arange(0, 16, layout=gl.SliceLayout(0, LW))
        kk = a[:, None] * 16 + i[None, :]
        if PK:
            gl.store(ST.to(gl.pointer_type(gl.int32)) + ((base // 128 + tn) * (LD // 128) + c0 // 128) * 128
                     + (kk % 32) * 4 + kk // 32, w)
        else:
            gl.store(ST.to(gl.pointer_type(gl.int32)) + (base + tn * 128 + kk) * (LD // 128) + c0 // 128, w)


@gluon.jit
def _w_tdm(X, t, nbm, HALF, HALFP, NSRC, stride_x, buf, SH: gl.constexpr):
    r0 = (t % nbm) * 128
    sg = r0 // HALFP
    xd = tdm.make_tensor_descriptor(base=X + (sg * HALF).to(gl.int64) * stride_x, shape=(HALF, NSRC),
                                    strides=(stride_x, 1), block_shape=(128, 128), layout=SH)
    tdm.async_load(xd, [r0 - sg * HALFP, (t // nbm) * 128], buf)


@gluon.jit
def _mx8_w_kernel(X, Q, S, QT, ST, M, NP, KP, NH, G, stride_x, NSRC, HALF, HALFP, ROW: gl.constexpr,
                  COL: gl.constexpr, FP8_MAX: gl.constexpr, MAX_EXP: gl.constexpr, NPROG: gl.constexpr,
                  NS: gl.constexpr, DIRECT: gl.constexpr, PK: gl.constexpr = False, CAT: gl.constexpr = False):
    """persistent over the [M = E NP, KP] padded tiles; padded row p = s HALFP + j <- source row s HALF + j."""
    SH: gl.constexpr = gl.PaddedSharedLayout.with_identity_for([[128, 8]], [128, 128], [1, 0])
    pid = gl.program_id(0)
    nbm = M // 128
    ntiles = nbm * (KP // 128)
    bufs = gl.allocate_shared_memory(gl.bfloat16, [NS, 128, 128], SH)
    n_my = (ntiles - pid + NPROG - 1) // NPROG
    if NS == 1:
        for it in range(0, n_my):
            t = pid + it * NPROG
            _w_tdm(X, t, nbm, HALF, HALFP, NSRC, stride_x, bufs.index(0), SH)
            tdm.async_wait(0)
            gl.barrier()
            if ROW:
                _w_rows(bufs.index(0), t % nbm, t // nbm, Q, S, KP, FP8_MAX, MAX_EXP, DIRECT, PK)
            if COL:
                _w_cols(bufs.index(0), t % nbm, t // nbm, QT, ST, NP, KP, NH, G, FP8_MAX, MAX_EXP, DIRECT, PK, CAT)
            gl.barrier()
    else:
        for s in gl.static_range(NS - 1):
            t = gl.minimum(pid + s * NPROG, ntiles - 1)
            _w_tdm(X, t, nbm, HALF, HALFP, NSRC, stride_x, bufs.index(s), SH)
        for it in range(0, n_my):
            t = pid + it * NPROG
            tl_ = gl.minimum(t + (NS - 1) * NPROG, ntiles - 1)
            tdm.async_wait(NS - 2)
            gl.barrier()
            _w_tdm(X, tl_, nbm, HALF, HALFP, NSRC, stride_x, bufs.index((it + NS - 1) % NS), SH)
            cur = bufs.index(it % NS)
            if ROW:
                _w_rows(cur, t % nbm, t // nbm, Q, S, KP, FP8_MAX, MAX_EXP, DIRECT, PK)
            if COL:
                _w_cols(cur, t % nbm, t // nbm, QT, ST, NP, KP, NH, G, FP8_MAX, MAX_EXP, DIRECT, PK, CAT)
            gl.barrier()
    tdm.async_wait(0)


# PRIMUS_OSS_MOE_MX8_WREF_{NS,WPC}: ring depth / programs per CU of the weight refresh kernel
_WREF_NS = int(os.environ.get("PRIMUS_OSS_MOE_MX8_WREF_NS", "2"))
_WREF_WPC = int(os.environ.get("PRIMUS_OSS_MOE_MX8_WREF_WPC", "3"))
_WREF_DIRECT = int(os.environ.get("PRIMUS_OSS_MOE_MX8_WREF_DIRECT", "0"))


def mx8_w_refresh(w, q, s, qT, sT, N, K, NP, KP, split, ns=None, wpc=None, direct=None, pk=False, cat=False):
    """Drop-in for quantization_mx_moe_kernel.mx_w (q / s or qT / sT may be None): w [E, N, K] bf16 contiguous.
    pk: s / sT in the dsv4up-packed layout ([rows/128, cols*4], same bytes rearranged; PRIMUS_OSS_MOE_MX8_GG).
    cat: qT / sT as [E, KP, NP] (the split halves side by side; PRIMUS_OSS_MOE_MX8_GG_DXCAT), same bytes per half."""
    assert w.is_contiguous() and w.dtype == torch.bfloat16 and w.data_ptr() % 16 == 0 and (K * 2) % 16 == 0
    E = w.shape[0]
    half, halfp = (N // 2, NP // 2) if split == 2 else (N, NP)
    assert halfp % 128 == 0 and KP % 128 == 0 and K <= KP and half <= halfp
    do_q, do_qt = q is not None, qT is not None
    dq, ds = (q, s) if do_q else (qT, sT)
    dqt, dst = (qT, sT) if do_qt else (dq, ds)
    ntiles = (E * NP // 128) * (KP // 128)
    ns = _WREF_NS if ns is None else ns
    nprog = min(ntiles, _ncu(w.device) * (_WREF_WPC if wpc is None else wpc))
    _mx8_w_kernel[(nprog,)](
        w.view(E * N, K), dq, ds, dqt, dst, E * NP, NP, KP, NP // split, E, K, K, half, halfp, ROW=do_q, COL=do_qt,
        FP8_MAX=448.0, MAX_EXP=8, NPROG=nprog, NS=ns, DIRECT=int(_WREF_DIRECT if direct is None else direct),
        num_warps=8, **({"PK": True} if pk else {}), **({"CAT": True} if cat else {}),
    )


# ---------------------------------------------------------------------------------------------------------------------
# SwiGLU fwd / bwd + MXFP8 dual quant (PRIMUS_OSS_MOE_MX8_SW): swiglu_mx_moe_gluon._swf / _swb (MX, not TW) with
#   * DIRECT: the fp8 tiles stored straight from the quant layouts (a lane = 64 contiguous bytes of a Q row / a QT
#     row) instead of a convert_layout through LDS each (no scratch LDS, two LDS round trips less per tile);
#   * DGL (bwd): d act read with global loads in the elementwise layout instead of a third TDM LDS tile (2 tiles of
#     LDS per program -> more programs per CU);
# same elementwise layout / chunking as the existing kernels (so the d w partial sums keep their reduction order).
# ---------------------------------------------------------------------------------------------------------------------
@gluon.jit
def _tq_rows(src, tm, tn, Q, S, N, FP8_MAX: gl.constexpr, MAX_EXP: gl.constexpr, DIRECT: gl.constexpr,
             HW: gl.constexpr = False, PK: gl.constexpr = False):
    LR: gl.constexpr = gl.DistributedLinearLayout(
        reg_bases=[[0, 1], [0, 2], [0, 4], [0, 8], [0, 16], [0, 32]],
        lane_bases=[[0, 64], [1, 0], [2, 0], [4, 0], [8, 0]],
        warp_bases=[[16, 0], [32, 0], [64, 0]],
        block_bases=[],
        shape=[128, 128],
    )
    LSR: gl.constexpr = gl.DistributedLinearLayout(
        reg_bases=[[0, 1], [0, 2], [0, 4], [0, 8], [4, 0], [8, 0]],
        lane_bases=[[0, 16], [0, 32], [0, 64], [1, 0], [2, 0]],
        warp_bases=[[16, 0], [32, 0], [64, 0]],
        block_bases=[],
        shape=[128, 128],
    )
    if HW:  # v_cvt_scalef32_pk_fp8_bf16: x / 2^e, RNE onto e4m3 (|x / 2^e| <= 448 by the choice of e)
        xb = src.load(LR)
        e = _e_fly(gl.max(gl.abs(gl.reshape(xb, (128, 4, 32))), axis=2).to(gl.float32), MAX_EXP)  # [128, 4]
        qf = scaled_downcast(xb, (e + 127).to(gl.uint8), "e4m3", axis=1)
    else:
        x = gl.reshape(src.load(LR).to(gl.float32), (128, 4, 32))
        e = _e_fly(gl.max(gl.abs(x), axis=2), MAX_EXP)  # [128, 4]
        q = gl.clamp(x * gl.expand_dims(_p2neg(e), 2), -FP8_MAX, FP8_MAX)
        qf = gl.reshape(q, (128, 128)).to(Q.dtype.element_ty)
    if DIRECT:
        q = gl.convert_layout(qf, LR)
        m_s = tm * 128 + gl.arange(0, 128, layout=gl.SliceLayout(1, LR))
        n_s = tn * 128 + gl.arange(0, 128, layout=gl.SliceLayout(0, LR))
    else:
        q = gl.convert_layout(qf, LSR)
        m_s = tm * 128 + gl.arange(0, 128, layout=gl.SliceLayout(1, LSR))
        n_s = tn * 128 + gl.arange(0, 128, layout=gl.SliceLayout(0, LSR))
    gl.store(Q + m_s[:, None].to(gl.int64) * N + n_s[None, :], q)
    sh = gl.arange(0, 4, layout=gl.SliceLayout(0, e.type.layout)) * 8
    w = gl.sum(((e + 127) & 0xFF) << sh[None, :], axis=1)
    if PK:  # PRIMUS_OSS_MOE_MX8_GG: dsv4up-packed plane [P/128, N*4]: word (tm, tn*128 + (t % 32)*4 + t // 32)
        t = gl.arange(0, 128, layout=w.type.layout)
        gl.store(S.to(gl.pointer_type(gl.int32)) + (tm * (N // 128) + tn).to(gl.int64) * 128 + (t % 32) * 4 + t // 32,
                 w)
    else:
        r = tm * 128 + gl.arange(0, 128, layout=w.type.layout)
        gl.store(S.to(gl.pointer_type(gl.int32)) + r.to(gl.int64) * (N // 128) + tn, w)


@gluon.jit
def _tq_cols(src, tm, tn, QT, ST, M, FP8_MAX: gl.constexpr, MAX_EXP: gl.constexpr, DIRECT: gl.constexpr,
             HW: gl.constexpr = False):
    LC: gl.constexpr = gl.DistributedLinearLayout(
        reg_bases=[[1, 0], [2, 0], [4, 0], [8, 0], [16, 0], [32, 0]],
        lane_bases=[[0, 1], [0, 2], [0, 4], [0, 8], [64, 0]],
        warp_bases=[[0, 16], [0, 32], [0, 64]],
        block_bases=[],
        shape=[128, 128],
    )
    LSC: gl.constexpr = gl.DistributedLinearLayout(
        reg_bases=[[1, 0], [2, 0], [4, 0], [8, 0], [0, 4], [0, 8]],
        lane_bases=[[16, 0], [32, 0], [64, 0], [0, 1], [0, 2]],
        warp_bases=[[0, 16], [0, 32], [0, 64]],
        block_bases=[],
        shape=[128, 128],
    )
    if HW:
        xb = src.load(LC)
        e = _e_fly(gl.max(gl.abs(gl.reshape(xb, (4, 32, 128))), axis=1).to(gl.float32), MAX_EXP)  # [4, 128]
        qf = scaled_downcast(xb, (e + 127).to(gl.uint8), "e4m3", axis=0)
    else:
        x = gl.reshape(src.load(LC).to(gl.float32), (4, 32, 128))
        e = _e_fly(gl.max(gl.abs(x), axis=1), MAX_EXP)  # [4, 128]
        q = gl.clamp(x * gl.expand_dims(_p2neg(e), 1), -FP8_MAX, FP8_MAX)
        qf = gl.reshape(q, (128, 128)).to(QT.dtype.element_ty)
    if DIRECT:
        q = gl.convert_layout(qf, LC)
        m_s = tm * 128 + gl.arange(0, 128, layout=gl.SliceLayout(1, LC))
        n_s = tn * 128 + gl.arange(0, 128, layout=gl.SliceLayout(0, LC))
    else:
        q = gl.convert_layout(qf, LSC)
        m_s = tm * 128 + gl.arange(0, 128, layout=gl.SliceLayout(1, LSC))
        n_s = tn * 128 + gl.arange(0, 128, layout=gl.SliceLayout(0, LSC))
    gl.store(QT + n_s[None, :].to(gl.int64) * M + m_s[:, None], q)
    sh = gl.arange(0, 4, layout=gl.SliceLayout(1, e.type.layout)) * 8
    w = gl.sum(((e + 127) & 0xFF) << sh[:, None], axis=0)
    r = tn * 128 + gl.arange(0, 128, layout=w.type.layout)
    gl.store(ST.to(gl.pointer_type(gl.int32)) + r.to(gl.int64) * (M // 128) + tm, w)


@gluon.jit
def _tq(src, tm, tn, Q, S, QT, ST, M, N, FP8_MAX: gl.constexpr, MAX_EXP: gl.constexpr, DIRECT: gl.constexpr,
        HW: gl.constexpr = False, PK: gl.constexpr = False):
    _tq_rows(src, tm, tn, Q, S, N, FP8_MAX, MAX_EXP, DIRECT, HW, PK)
    _tq_cols(src, tm, tn, QT, ST, M, FP8_MAX, MAX_EXP, DIRECT, HW)


@gluon.jit
def _rowq_regs(v, rows, tn, Q, S, N, FP8_MAX: gl.constexpr, MAX_EXP: gl.constexpr):
    """ROWREG: the row (1x32) quant of a [RC, 128] chunk straight from the elementwise registers (v: the bf16-rounded
    values as fp32, layout LB: a lane = 16 contiguous columns of a row, so a 32-block is 2 lanes and the fp8 store is
    16 B per lane), instead of the LDS reload in the row layout + the LDS layout conversion for the store."""
    RC: gl.constexpr = v.shape[0]
    LB: gl.constexpr = v.type.layout
    x = gl.reshape(v, (RC, 4, 32))
    e = _e_fly(gl.max(gl.abs(x), axis=2), MAX_EXP)  # [RC, 4]
    q = gl.clamp(x * gl.expand_dims(_p2neg(e), 2), -FP8_MAX, FP8_MAX)
    q = gl.convert_layout(gl.reshape(q, (RC, 128)).to(Q.dtype.element_ty), LB)
    cols = tn * 128 + gl.arange(0, 128, layout=gl.SliceLayout(0, LB))
    gl.store(Q + rows.to(gl.int64)[:, None] * N + cols[None, :], q)
    sh = gl.arange(0, 4, layout=gl.SliceLayout(0, e.type.layout)) * 8
    w = gl.sum(((e + 127) & 0xFF) << sh[None, :], axis=1)
    r = gl.convert_layout(rows, w.type.layout)
    gl.store(S.to(gl.pointer_type(gl.int32)) + r.to(gl.int64) * (N // 128) + tn, w)


@gluon.jit
def _sig(x):
    e = gl.exp2(x * -1.4426950408889634)
    return gl.fdiv(gl.full(x.shape, 1.0, gl.float32, x.type.layout), 1.0 + e, approx=True)


@gluon.jit
def _swf8_kernel(L1, W, Q, S, QT, ST, PREAL, P, I, ALPHA: gl.constexpr, OFF: gl.constexpr, GLO: gl.constexpr,
                 GHI: gl.constexpr, UCL: gl.constexpr, FP8_MAX: gl.constexpr, MAX_EXP: gl.constexpr,
                 NPROG: gl.constexpr, NS: gl.constexpr, DIRECT: gl.constexpr, ROWREG: gl.constexpr,
                 PK: gl.constexpr = False):
    gl.static_assert(not (PK and ROWREG))
    SH: gl.constexpr = gl.PaddedSharedLayout.with_identity_for([[128, 8]], [128, 128], [1, 0])
    RC: gl.constexpr = 32
    LB: gl.constexpr = gl.BlockedLayout([1, 16], [4, 8], [8, 1], [1, 0])
    pid = gl.program_id(0)
    preal = gl.load(PREAL)
    nbm = (preal + 127) // 128
    ntiles = nbm * (I // 128)
    gbuf = gl.allocate_shared_memory(gl.bfloat16, [NS, 128, 128], SH)
    ubuf = gl.allocate_shared_memory(gl.bfloat16, [NS, 128, 128], SH)
    d = tdm.make_tensor_descriptor(base=L1, shape=(P, 2 * I), strides=(2 * I, 1), block_shape=(128, 128), layout=SH)
    n_my = (ntiles - pid + NPROG - 1) // NPROG
    for s in gl.static_range(NS - 1):
        tt = gl.maximum(gl.minimum(pid + s * NPROG, ntiles - 1), 0)
        tdm.async_load(d, [(tt % nbm) * 128, (tt // nbm) * 128], gbuf.index(s))
        tdm.async_load(d, [(tt % nbm) * 128, I + (tt // nbm) * 128], ubuf.index(s))
    for it in range(0, n_my):
        t = pid + it * NPROG
        tm = t % nbm
        tn = t // nbm
        if NS == 1:
            cu = 0
            tdm.async_load(d, [tm * 128, tn * 128], gbuf.index(0))
            tdm.async_load(d, [tm * 128, I + tn * 128], ubuf.index(0))
            tdm.async_wait(0)
            gl.barrier()
        else:
            tt = gl.minimum(t + (NS - 1) * NPROG, ntiles - 1)
            tdm.async_wait((NS - 2) * 2)
            gl.barrier()
            nx = (it + NS - 1) % NS
            tdm.async_load(d, [(tt % nbm) * 128, (tt // nbm) * 128], gbuf.index(nx))
            tdm.async_load(d, [(tt % nbm) * 128, I + (tt // nbm) * 128], ubuf.index(nx))
            cu = it % NS
        gb = gbuf.index(cu)
        ub = ubuf.index(cu)
        for r in gl.static_range(128 // RC):
            gs = gb.slice(r * RC, RC, 0)
            g = gs.load(LB).to(gl.float32)
            u = ub.slice(r * RC, RC, 0).load(LB).to(gl.float32)
            rows = tm * 128 + r * RC + gl.arange(0, RC, layout=gl.SliceLayout(1, LB))
            wr = gl.load(W + rows)
            g = gl.minimum(gl.maximum(g, GLO), GHI)
            u = gl.minimum(gl.maximum(u, -UCL), UCL)
            a = (g * _sig(ALPHA * g) * (u + OFF) * wr[:, None]).to(gl.bfloat16)
            gs.store(a)
            if ROWREG:
                _rowq_regs(a.to(gl.float32), rows, tn, Q, S, I, FP8_MAX, MAX_EXP)
        gl.barrier()
        if ROWREG:
            _tq_cols(gb, tm, tn, QT, ST, P, FP8_MAX, MAX_EXP, DIRECT == 1, DIRECT == 2)
        else:
            _tq(gb, tm, tn, Q, S, QT, ST, P, I, FP8_MAX, MAX_EXP, DIRECT == 1, DIRECT == 2, PK)
        gl.barrier()
    tdm.async_wait(0)


@gluon.jit
def _swb8_kernel(DA, L1, W, Q, S, QT, ST, GW, PREAL, P, I, ALPHA: gl.constexpr, OFF: gl.constexpr,
                 GLO: gl.constexpr, GHI: gl.constexpr, UCL: gl.constexpr, FP8_MAX: gl.constexpr,
                 MAX_EXP: gl.constexpr, NPROG: gl.constexpr, NS: gl.constexpr, DIRECT: gl.constexpr,
                 DGL: gl.constexpr, ROWREG: gl.constexpr, ABL: gl.constexpr = 0, PK: gl.constexpr = False):
    gl.static_assert(not (PK and ROWREG))
    SH: gl.constexpr = gl.PaddedSharedLayout.with_identity_for([[128, 8]], [128, 128], [1, 0])
    RC: gl.constexpr = 32
    LB: gl.constexpr = gl.BlockedLayout([1, 16], [4, 8], [8, 1], [1, 0])
    pid = gl.program_id(0)
    preal = gl.load(PREAL)
    nbm = (preal + 127) // 128
    nbi = I // 128
    ntiles = nbm * nbi
    gbuf = gl.allocate_shared_memory(gl.bfloat16, [NS, 128, 128], SH)
    ubuf = gl.allocate_shared_memory(gl.bfloat16, [NS, 128, 128], SH)
    if DGL:
        dbuf = gbuf  # unused
    else:
        dbuf = gl.allocate_shared_memory(gl.bfloat16, [NS, 128, 128], SH)
    NL: gl.constexpr = 2 if DGL else 3
    ld = tdm.make_tensor_descriptor(base=L1, shape=(P, 2 * I), strides=(2 * I, 1), block_shape=(128, 128), layout=SH)
    dd = tdm.make_tensor_descriptor(base=DA, shape=(P, I), strides=(I, 1), block_shape=(128, 128), layout=SH)
    n_my = (ntiles - pid + NPROG - 1) // NPROG
    for s in gl.static_range(NS - 1):
        tt = gl.maximum(gl.minimum(pid + s * NPROG, ntiles - 1), 0)
        tdm.async_load(ld, [(tt % nbm) * 128, (tt // nbm) * 128], gbuf.index(s))
        tdm.async_load(ld, [(tt % nbm) * 128, I + (tt // nbm) * 128], ubuf.index(s))
        if not DGL:
            tdm.async_load(dd, [(tt % nbm) * 128, (tt // nbm) * 128], dbuf.index(s))
    for it in range(0, n_my):
        t = pid + it * NPROG
        tm = t % nbm
        tn = t // nbm
        if NS == 1:
            cu = 0
            tdm.async_load(ld, [tm * 128, tn * 128], gbuf.index(0))
            tdm.async_load(ld, [tm * 128, I + tn * 128], ubuf.index(0))
            if not DGL:
                tdm.async_load(dd, [tm * 128, tn * 128], dbuf.index(0))
            tdm.async_wait(0)
            gl.barrier()
        else:
            tt = gl.minimum(t + (NS - 1) * NPROG, ntiles - 1)
            tdm.async_wait((NS - 2) * NL)
            gl.barrier()
            nx = (it + NS - 1) % NS
            tdm.async_load(ld, [(tt % nbm) * 128, (tt // nbm) * 128], gbuf.index(nx))
            tdm.async_load(ld, [(tt % nbm) * 128, I + (tt // nbm) * 128], ubuf.index(nx))
            if not DGL:
                tdm.async_load(dd, [(tt % nbm) * 128, (tt // nbm) * 128], dbuf.index(nx))
            cu = it % NS
        gb = gbuf.index(cu)
        ub = ubuf.index(cu)
        cols = tn * 128 + gl.arange(0, 128, layout=gl.SliceLayout(0, LB))
        for r in gl.static_range(0 if ABL == 1 else 128 // RC):
            gs = gb.slice(r * RC, RC, 0)
            us = ub.slice(r * RC, RC, 0)
            rows = tm * 128 + r * RC + gl.arange(0, RC, layout=gl.SliceLayout(1, LB))
            if DGL:
                da = gl.load(DA + rows.to(gl.int64)[:, None] * I + cols[None, :]).to(gl.float32)
            else:
                da = dbuf.index(cu).slice(r * RC, RC, 0).load(LB).to(gl.float32)
            g0 = gs.load(LB).to(gl.float32)
            u0 = us.load(LB).to(gl.float32)
            wr = gl.load(W + rows)
            g = gl.minimum(gl.maximum(g0, GLO), GHI)
            u = gl.minimum(gl.maximum(u0, -UCL), UCL)
            sg = _sig(ALPHA * g)
            silu = g * sg
            up = u + OFF
            gl.store(GW + rows.to(gl.int64) * nbi + tn, gl.sum(da * silu * up, axis=1))
            dw = da * wr[:, None]
            gin = (g0 >= GLO) & (g0 <= GHI)
            uin = (u0 >= -UCL) & (u0 <= UCL)
            d_up = gl.where(uin, dw * silu, 0.0)
            d_gate = gl.where(gin, dw * up * (sg + ALPHA * g * sg * (1.0 - sg)), 0.0)
            dg16 = d_gate.to(gl.bfloat16)
            du16 = d_up.to(gl.bfloat16)
            gs.store(dg16)
            us.store(du16)
            if ROWREG:
                _rowq_regs(dg16.to(gl.float32), rows, tn, Q, S, 2 * I, FP8_MAX, MAX_EXP)
                _rowq_regs(du16.to(gl.float32), rows, tn + nbi, Q, S, 2 * I, FP8_MAX, MAX_EXP)
        gl.barrier()
        if ABL == 2:
            pass
        elif ROWREG:
            _tq_cols(gb, tm, tn, QT, ST, P, FP8_MAX, MAX_EXP, DIRECT == 1, DIRECT == 2)
            _tq_cols(ub, tm, tn + nbi, QT, ST, P, FP8_MAX, MAX_EXP, DIRECT == 1, DIRECT == 2)
        else:
            _tq(gb, tm, tn, Q, S, QT, ST, P, 2 * I, FP8_MAX, MAX_EXP, DIRECT == 1, DIRECT == 2, PK)
            _tq(ub, tm, tn + nbi, Q, S, QT, ST, P, 2 * I, FP8_MAX, MAX_EXP, DIRECT == 1, DIRECT == 2, PK)
        gl.barrier()
    tdm.async_wait(0)


_SW_CFG = {}
# PRIMUS_OSS_MOE_MX8_SW{F,B} = NS, WPC, DIRECT (0: LDS-converted store, 1: direct store, 2: + v_cvt_scalef32 fp8
# convert), [DGL,] waves-per-EU hint, ROWREG. Measured at P = 98304, I = 3072 (us): fwd 181 (old) -> 159 (1,3,2,0,0);
# bwd 329 -> 312 (1,4,2,0,0,0); DIRECT 1, DGL, ROWREG, NS 2 and the WPE hints were all slower.
for _k, _d in (("F", "1,3,2,0,0"), ("B", "1,4,2,0,0,0")):
    _SW_CFG[_k] = tuple(int(v) for v in os.environ.get(f"PRIMUS_OSS_MOE_MX8_SW{_k}", _d).split(","))


def mx8_swiglu_fwd(l1, w, act, preal, q, s, qT, sT, cfg=None, pk=False):
    """Same contract / bytes as swiglu_mx_moe_gluon.gl_swiglu_fwd (MX). pk: s in the dsv4up-packed layout (same
    bytes, rearranged: [P/128, I*4], see grouped_gemm_mxfp8_fwd.pack_one)."""
    P, I2 = l1.shape
    I = I2 // 2
    assert l1.is_contiguous() and l1.data_ptr() % 16 == 0 and P % 128 == 0 and I % 128 == 0
    ns, wpc, direct, wpe, rowreg = cfg or _SW_CFG["F"]
    nprog = min(_ncu(l1.device) * wpc, (P // 128) * (I // 128))
    alpha, off, glo, ghi, ucl = act
    _swf8_kernel[(nprog,)](
        l1, w, q, s, qT, sT, preal, P, I, ALPHA=alpha, OFF=off, GLO=glo, GHI=ghi, UCL=ucl, FP8_MAX=448.0, MAX_EXP=8,
        NPROG=nprog, NS=ns, DIRECT=int(direct), ROWREG=bool(rowreg), num_warps=8,
        **({"waves_per_eu": wpe} if wpe else {}), **({"PK": True} if pk else {}),
    )


def mx8_swiglu_bwd(dact, l1, w, act, preal, q, s, qT, sT, gw, cfg=None, abl=0, pk=False):
    """Same contract / bytes as swiglu_mx_moe_gluon.gl_swiglu_bwd (MX). pk: s packed (see mx8_swiglu_fwd)."""
    P, I = dact.shape
    assert dact.is_contiguous() and l1.is_contiguous() and P % 128 == 0 and I % 128 == 0
    ns, wpc, direct, dgl, wpe, rowreg = cfg or _SW_CFG["B"]
    nprog = min(_ncu(l1.device) * wpc, (P // 128) * (I // 128))
    alpha, off, glo, ghi, ucl = act
    _swb8_kernel[(nprog,)](
        dact, l1, w, q, s, qT, sT, gw, preal, P, I, ALPHA=alpha, OFF=off, GLO=glo, GHI=ghi, UCL=ucl, FP8_MAX=448.0,
        MAX_EXP=8, NPROG=nprog, NS=ns, DIRECT=int(direct), DGL=bool(dgl), ROWREG=bool(rowreg), ABL=abl, num_warps=8,
        **({"waves_per_eu": wpe} if wpe else {}), **({"PK": True} if pk else {}),
    )


# ---------------------------------------------------------------------------------------------------------------------
# dispatch gather + MXFP8 dual quant (PRIMUS_OSS_MOE_MX8_QG): swiglu_mx_moe_gluon._qg_kernel (MX) with the rows
# gathered by TDM (mxfp4_quant_dual_gather_gluon's structure: NS-deep ring, row ids < 0 -> the out-of-bounds row T,
# zero filled) and the DIRECT fp8 stores. TDM gather does not zero-fill the columns past CREAL: the boundary tiles
# are masked in LDS.
# ---------------------------------------------------------------------------------------------------------------------
@gluon.jit
def _qg_issue(xd, ROWMAP, t, nbm, T, buf, HAS_MAP: gl.constexpr, IL: gl.constexpr):
    rows = (t % nbm) * 128 + gl.arange(0, 128, layout=IL)
    if HAS_MAP:
        r = gl.load(ROWMAP + rows)
        r = gl.where(r >= 0, r, T)
    else:
        r = gl.where(rows < T, rows, T)
    tdm.async_gather(tdm.update_tensor_descriptor(xd, add_offsets=[0, (t // nbm) * 128]), r, buf)


@gluon.jit
def _qg8_kernel(X, ROWMAP, Q, S, QT, ST, PREAL, T, P, C, CREAL, stride_x, FP8_MAX: gl.constexpr,
                MAX_EXP: gl.constexpr, HAS_MAP: gl.constexpr, NPROG: gl.constexpr, NS: gl.constexpr,
                DIRECT: gl.constexpr, PK: gl.constexpr = False):
    SH: gl.constexpr = gl.PaddedSharedLayout.with_identity_for([[128, 8]], [128, 128], [1, 0])
    IL2: gl.constexpr = gl.BlockedLayout([16, 1], [1, 32], [8, 1], [1, 0])
    IL: gl.constexpr = gl.SliceLayout(1, IL2)  # every lane of a warp holds the warp's row ids (TDM gather)
    ZL: gl.constexpr = gl.BlockedLayout([1, 8], [2, 16], [8, 1], [1, 0])
    pid = gl.program_id(0)
    preal = gl.load(PREAL)
    nbm = (preal + 127) // 128
    ntiles = nbm * (C // 128)
    bufs = gl.allocate_shared_memory(gl.bfloat16, [NS, 128, 128], SH)
    xd = tdm.make_tensor_descriptor(base=X, shape=(T, CREAL), strides=(stride_x, 1), block_shape=(128, 128),
                                    layout=SH)
    n_my = (ntiles - pid + NPROG - 1) // NPROG
    for s in gl.static_range(NS - 1):
        tt = gl.maximum(gl.minimum(pid + s * NPROG, ntiles - 1), 0)
        _qg_issue(xd, ROWMAP, tt, nbm, T, bufs.index(s), HAS_MAP, IL)
    for it in range(0, n_my):
        t = pid + it * NPROG
        if NS == 1:
            cur = bufs.index(0)
            _qg_issue(xd, ROWMAP, t, nbm, T, cur, HAS_MAP, IL)
            tdm.async_wait(0)
            gl.barrier()
        else:
            tt = gl.minimum(t + (NS - 1) * NPROG, ntiles - 1)
            tdm.async_wait(NS - 2)
            gl.barrier()
            _qg_issue(xd, ROWMAP, tt, nbm, T, bufs.index((it + NS - 1) % NS), HAS_MAP, IL)
            cur = bufs.index(it % NS)
        c0 = (t // nbm) * 128
        if c0 + 128 > CREAL:  # TDM gather does not zero-fill the columns past CREAL: clear them in the tile
            v = cur.load(ZL)
            cc = c0 + gl.arange(0, 128, layout=gl.SliceLayout(0, ZL))
            v = gl.where((cc < CREAL)[None, :], v, gl.zeros_like(v))
            gl.barrier()
            cur.store(v)
            gl.barrier()
        _tq(cur, t % nbm, t // nbm, Q, S, QT, ST, P, C, FP8_MAX, MAX_EXP, DIRECT == 1, DIRECT == 2, PK)
        gl.barrier()
    tdm.async_wait(0)


_QG_CFG = tuple(int(v) for v in os.environ.get("PRIMUS_OSS_MOE_MX8_QG_CFG", "1,4,2").split(","))  # NS, WPC, DIRECT


def mx8_quant_gather(x, P, rowmap, preal, C, q, s, qT, sT, cfg=None, pk=False):
    """Same contract / bytes as swiglu_mx_moe_gluon.gl_quant_gather (MX): x [T, CREAL] bf16 -> pool (q [P, C],
    s [P, C/32], qT [C, P], sT [C, P/32]), row p = x[rowmap[p]] (negative: zero), columns >= CREAL zero."""
    T, CREAL = x.shape
    assert x.stride(1) == 1 and x.dtype == torch.bfloat16 and P % 128 == 0 and C % 128 == 0 and CREAL <= C
    assert (x.stride(0) * 2) % 16 == 0 and x.data_ptr() % 16 == 0
    ns, wpc, direct = cfg or _QG_CFG
    nprog = min(_ncu(x.device) * wpc, (P // 128) * (C // 128))
    rm = rowmap if rowmap is not None else preal
    if rowmap is not None and rowmap.dtype != torch.int32:
        rm = rowmap.to(torch.int32)
    _qg8_kernel[(nprog,)](
        x, rm, q, s, qT, sT, preal, T, P, C, CREAL, x.stride(0), FP8_MAX=448.0, MAX_EXP=8,
        HAS_MAP=rowmap is not None, NPROG=nprog, NS=ns, DIRECT=int(direct), num_warps=8,
        **({"PK": True} if pk else {}),
    )
