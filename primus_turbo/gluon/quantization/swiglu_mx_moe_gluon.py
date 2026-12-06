###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""Routed (MegaMoE pool) SwiGLU forward / backward with the MXFP8 or tensorwise dual quant fused, gfx1250 Gluon.

Ported from the dense llamamx kernels (gluon/quantization/swiglu_mxfp8_kernel.py + quant_mxfp8_dual_kernel._mx_tile):
persistent programs, TDM ring of 128x128 bf16 tiles, fast sigmoid, 32-row chunks for the elementwise part, the
result written back over the input LDS slot, then the tile quantized both ways. Differences for the MoE pool:
  * MegaMoE's clamped activation (constexpr ALPHA / OFF / gate and up clamps) and the per-pool-row routing weight;
  * backward also writes the d(routing weight) partials per (row, 128-column block) like _swiglu_bwd_dual_kernel;
  * tiles at or past the live pool rows (PREAL, device scalar) are skipped;
  * scales in the flat x4 planes the grouped GEMMs read: S [P, C/32] / ST [C, P/32], one byte per 32 elements;
  * TW: one exponent for the whole tensor (EG), the tile amax stored per tile into AMAX for the next call.
Same quant math as quantization_mx_moe_kernel (fly exponent: amax == 0 -> 0).
"""

import torch
import triton.experimental.gluon.language as gl
from triton.experimental import gluon
from triton.experimental.gluon.language.amd.cdna5 import tdm

__all__ = ["gl_swiglu_fwd", "gl_swiglu_bwd", "gl_quant_gather"]


@gluon.jit
def _sig(x):
    e = gl.exp2(x * -1.4426950408889634)
    return gl.fdiv(gl.full(x.shape, 1.0, gl.float32, x.type.layout), 1.0 + e, approx=True)


@gluon.jit
def _e_fly(amax, MAX_EXP: gl.constexpr):
    bits = amax.to(gl.int32, bitcast=True)
    fld = (bits >> 23) & 0xFF
    e = fld - (127 + MAX_EXP) + ((bits & 0x7FFFFF) > 0x600000).to(gl.int32)
    e = gl.where(fld == 0xFF, 126, e)
    e = gl.where(amax > 0, e, 0)
    return gl.minimum(gl.maximum(e, -126), 126)


@gluon.jit
def _p2neg(e):
    return ((127 - e) << 23).to(gl.float32, bitcast=True)


@gluon.jit
def _tile_q(src, tm, tn, Q, S, QT, ST, M, N, EG, FP8_MAX: gl.constexpr, MAX_EXP: gl.constexpr, TW: gl.constexpr):
    """bf16 [128, 128] LDS tile (rows tm, cols tn of an [M, N] operand) -> Q [M, N] (1x32 row scales, S [M, N/32])
    and QT [N, M] (1x32 along M, ST [N, M/32]); TW: the exponent EG for every block."""
    LR: gl.constexpr = gl.DistributedLinearLayout(
        reg_bases=[[0, 1], [0, 2], [0, 4], [0, 8], [0, 16], [0, 32]],
        lane_bases=[[0, 64], [1, 0], [2, 0], [4, 0], [8, 0]],
        warp_bases=[[16, 0], [32, 0], [64, 0]],
        block_bases=[],
        shape=[128, 128],
    )
    LC: gl.constexpr = gl.DistributedLinearLayout(
        reg_bases=[[1, 0], [2, 0], [4, 0], [8, 0], [16, 0], [32, 0]],
        lane_bases=[[0, 1], [0, 2], [0, 4], [0, 8], [64, 0]],
        warp_bases=[[0, 16], [0, 32], [0, 64]],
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
    LSC: gl.constexpr = gl.DistributedLinearLayout(
        reg_bases=[[1, 0], [2, 0], [4, 0], [8, 0], [0, 4], [0, 8]],
        lane_bases=[[16, 0], [32, 0], [64, 0], [0, 1], [0, 2]],
        warp_bases=[[0, 16], [0, 32], [0, 64]],
        block_bases=[],
        shape=[128, 128],
    )
    # rows
    x = gl.reshape(src.load(LR).to(gl.float32), (128, 4, 32))
    if TW:
        e = gl.full((128, 4), 0, gl.int32, gl.SliceLayout(2, x.type.layout)) + gl.load(EG)
    else:
        e = _e_fly(gl.max(gl.abs(x), axis=2), MAX_EXP)  # [128, 4]
    q = gl.clamp(x * gl.expand_dims(_p2neg(e), 2), -FP8_MAX, FP8_MAX)
    qf = gl.reshape(q, (128, 128)).to(Q.dtype.element_ty)
    q = gl.convert_layout(qf, LSR)
    m_s = tm * 128 + gl.arange(0, 128, layout=gl.SliceLayout(1, LSR))
    n_s = tn * 128 + gl.arange(0, 128, layout=gl.SliceLayout(0, LSR))
    gl.store(Q + m_s[:, None].to(gl.int64) * N + n_s[None, :], q)
    sh = gl.arange(0, 4, layout=gl.SliceLayout(0, e.type.layout)) * 8
    w = gl.sum(((e + 127) & 0xFF) << sh[None, :], axis=1)
    r = tm * 128 + gl.arange(0, 128, layout=w.type.layout)
    gl.store(S.to(gl.pointer_type(gl.int32)) + r.to(gl.int64) * (N // 128) + tn, w)
    if TW == 2:
        # PRIMUS_OSS_MOE_TW_QT_SHORT: one exponent for the tensor, so the column copy is the row copy's bytes
        # transposed (a byte layout conversion instead of the second bf16 LDS pass + quant). Same bytes.
        qc = gl.convert_layout(qf, LSC)
        m_s = tm * 128 + gl.arange(0, 128, layout=gl.SliceLayout(1, LSC))
        n_s = tn * 128 + gl.arange(0, 128, layout=gl.SliceLayout(0, LSC))
        gl.store(QT + n_s[None, :].to(gl.int64) * M + m_s[:, None], qc)
        rc = tn * 128 + gl.arange(0, 128, layout=gl.SliceLayout(0, LSC))
        b = (gl.load(EG) + 127) & 0xFF
        wc = gl.full((128,), 0, gl.int32, gl.SliceLayout(0, LSC)) + (b | (b << 8) | (b << 16) | (b << 24))
        gl.store(ST.to(gl.pointer_type(gl.int32)) + rc.to(gl.int64) * (M // 128) + tm, wc)
    else:
        _tile_q_cols(src, tm, tn, QT, ST, M, EG, FP8_MAX, MAX_EXP, TW, LC, LSC)


@gluon.jit
def _tile_q_cols(src, tm, tn, QT, ST, M, EG, FP8_MAX: gl.constexpr, MAX_EXP: gl.constexpr, TW: gl.constexpr,
                 LC: gl.constexpr, LSC: gl.constexpr):
    # columns
    x = gl.reshape(src.load(LC).to(gl.float32), (4, 32, 128))
    if TW:
        e = gl.full((4, 128), 0, gl.int32, gl.SliceLayout(1, x.type.layout)) + gl.load(EG)
    else:
        e = _e_fly(gl.max(gl.abs(x), axis=1), MAX_EXP)  # [4, 128]
    q = gl.clamp(x * gl.expand_dims(_p2neg(e), 1), -FP8_MAX, FP8_MAX)
    q = gl.convert_layout(gl.reshape(q, (128, 128)).to(QT.dtype.element_ty), LSC)
    m_s = tm * 128 + gl.arange(0, 128, layout=gl.SliceLayout(1, LSC))
    n_s = tn * 128 + gl.arange(0, 128, layout=gl.SliceLayout(0, LSC))
    gl.store(QT + n_s[None, :].to(gl.int64) * M + m_s[:, None], q)
    sh = gl.arange(0, 4, layout=gl.SliceLayout(1, e.type.layout)) * 8
    w = gl.sum(((e + 127) & 0xFF) << sh[:, None], axis=0)
    r = tn * 128 + gl.arange(0, 128, layout=w.type.layout)
    gl.store(ST.to(gl.pointer_type(gl.int32)) + r.to(gl.int64) * (M // 128) + tm, w)


@gluon.jit
def _swf_tile(gb, ub, t, nbm, W, Q, S, QT, ST, EG, AMAX, P, I, ALPHA: gl.constexpr, OFF: gl.constexpr,
              GLO: gl.constexpr, GHI: gl.constexpr, UCL: gl.constexpr, FP8_MAX: gl.constexpr,
              MAX_EXP: gl.constexpr, TW: gl.constexpr):
    RC: gl.constexpr = 32
    LB: gl.constexpr = gl.BlockedLayout([1, 16], [4, 8], [8, 1], [1, 0])  # [32, 128] row chunk
    tm = t % nbm
    tn = t // nbm
    amax = 0.0
    for r in gl.static_range(128 // RC):
        gs = gb.slice(r * RC, RC, 0)
        g = gs.load(LB).to(gl.float32)
        u = ub.slice(r * RC, RC, 0).load(LB).to(gl.float32)
        rows = tm * 128 + r * RC + gl.arange(0, RC, layout=gl.SliceLayout(1, LB))
        wr = gl.load(W + rows)
        g = gl.minimum(gl.maximum(g, GLO), GHI)
        u = gl.minimum(gl.maximum(u, -UCL), UCL)
        a = g * _sig(ALPHA * g) * (u + OFF) * wr[:, None]
        if TW:
            amax = gl.maximum(amax, gl.max(gl.max(gl.abs(a), axis=1), axis=0))
        gs.store(a.to(gl.bfloat16))
    if TW:
        gl.store(AMAX + t, amax)
    gl.barrier()
    _tile_q(gb, tm, tn, Q, S, QT, ST, P, I, EG, FP8_MAX, MAX_EXP, TW)


@gluon.jit
def _swf_kernel(L1, W, Q, S, QT, ST, PREAL, EG, AMAX, P, I, ALPHA: gl.constexpr, OFF: gl.constexpr,
                GLO: gl.constexpr, GHI: gl.constexpr, UCL: gl.constexpr, FP8_MAX: gl.constexpr,
                MAX_EXP: gl.constexpr, TW: gl.constexpr, NPROG: gl.constexpr, NS: gl.constexpr = 1):
    """NS == 1: load, compute, store per tile (latency hidden by co-resident programs); NS >= 2
    (PRIMUS_OSS_MOE_SW_NS): a ring of NS tile slots, the loads of tile it + NS - 1 in flight during tile it."""
    SH: gl.constexpr = gl.PaddedSharedLayout.with_identity_for([[128, 8]], [128, 128], [1, 0])
    pid = gl.program_id(0)
    preal = gl.load(PREAL)
    nbm = (preal + 127) // 128  # live row tiles only
    ntiles = nbm * (I // 128)
    gbuf = gl.allocate_shared_memory(gl.bfloat16, [NS, 128, 128], SH)
    ubuf = gl.allocate_shared_memory(gl.bfloat16, [NS, 128, 128], SH)
    d = tdm.make_tensor_descriptor(base=L1, shape=(P, 2 * I), strides=(2 * I, 1), block_shape=(128, 128), layout=SH)
    n_my = (ntiles - pid + NPROG - 1) // NPROG
    if NS == 1:
        for it in range(0, n_my):
            t = pid + it * NPROG
            tdm.async_load(d, [(t % nbm) * 128, (t // nbm) * 128], gbuf.index(0))
            tdm.async_load(d, [(t % nbm) * 128, I + (t // nbm) * 128], ubuf.index(0))
            tdm.async_wait(0)
            gl.barrier()
            _swf_tile(gbuf.index(0), ubuf.index(0), t, nbm, W, Q, S, QT, ST, EG, AMAX, P, I, ALPHA, OFF, GLO, GHI,
                      UCL, FP8_MAX, MAX_EXP, TW)
            gl.barrier()
    else:
        for s in gl.static_range(NS - 1):
            tt = gl.maximum(gl.minimum(pid + s * NPROG, ntiles - 1), 0)
            tdm.async_load(d, [(tt % nbm) * 128, (tt // nbm) * 128], gbuf.index(s))
            tdm.async_load(d, [(tt % nbm) * 128, I + (tt // nbm) * 128], ubuf.index(s))
        for it in range(0, n_my):
            t = pid + it * NPROG
            tt = gl.minimum(t + (NS - 1) * NPROG, ntiles - 1)
            tdm.async_wait((NS - 2) * 2)
            gl.barrier()
            nx = (it + NS - 1) % NS
            tdm.async_load(d, [(tt % nbm) * 128, (tt // nbm) * 128], gbuf.index(nx))
            tdm.async_load(d, [(tt % nbm) * 128, I + (tt // nbm) * 128], ubuf.index(nx))
            cu = it % NS
            _swf_tile(gbuf.index(cu), ubuf.index(cu), t, nbm, W, Q, S, QT, ST, EG, AMAX, P, I, ALPHA, OFF, GLO,
                      GHI, UCL, FP8_MAX, MAX_EXP, TW)
            gl.barrier()
    tdm.async_wait(0)


@gluon.jit
def _swb_tile(gb, ub, db, t, nbm, nbi, W, Q, S, QT, ST, GW, EG, AMAX, P, I, ALPHA: gl.constexpr,
              OFF: gl.constexpr, GLO: gl.constexpr, GHI: gl.constexpr, UCL: gl.constexpr, FP8_MAX: gl.constexpr,
              MAX_EXP: gl.constexpr, TW: gl.constexpr):
    RC: gl.constexpr = 32
    LB: gl.constexpr = gl.BlockedLayout([1, 16], [4, 8], [8, 1], [1, 0])
    tm = t % nbm
    tn = t // nbm
    amax = 0.0
    for r in gl.static_range(128 // RC):
        gs = gb.slice(r * RC, RC, 0)
        us = ub.slice(r * RC, RC, 0)
        g0 = gs.load(LB).to(gl.float32)
        u0 = us.load(LB).to(gl.float32)
        da = db.slice(r * RC, RC, 0).load(LB).to(gl.float32)
        rows = tm * 128 + r * RC + gl.arange(0, RC, layout=gl.SliceLayout(1, LB))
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
        if TW:
            amax = gl.maximum(amax, gl.maximum(gl.max(gl.max(gl.abs(d_up), axis=1), axis=0),
                                               gl.max(gl.max(gl.abs(d_gate), axis=1), axis=0)))
        gs.store(d_gate.to(gl.bfloat16))
        us.store(d_up.to(gl.bfloat16))
    if TW:
        gl.store(AMAX + t, amax)
    gl.barrier()
    _tile_q(gb, tm, tn, Q, S, QT, ST, P, 2 * I, EG, FP8_MAX, MAX_EXP, TW)
    _tile_q(ub, tm, tn + nbi, Q, S, QT, ST, P, 2 * I, EG, FP8_MAX, MAX_EXP, TW)


@gluon.jit
def _swb_kernel(DA, L1, W, Q, S, QT, ST, GW, PREAL, EG, AMAX, P, I, ALPHA: gl.constexpr, OFF: gl.constexpr,
                GLO: gl.constexpr, GHI: gl.constexpr, UCL: gl.constexpr, FP8_MAX: gl.constexpr,
                MAX_EXP: gl.constexpr, TW: gl.constexpr, NPROG: gl.constexpr, NS: gl.constexpr = 1):
    SH: gl.constexpr = gl.PaddedSharedLayout.with_identity_for([[128, 8]], [128, 128], [1, 0])
    pid = gl.program_id(0)
    preal = gl.load(PREAL)
    nbm = (preal + 127) // 128
    nbi = I // 128
    ntiles = nbm * nbi
    gbuf = gl.allocate_shared_memory(gl.bfloat16, [NS, 128, 128], SH)
    ubuf = gl.allocate_shared_memory(gl.bfloat16, [NS, 128, 128], SH)
    dbuf = gl.allocate_shared_memory(gl.bfloat16, [NS, 128, 128], SH)
    ld = tdm.make_tensor_descriptor(base=L1, shape=(P, 2 * I), strides=(2 * I, 1), block_shape=(128, 128), layout=SH)
    dd = tdm.make_tensor_descriptor(base=DA, shape=(P, I), strides=(I, 1), block_shape=(128, 128), layout=SH)
    n_my = (ntiles - pid + NPROG - 1) // NPROG
    if NS == 1:
        for it in range(0, n_my):
            t = pid + it * NPROG
            tdm.async_load(ld, [(t % nbm) * 128, (t // nbm) * 128], gbuf.index(0))
            tdm.async_load(ld, [(t % nbm) * 128, I + (t // nbm) * 128], ubuf.index(0))
            tdm.async_load(dd, [(t % nbm) * 128, (t // nbm) * 128], dbuf.index(0))
            tdm.async_wait(0)
            gl.barrier()
            _swb_tile(gbuf.index(0), ubuf.index(0), dbuf.index(0), t, nbm, nbi, W, Q, S, QT, ST, GW, EG, AMAX, P, I,
                      ALPHA, OFF, GLO, GHI, UCL, FP8_MAX, MAX_EXP, TW)
            gl.barrier()
    else:
        for s in gl.static_range(NS - 1):
            tt = gl.maximum(gl.minimum(pid + s * NPROG, ntiles - 1), 0)
            tdm.async_load(ld, [(tt % nbm) * 128, (tt // nbm) * 128], gbuf.index(s))
            tdm.async_load(ld, [(tt % nbm) * 128, I + (tt // nbm) * 128], ubuf.index(s))
            tdm.async_load(dd, [(tt % nbm) * 128, (tt // nbm) * 128], dbuf.index(s))
        for it in range(0, n_my):
            t = pid + it * NPROG
            tt = gl.minimum(t + (NS - 1) * NPROG, ntiles - 1)
            tdm.async_wait((NS - 2) * 3)
            gl.barrier()
            nx = (it + NS - 1) % NS
            tdm.async_load(ld, [(tt % nbm) * 128, (tt // nbm) * 128], gbuf.index(nx))
            tdm.async_load(ld, [(tt % nbm) * 128, I + (tt // nbm) * 128], ubuf.index(nx))
            tdm.async_load(dd, [(tt % nbm) * 128, (tt // nbm) * 128], dbuf.index(nx))
            cu = it % NS
            _swb_tile(gbuf.index(cu), ubuf.index(cu), dbuf.index(cu), t, nbm, nbi, W, Q, S, QT, ST, GW, EG, AMAX,
                      P, I, ALPHA, OFF, GLO, GHI, UCL, FP8_MAX, MAX_EXP, TW)
            gl.barrier()
    tdm.async_wait(0)


_NCU = {}


def _ncu(dev):
    n = _NCU.get(dev.index)
    if n is None:
        n = _NCU[dev.index] = torch.cuda.get_device_properties(dev).multi_processor_count
    return n


def _prep(P, I, dev, tw, wpc):
    ntiles = (P // 128) * (I // 128)
    nprog = min(_ncu(dev) * wpc, ntiles)
    if tw is None:
        eg = amax = torch.empty(1, dtype=torch.float32, device=dev)
    else:
        eg = tw[0]
        amax = torch.zeros(ntiles, dtype=torch.float32, device=dev)
    return nprog, eg, amax


# PRIMUS_OSS_MOE_SW_NS (default 1) / PRIMUS_OSS_MOE_SW_WPC_F / _B (default 4): TDM ring depth and programs per CU of
# the SwiGLU fwd / bwd kernels (an NS-deep ring holds NS x 2 (fwd) / 3 (bwd) 34 KB tiles of LDS per program).
_SW_NS = int(__import__("os").environ.get("PRIMUS_OSS_MOE_SW_NS", "1"))
_SW_WPC_F = int(__import__("os").environ.get("PRIMUS_OSS_MOE_SW_WPC_F", "4"))
_SW_WPC_B = int(__import__("os").environ.get("PRIMUS_OSS_MOE_SW_WPC_B", "4"))
_QG_WPC = int(__import__("os").environ.get("PRIMUS_OSS_MOE_QG_WPC", "4"))
_QG_VER = int(__import__("os").environ.get("PRIMUS_OSS_MOE_QG", "1") or 1)
# PRIMUS_OSS_MOE_TW_QT_SHORT=1: TW tiles build the transposed copy from the row copy's bytes (see _tile_q)
_TW_SHORT = __import__("os").environ.get("PRIMUS_OSS_MOE_TW_QT_SHORT", "0") == "1"


def _twc(tw):
    return 0 if tw is None else (2 if _TW_SHORT else 1)


def gl_swiglu_fwd(l1, w, act, preal, q, s, qT, sT, tw=None, wpc=None, ns=None):
    """l1 [P, 2I] bf16, w [P] fp32 -> fills q [P, I], s [P, I/32], qT [I, P], sT [I, P/32] (MX, or TW with
    tw = (eg int32 [1], amax_out fp32 [1]))."""
    P, I2 = l1.shape
    I = I2 // 2
    assert l1.is_contiguous() and l1.data_ptr() % 16 == 0 and P % 128 == 0 and I % 128 == 0
    nprog, eg, amax = _prep(P, I, l1.device, tw, wpc or _SW_WPC_F)
    alpha, off, glo, ghi, ucl = act
    _swf_kernel[(nprog,)](
        l1, w, q, s, qT, sT, preal, eg, amax, P, I, ALPHA=alpha, OFF=off, GLO=glo, GHI=ghi, UCL=ucl,
        FP8_MAX=448.0, MAX_EXP=8, TW=_twc(tw), NPROG=nprog, NS=ns or _SW_NS, num_warps=8,
    )
    if tw is not None:
        torch.amax(amax, dim=0, keepdim=True, out=tw[1])


def gl_swiglu_bwd(dact, l1, w, act, preal, q, s, qT, sT, gw, tw=None, wpc=None, ns=None):
    P, I = dact.shape
    assert dact.is_contiguous() and l1.is_contiguous() and P % 128 == 0 and I % 128 == 0
    nprog, eg, amax = _prep(P, I, l1.device, tw, wpc or _SW_WPC_B)
    alpha, off, glo, ghi, ucl = act
    _swb_kernel[(nprog,)](
        dact, l1, w, q, s, qT, sT, gw, preal, eg, amax, P, I, ALPHA=alpha, OFF=off, GLO=glo, GHI=ghi, UCL=ucl,
        FP8_MAX=448.0, MAX_EXP=8, TW=_twc(tw), NPROG=nprog, NS=ns or _SW_NS, num_warps=8,
    )
    if tw is not None:
        torch.amax(amax, dim=0, keepdim=True, out=tw[1])


@gluon.jit
def _qg_kernel(X, ROWMAP, Q, S, QT, ST, PREAL, EG, P, C, CREAL, stride_x, FP8_MAX: gl.constexpr,
               MAX_EXP: gl.constexpr, TW: gl.constexpr, HAS_MAP: gl.constexpr, NPROG: gl.constexpr):
    """dispatch gather + dual quant: pool row p = X[ROWMAP[p]] (negative: zero row), columns >= CREAL zero."""
    RC: gl.constexpr = 32
    LB: gl.constexpr = gl.BlockedLayout([1, 8], [2, 16], [8, 1], [1, 0])  # [32, 128] row chunk, 16 B per lane
    SH: gl.constexpr = gl.PaddedSharedLayout.with_identity_for([[128, 8]], [128, 128], [1, 0])
    pid = gl.program_id(0)
    preal = gl.load(PREAL)
    nbm = (preal + 127) // 128
    ntiles = nbm * (C // 128)
    buf = gl.allocate_shared_memory(gl.bfloat16, [128, 128], SH)
    n_my = (ntiles - pid + NPROG - 1) // NPROG
    for it in range(0, n_my):
        t = pid + it * NPROG
        tm = t % nbm
        tn = t // nbm
        cols = tn * 128 + gl.arange(0, 128, layout=gl.SliceLayout(0, LB))
        for r in gl.static_range(128 // RC):
            rows = tm * 128 + r * RC + gl.arange(0, RC, layout=gl.SliceLayout(1, LB))
            if HAS_MAP:
                src = gl.load(ROWMAP + rows)
            else:
                src = rows
            m = (src >= 0)[:, None] & (cols < CREAL)[None, :]
            v = gl.load(X + gl.maximum(src, 0).to(gl.int64)[:, None] * stride_x + cols[None, :], mask=m, other=0.0)
            buf.slice(r * RC, RC, 0).store(v)
        gl.barrier()
        _tile_q(buf, tm, tn, Q, S, QT, ST, P, C, EG, FP8_MAX, MAX_EXP, TW)
        gl.barrier()


@gluon.jit
def _qg_ld(X, ROWMAP, t, nbm, r: gl.constexpr, CREAL, stride_x, HAS_MAP: gl.constexpr):
    RC: gl.constexpr = 32
    LB: gl.constexpr = gl.BlockedLayout([1, 8], [2, 16], [8, 1], [1, 0])
    tm = t % nbm
    tn = t // nbm
    cols = tn * 128 + gl.arange(0, 128, layout=gl.SliceLayout(0, LB))
    rows = tm * 128 + r * RC + gl.arange(0, RC, layout=gl.SliceLayout(1, LB))
    if HAS_MAP:
        src = gl.load(ROWMAP + rows)
    else:
        src = rows
    m = (src >= 0)[:, None] & (cols < CREAL)[None, :]
    return gl.load(X + gl.maximum(src, 0).to(gl.int64)[:, None] * stride_x + cols[None, :], mask=m, other=0.0)


@gluon.jit
def _qg2_kernel(X, ROWMAP, Q, S, QT, ST, PREAL, EG, P, C, CREAL, stride_x, FP8_MAX: gl.constexpr,
                MAX_EXP: gl.constexpr, TW: gl.constexpr, HAS_MAP: gl.constexpr, NPROG: gl.constexpr):
    """_qg_kernel with the next tile's gathered rows loaded into registers while the current tile is quantized
    (PRIMUS_OSS_MOE_QG=2). Same bytes."""
    RC: gl.constexpr = 32
    SH: gl.constexpr = gl.PaddedSharedLayout.with_identity_for([[128, 8]], [128, 128], [1, 0])
    pid = gl.program_id(0)
    preal = gl.load(PREAL)
    nbm = (preal + 127) // 128
    ntiles = nbm * (C // 128)
    buf = gl.allocate_shared_memory(gl.bfloat16, [128, 128], SH)
    n_my = (ntiles - pid + NPROG - 1) // NPROG
    t0 = gl.minimum(pid, gl.maximum(ntiles - 1, 0))
    v0 = _qg_ld(X, ROWMAP, t0, nbm, 0, CREAL, stride_x, HAS_MAP)
    v1 = _qg_ld(X, ROWMAP, t0, nbm, 1, CREAL, stride_x, HAS_MAP)
    v2 = _qg_ld(X, ROWMAP, t0, nbm, 2, CREAL, stride_x, HAS_MAP)
    v3 = _qg_ld(X, ROWMAP, t0, nbm, 3, CREAL, stride_x, HAS_MAP)
    for it in range(0, n_my):
        t = pid + it * NPROG
        buf.slice(0 * RC, RC, 0).store(v0)
        buf.slice(1 * RC, RC, 0).store(v1)
        buf.slice(2 * RC, RC, 0).store(v2)
        buf.slice(3 * RC, RC, 0).store(v3)
        gl.barrier()
        tx = gl.minimum(t + NPROG, ntiles - 1)
        v0 = _qg_ld(X, ROWMAP, tx, nbm, 0, CREAL, stride_x, HAS_MAP)
        v1 = _qg_ld(X, ROWMAP, tx, nbm, 1, CREAL, stride_x, HAS_MAP)
        v2 = _qg_ld(X, ROWMAP, tx, nbm, 2, CREAL, stride_x, HAS_MAP)
        v3 = _qg_ld(X, ROWMAP, tx, nbm, 3, CREAL, stride_x, HAS_MAP)
        _tile_q(buf, t % nbm, t // nbm, Q, S, QT, ST, P, C, EG, FP8_MAX, MAX_EXP, TW)
        gl.barrier()


def gl_quant_gather(x, P, rowmap, preal, C, q, s, qT, sT, tw=None, wpc=None, ver=None):
    """x [rows, CREAL] bf16 -> pool (q [P, C], s [P, C/32], qT [C, P], sT [C, P/32]); MX, or TW with tw[0] (the
    caller's current-scaling exponent)."""
    assert x.stride(1) == 1 and x.dtype == torch.bfloat16 and P % 128 == 0 and C % 128 == 0
    dev = x.device
    nprog = min(_ncu(dev) * (wpc or _QG_WPC), (P // 128) * (C // 128))
    eg = tw[0] if tw is not None else preal
    (_qg2_kernel if (ver or _QG_VER) == 2 else _qg_kernel)[(nprog,)](
        x, rowmap if rowmap is not None else preal, q, s, qT, sT, preal, eg, P, C, x.shape[1], x.stride(0),
        FP8_MAX=448.0, MAX_EXP=8, TW=_twc(tw), HAS_MAP=int(rowmap is not None), NPROG=nprog,
        num_warps=8,
    )
